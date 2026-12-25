use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use kintsugi::{FunctionSpec, WeightArtifact};

use crate::domain::{LabelSet, LockEntry, Lockfile, PROGRESS_HEADER, Progress};
use crate::ports::{ArtifactStore, Provenance, StoreError};

/// Relative to the crate root. `#[neural_fn]` looks for weights in the same place.
const ARTIFACT_DIR: &str = ".seams/artifacts";
/// Relative to the crate root.
const LABEL_DIR: &str = ".seams/labels";
/// Relative to the crate root.
const PROOF_DIR: &str = ".seams/proofs";
/// Relative to the crate root. Not for the repository.
const PROGRESS_DIR: &str = ".seams/live";
const LOCKFILE: &str = "kintsugi.lock";

/// Serializes the read-modify-write of lockfiles within this process.
static LOCKFILE_ACCESS: Mutex<()> = Mutex::new(());

/// Stores weights as `.seams/artifacts/<spec hash>.bin`, labels as `.seams/labels/<spec hash>.csv`,
/// and records what is frozen in `kintsugi.lock`.
#[derive(Clone, Debug, Default)]
pub struct FsArtifactStore {
    root: Option<PathBuf>,
}

impl FsArtifactStore {
    /// Writes next to the manifest of whichever crate declares the function.
    pub fn new() -> Self {
        Self::default()
    }

    /// Writes below `root`, regardless of the declaring crate.
    pub fn rooted_at(root: impl Into<PathBuf>) -> Self {
        Self {
            root: Some(root.into()),
        }
    }

    /// Keeps a file made by [`LeanProver::export`](super::LeanProver::export) as
    /// `.seams/proofs/<spec hash>.lean`, so that anyone can check it without building anything.
    pub fn save_proof(&self, spec: &FunctionSpec, file: &str) -> Result<PathBuf, StoreError> {
        let path = (self.root(spec)).join(format!("{PROOF_DIR}/{}.lean", spec.hash));
        write_atomically(&path, file.as_bytes())?;
        Ok(path)
    }

    /// What has been [noted](ArtifactStore::note_progress) for this spec, oldest first.
    pub fn load_progress(&self, spec: &FunctionSpec) -> Result<Vec<Progress>, StoreError> {
        let path = self.progress_path(spec);
        match fs::read_to_string(&path) {
            Ok(text) => Ok(text.lines().filter_map(Progress::from_csv).collect()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(source) => Err(io_error(&path, source)),
        }
    }

    fn progress_path(&self, spec: &FunctionSpec) -> PathBuf {
        self.root(spec)
            .join(format!("{PROGRESS_DIR}/{}.csv", spec.hash))
    }

    fn root<'a>(&'a self, spec: &'a FunctionSpec) -> &'a Path {
        self.root.as_deref().unwrap_or(Path::new(spec.crate_root))
    }

    fn label_path(&self, spec: &FunctionSpec) -> PathBuf {
        self.root(spec)
            .join(format!("{LABEL_DIR}/{}.csv", spec.hash))
    }
}

impl ArtifactStore for FsArtifactStore {
    fn save(
        &self,
        spec: &FunctionSpec,
        weights: &WeightArtifact,
        provenance: Provenance,
    ) -> Result<(), StoreError> {
        let root = self.root(spec);
        let artifact = relative_path(spec);
        let shape = weights.shape;
        let entry = LockEntry {
            function: spec.path(),
            spec_hash: spec.hash.to_string(),
            artifact: artifact.clone(),
            shape: [shape.inputs, shape.hidden, shape.outputs],
            labels: provenance.labels,
            eval_cases: provenance.eval_cases,
            laws: provenance.laws,
        };

        let _guard = LOCKFILE_ACCESS
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let lock_path = root.join(LOCKFILE);
        let mut lockfile = match fs::read_to_string(&lock_path) {
            Ok(text) => Lockfile::parse(&text)?,
            Err(error) if error.kind() == io::ErrorKind::NotFound => Lockfile::default(),
            Err(source) => return Err(io_error(&lock_path, source)),
        };
        lockfile.upsert(entry);

        // Weights first: a lockfile must never point to a file that does not exist.
        write_atomically(&root.join(artifact), &weights.to_bytes())?;
        write_atomically(&lock_path, lockfile.render().as_bytes())
    }

    fn load(&self, spec: &FunctionSpec) -> Result<Option<WeightArtifact>, StoreError> {
        let path = self.root(spec).join(relative_path(spec));
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(source) => return Err(io_error(&path, source)),
        };
        let corrupt = |reason: String| StoreError::Corrupt {
            path: path.clone(),
            reason,
        };
        let weights =
            WeightArtifact::from_bytes(&bytes).map_err(|error| corrupt(error.to_string()))?;
        if !weights.belongs_to(spec) {
            return Err(corrupt("the weights belong to a different spec".into()));
        }
        Ok(Some(weights))
    }

    fn save_labels(&self, spec: &FunctionSpec, labels: &LabelSet) -> Result<(), StoreError> {
        write_atomically(&self.label_path(spec), labels.to_csv(spec).as_bytes())
    }

    fn load_labels(&self, spec: &FunctionSpec) -> Result<LabelSet, StoreError> {
        let path = self.label_path(spec);
        match fs::read_to_string(&path) {
            Ok(text) => LabelSet::from_csv(spec, &text)
                .map_err(|source| StoreError::Labels { path, source }),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(LabelSet::default()),
            Err(source) => Err(io_error(&path, source)),
        }
    }

    fn note_progress(
        &self,
        spec: &FunctionSpec,
        progress: &Progress,
        restart: bool,
    ) -> Result<(), StoreError> {
        let path = self.progress_path(spec);
        let line = progress.to_csv();
        if restart || !path.exists() {
            // Live data has no business in a repository.
            write_atomically(&path.with_file_name(".gitignore"), b"*\n")?;
            return write_atomically(&path, format!("{PROGRESS_HEADER}\n{line}\n").as_bytes());
        }
        append(&path, &line).map_err(|source| io_error(&path, source))
    }
}

fn append(path: &Path, line: &str) -> io::Result<()> {
    use io::Write;

    let mut file = fs::OpenOptions::new().append(true).open(path)?;
    // In one go, so that readers hardly ever see half a line.
    file.write_all(format!("{line}\n").as_bytes())
}

fn relative_path(spec: &FunctionSpec) -> String {
    format!("{ARTIFACT_DIR}/{}.bin", spec.hash)
}

/// Readers, such as a build running at the same time, see the old or the new file but never half
/// of one.
fn write_atomically(path: &Path, contents: &[u8]) -> Result<(), StoreError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|source| io_error(parent, source))?;
    }
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(format!(".{}.tmp", std::process::id()));
    let temporary = PathBuf::from(temporary);
    fs::write(&temporary, contents).map_err(|source| io_error(&temporary, source))?;
    fs::rename(&temporary, path).map_err(|source| io_error(path, source))
}

fn io_error(path: &Path, source: io::Error) -> StoreError {
    StoreError::Io {
        path: path.to_owned(),
        source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::SAMPLE_SPEC;
    use kintsugi::SpecHash;

    const PROVENANCE: Provenance = Provenance {
        labels: 10,
        eval_cases: 2,
        laws: 1,
    };

    fn store() -> (tempfile::TempDir, FsArtifactStore) {
        let dir = tempfile::tempdir().unwrap();
        let store = FsArtifactStore::rooted_at(dir.path());
        (dir, store)
    }

    #[test]
    fn saves_weights_and_records_them() {
        let (dir, store) = store();
        let spec = SAMPLE_SPEC;
        let mut weights = WeightArtifact::zeroed(&spec);
        weights.params[0] = 0.5;

        assert_eq!(store.load(&spec).unwrap(), None);
        store.save(&spec, &weights, PROVENANCE).unwrap();
        assert_eq!(store.load(&spec).unwrap(), Some(weights));

        let lockfile = fs::read_to_string(dir.path().join(LOCKFILE)).unwrap();
        let lockfile = Lockfile::parse(&lockfile).unwrap();
        let [entry] = lockfile.functions() else {
            panic!("expected one entry, got {lockfile:?}");
        };
        assert_eq!(entry.function, "tests::overloaded");
        assert!(dir.path().join(&entry.artifact).is_file());
    }

    #[test]
    fn progress_is_appended_until_it_restarts() {
        let (dir, store) = store();
        let note = |samples, restart| {
            let progress = Progress {
                samples,
                ..Progress::default()
            };
            let result = store.note_progress(&SAMPLE_SPEC, &progress, restart);
            result.unwrap();
            let all = store.load_progress(&SAMPLE_SPEC).unwrap();
            all.iter().map(|p| p.samples).collect::<Vec<_>>()
        };
        assert!(store.load_progress(&SAMPLE_SPEC).unwrap().is_empty());
        assert_eq!(note(1, false), [1]);
        assert_eq!(note(2, false), [1, 2]);
        assert_eq!(note(3, true), [3]);
        let ignored = fs::read_to_string(dir.path().join(".seams/live/.gitignore"));
        assert_eq!(ignored.unwrap(), "*\n");
    }

    #[test]
    fn leaves_no_temporary_files_behind() {
        let (dir, store) = store();
        let spec = SAMPLE_SPEC;
        store
            .save(&spec, &WeightArtifact::zeroed(&spec), PROVENANCE)
            .unwrap();
        let files = fs::read_dir(dir.path().join(ARTIFACT_DIR)).unwrap().count();
        assert_eq!(files, 1);
    }

    #[test]
    fn corrupt_and_foreign_weights_are_refused() {
        let (dir, store) = store();
        let spec = SAMPLE_SPEC;
        let path = dir.path().join(relative_path(&spec));
        fs::create_dir_all(path.parent().unwrap()).unwrap();

        fs::write(&path, b"garbage").unwrap();
        assert!(matches!(store.load(&spec), Err(StoreError::Corrupt { .. })));

        let mut other = spec;
        other.hash = SpecHash::from_raw(99);
        fs::write(&path, WeightArtifact::zeroed(&other).to_bytes()).unwrap();
        assert!(matches!(store.load(&spec), Err(StoreError::Corrupt { .. })));
    }

    #[test]
    fn labels_survive_the_trip_and_mistakes_name_the_file() {
        let (dir, store) = store();
        let spec = SAMPLE_SPEC;
        assert!(store.load_labels(&spec).unwrap().is_empty());
        let mut labels = LabelSet::default();
        labels.insert(crate::domain::RawSample::new([0.1, 1.0], [0.0]));
        store.save_labels(&spec, &labels).unwrap();
        assert_eq!(store.load_labels(&spec).unwrap(), labels);

        let path = dir.path().join(".seams/labels/0000000000000001.csv");
        fs::write(path, "load,idle,=result\n1,2,3\n").unwrap();
        let error = store.load_labels(&spec).unwrap_err().to_string();
        assert!(error.contains("0000000000000001.csv: line 2"), "{error}");
    }

    #[test]
    fn a_broken_lockfile_is_not_overwritten() {
        let (dir, store) = store();
        let spec = SAMPLE_SPEC;
        let lock_path = dir.path().join(LOCKFILE);
        fs::write(&lock_path, "<<<<<<< HEAD").unwrap();
        let result = store.save(&spec, &WeightArtifact::zeroed(&spec), PROVENANCE);
        assert!(matches!(result, Err(StoreError::Lockfile(_))));
        assert_eq!(fs::read_to_string(&lock_path).unwrap(), "<<<<<<< HEAD");
        assert_eq!(store.load(&spec).unwrap(), None);
    }
}
