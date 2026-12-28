use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

#[cfg(feature = "online-tuning")]
use nemalite::feedback::{FileLog, Listener, Report, log_header, log_row};
use nemalite::{FunctionSpec, WeightArtifact};

#[cfg(feature = "online-tuning")]
use crate::domain::read_log;
use crate::domain::{
    LabelSet, LockEntry, LockedError, Lockfile, Measured, PROGRESS_HEADER, Progress, seal,
};
use crate::ports::{ArtifactStore, Provenance, StoreError};

/// Relative to the crate root. `#[nematic_fn]` looks for weights in the same place.
const ARTIFACT_DIR: &str = ".seams/artifacts";
/// Relative to the crate root.
const LABEL_DIR: &str = ".seams/labels";
/// Relative to the crate root.
const PROOF_DIR: &str = ".seams/proofs";
/// Relative to the crate root. Not for the repository.
const PROGRESS_DIR: &str = ".seams/live";
/// Relative to the crate root. Not for the repository either.
#[cfg(feature = "online-tuning")]
const DECISION_DIR: &str = ".seams/decisions";
const LOCKFILE: &str = "nemalite.lock";

/// Serializes the read-modify-write of lockfiles within this process.
static LOCKFILE_ACCESS: Mutex<()> = Mutex::new(());

/// Stores weights as `.seams/artifacts/<spec hash>.bin`, labels as `.seams/labels/<spec hash>.csv`,
/// and records what is frozen in `nemalite.lock`.
///
/// Those of a sealed function end in `.sealed` and are encrypted. Whatever was stored before the
/// function was sealed can still be read, and disappears as soon as something is written.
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
    ///
    /// A proof contains the weights, so there is none of a sealed function.
    pub fn save_proof(&self, spec: &FunctionSpec, file: &str) -> Result<PathBuf, StoreError> {
        if spec.sealed {
            return Err(StoreError::TellingProof);
        }
        let path = self.proof_path(spec);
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

    /// What `nemalite.lock` says about the goals of this function, if its weights are the ones for this
    /// spec.
    pub fn load_goals(&self, spec: &FunctionSpec) -> Result<Vec<String>, StoreError> {
        let lockfile = read_lockfile(&self.root(spec).join(LOCKFILE))?;
        let (path, hash) = (spec.path(), spec.hash.to_string());
        let entry = (lockfile.functions().iter())
            .find(|entry| entry.function == path && entry.spec_hash == hash);
        Ok(entry.map(|entry| entry.goals.clone()).unwrap_or_default())
    }

    /// Files of a sealed function that anybody can read. The next [`save`](ArtifactStore::save) takes
    /// them away.
    pub fn readable(&self, spec: &FunctionSpec) -> Vec<PathBuf> {
        if !spec.sealed {
            return Vec::new();
        }
        let artifact = self.root(spec).join(relative_path(spec, false));
        let mut paths = vec![
            artifact,
            self.label_path(spec, false),
            self.proof_path(spec),
        ];
        paths.retain(|path| path.exists());
        paths
    }

    fn progress_path(&self, spec: &FunctionSpec) -> PathBuf {
        self.root(spec)
            .join(format!("{PROGRESS_DIR}/{}.csv", spec.hash))
    }

    fn root<'a>(&'a self, spec: &'a FunctionSpec) -> &'a Path {
        self.root.as_deref().unwrap_or(Path::new(spec.crate_root))
    }

    fn proof_path(&self, spec: &FunctionSpec) -> PathBuf {
        self.root(spec)
            .join(format!("{PROOF_DIR}/{}.lean", spec.hash))
    }

    fn label_path(&self, spec: &FunctionSpec, sealed: bool) -> PathBuf {
        let extension = if sealed { "sealed" } else { "csv" };
        self.root(spec)
            .join(format!("{LABEL_DIR}/{}.{extension}", spec.hash))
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
        let artifact = relative_path(spec, spec.sealed);
        let bytes = if spec.sealed {
            seal::seal_weights(weights).map_err(|source| locked(&root.join(&artifact), source))?
        } else {
            weights.to_bytes()
        };
        // Labels from before the function was sealed, or from before it wasn't anymore.
        if self.label_path(spec, !spec.sealed).exists() {
            self.save_labels(spec, &self.load_labels(spec)?)?;
        }
        let shape = weights.shape;
        let entry = LockEntry {
            function: spec.path(),
            spec_hash: spec.hash.to_string(),
            artifact: artifact.clone(),
            shape: shape.widths().collect(),
            labels: provenance.labels,
            eval_cases: provenance.eval_cases,
            laws: provenance.laws,
            goals: Vec::new(),
        };

        let _guard = LOCKFILE_ACCESS
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let lock_path = root.join(LOCKFILE);
        let mut lockfile = read_lockfile(&lock_path)?;
        lockfile.upsert(entry);

        // Weights first: a lockfile must never point to a file that does not exist.
        write_atomically(&root.join(artifact), &bytes)?;
        write_atomically(&lock_path, lockfile.render().as_bytes())?;
        remove(&root.join(relative_path(spec, !spec.sealed)))?;
        if spec.sealed {
            remove(&self.proof_path(spec))?;
        }
        Ok(())
    }

    fn note_goals(&self, spec: &FunctionSpec, goals: &[Measured]) -> Result<(), StoreError> {
        if goals.is_empty() {
            return Ok(());
        }
        let _guard = LOCKFILE_ACCESS
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let lock_path = self.root(spec).join(LOCKFILE);
        let mut lockfile = read_lockfile(&lock_path)?;
        lockfile.note_goals(
            &spec.path(),
            goals.iter().map(Measured::to_string).collect(),
        );
        write_atomically(&lock_path, lockfile.render().as_bytes())
    }

    fn load(&self, spec: &FunctionSpec) -> Result<Option<WeightArtifact>, StoreError> {
        let path = self.root(spec).join(relative_path(spec, spec.sealed));
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(source) => return Err(io_error(&path, source)),
        };
        let corrupt = |reason: String| StoreError::Corrupt {
            path: path.clone(),
            reason,
        };
        let weights = if spec.sealed {
            seal::open_weights(&bytes).map_err(|source| locked(&path, source))?
        } else {
            WeightArtifact::from_bytes(&bytes).map_err(|error| corrupt(error.to_string()))?
        };
        if !weights.belongs_to(spec) {
            return Err(corrupt("the weights belong to a different spec".into()));
        }
        Ok(Some(weights))
    }

    fn save_labels(&self, spec: &FunctionSpec, labels: &LabelSet) -> Result<(), StoreError> {
        let path = self.label_path(spec, spec.sealed);
        let csv = labels.to_csv(spec);
        let bytes = if spec.sealed {
            seal::seal_labels(spec, &csv).map_err(|source| locked(&path, source))?
        } else {
            csv.into_bytes()
        };
        write_atomically(&path, &bytes)?;
        remove(&self.label_path(spec, !spec.sealed))
    }

    fn load_labels(&self, spec: &FunctionSpec) -> Result<LabelSet, StoreError> {
        let [sealed, readable] = [true, false].map(|sealed| self.label_path(spec, sealed));
        let (path, text) = match (sealed.exists(), readable.exists()) {
            (false, false) => return Ok(LabelSet::default()),
            // Nobody but a person can know which ones are right.
            (true, true) => {
                let reason = format!("there is `{}`, too; delete one", readable.display());
                return Err(StoreError::Corrupt {
                    path: sealed,
                    reason,
                });
            }
            (true, false) => {
                let bytes = fs::read(&sealed).map_err(|source| io_error(&sealed, source))?;
                let text = seal::open_labels(spec, &bytes);
                let text = text.map_err(|source| locked(&sealed, source))?;
                (sealed, text)
            }
            (false, true) => {
                let text = fs::read_to_string(&readable);
                let text = text.map_err(|source| io_error(&readable, source))?;
                (readable, text)
            }
        };
        LabelSet::from_csv(spec, &text).map_err(|source| StoreError::Labels { path, source })
    }

    #[cfg(feature = "online-tuning")]
    fn remember(&self, spec: &FunctionSpec, report: &Report) -> Result<(), StoreError> {
        let log = FileLog::in_folder(self.root(spec).join(DECISION_DIR));
        log.hear(spec, report)
            .map_err(|source| StoreError::Decisions {
                path: log.path(spec),
                source,
            })
    }

    #[cfg(feature = "online-tuning")]
    fn recall(&self, spec: &FunctionSpec, count: usize) -> Result<Vec<Report>, StoreError> {
        let log = FileLog::in_folder(self.root(spec).join(DECISION_DIR));
        let path = log.path(spec);
        let decisions = |source| StoreError::Decisions {
            path: path.clone(),
            source,
        };
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(source) => return Err(io_error(&path, source)),
        };
        let mut reports = read_log(spec, &text).map_err(|error| decisions(error.into()))?;
        let forgotten = reports.len().saturating_sub(count);
        reports.drain(..forgotten);
        // A program that died while it was writing leaves half a line, and the next one would be glued to
        // it. Apart from that, a file is only written again once half of it is of no use anymore.
        if forgotten > count || !text.ends_with('\n') {
            let mut kept = log_header(spec);
            for report in &reports {
                kept.push('\n');
                kept += &log_row(spec, report).map_err(decisions)?;
            }
            kept.push('\n');
            write_atomically(&path, kept.as_bytes())?;
        }
        Ok(reports)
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

fn read_lockfile(path: &Path) -> Result<Lockfile, StoreError> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(Lockfile::parse(&text)?),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Lockfile::default()),
        Err(source) => Err(io_error(path, source)),
    }
}

fn append(path: &Path, line: &str) -> io::Result<()> {
    use io::Write;

    let mut file = fs::OpenOptions::new().append(true).open(path)?;
    // In one go, so that readers hardly ever see half a line.
    file.write_all(format!("{line}\n").as_bytes())
}

fn relative_path(spec: &FunctionSpec, sealed: bool) -> String {
    let extension = if sealed { "sealed" } else { "bin" };
    format!("{ARTIFACT_DIR}/{}.{extension}", spec.hash)
}

fn remove(path: &Path) -> Result<(), StoreError> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(io_error(path, error)),
        _ => Ok(()),
    }
}

fn locked(path: &Path, source: LockedError) -> StoreError {
    StoreError::Locked {
        path: path.to_owned(),
        source,
    }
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
    use nemalite::SpecHash;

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
        let path = dir.path().join(relative_path(&spec, false));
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
