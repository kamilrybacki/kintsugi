use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use kintsugi::{FunctionSpec, WeightArtifact};

use crate::domain::{LockEntry, Lockfile};
use crate::ports::{ArtifactStore, StoreError};

/// Relative to the crate root. `#[neural_fn]` looks for weights in the same place.
const ARTIFACT_DIR: &str = ".seams/artifacts";
const LOCKFILE: &str = "kintsugi.lock";

/// Serializes the read-modify-write of lockfiles within this process.
static LOCKFILE_ACCESS: Mutex<()> = Mutex::new(());

/// Stores weights as `.seams/artifacts/<spec hash>.bin` and records them in `kintsugi.lock`.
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

    fn root<'a>(&'a self, spec: &'a FunctionSpec) -> &'a Path {
        self.root.as_deref().unwrap_or(Path::new(spec.crate_root))
    }
}

impl ArtifactStore for FsArtifactStore {
    fn save(
        &self,
        spec: &FunctionSpec,
        weights: &WeightArtifact,
        eval_loss: f32,
        pass_rate: f32,
    ) -> Result<(), StoreError> {
        let root = self.root(spec);
        let artifact = relative_path(spec);
        let shape = weights.shape;
        let entry = LockEntry {
            function: spec.path(),
            spec_hash: spec.hash.to_string(),
            artifact: artifact.clone(),
            shape: [shape.inputs, shape.hidden, shape.outputs],
            eval_loss,
            pass_rate,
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
        store.save(&spec, &weights, 0.25, 1.0).unwrap();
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
    fn leaves_no_temporary_files_behind() {
        let (dir, store) = store();
        let spec = SAMPLE_SPEC;
        store
            .save(&spec, &WeightArtifact::zeroed(&spec), 0.0, 1.0)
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
    fn a_broken_lockfile_is_not_overwritten() {
        let (dir, store) = store();
        let spec = SAMPLE_SPEC;
        let lock_path = dir.path().join(LOCKFILE);
        fs::write(&lock_path, "<<<<<<< HEAD").unwrap();
        let result = store.save(&spec, &WeightArtifact::zeroed(&spec), 0.0, 1.0);
        assert!(matches!(result, Err(StoreError::Lockfile(_))));
        assert_eq!(fs::read_to_string(&lock_path).unwrap(), "<<<<<<< HEAD");
        assert_eq!(store.load(&spec).unwrap(), None);
    }
}
