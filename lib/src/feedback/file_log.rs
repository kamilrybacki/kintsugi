use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use super::{BoxError, Listener, Report, Verdict};
use crate::domain::{FunctionSpec, feature_names};

/// Appends every decision to a CSV file, one per function, for `cargo nemalite learn`, `review` and
/// `judge`.
///
/// The files contain live inputs, so the folder gets a `.gitignore`. Those of a
/// `sealed` function are encrypted, row by row. Nothing is ever deleted: rotate them like any other
/// log.
#[derive(Debug)]
pub struct FileLog {
    folder: PathBuf,
    /// By the hash of the function.
    files: Mutex<BTreeMap<u64, File>>,
}

impl FileLog {
    /// Writes into this folder, which doesn't have to exist yet.
    pub fn in_folder(folder: impl Into<PathBuf>) -> Self {
        Self {
            folder: folder.into(),
            files: Mutex::default(),
        }
    }

    /// The file with the decisions of this function. Another declaration gets another file.
    pub fn path(&self, spec: &FunctionSpec) -> PathBuf {
        let extension = if spec.sealed { "sealed" } else { "csv" };
        let name = format!("{}-{}.{extension}", spec.name, spec.hash);
        self.folder.join(name)
    }

    fn open(&self, spec: &FunctionSpec) -> io::Result<File> {
        fs::create_dir_all(&self.folder)?;
        create(&self.folder.join(".gitignore"), "*\n")?;
        let path = self.path(spec);
        create(&path, &format!("{}\n", log_header(spec)))?;
        OpenOptions::new().append(true).open(path)
    }
}

/// Writes a file unless it exists. Several processes may try at once.
fn create(path: &Path, text: &str) -> io::Result<()> {
    match OpenOptions::new().write(true).create_new(true).open(path) {
        Ok(mut file) => file.write_all(text.as_bytes()),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(error),
    }
}

impl Listener for FileLog {
    fn hear(&self, spec: &FunctionSpec, report: &Report) -> Result<(), BoxError> {
        let row = log_row(spec, report)?;
        let mut files = self.files.lock().unwrap_or_else(PoisonError::into_inner);
        let file = match files.entry(spec.hash.as_raw()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(self.open(spec)?),
        };
        // In one piece, so that rows of several processes don't mix.
        file.write_all(format!("{row}\n").as_bytes())?;
        Ok(())
    }
}

/// First line of a log. The answer that was given comes before the right one, which has a `=` as in
/// label files.
pub fn log_header(spec: &FunctionSpec) -> String {
    let mut names = feature_names(spec.inputs);
    let outputs = feature_names(spec.outputs);
    names.extend(outputs.iter().map(|name| format!("given {name}")));
    names.extend(outputs.iter().map(|name| format!("={name}")));
    names.extend(["cost of no", "cost of yes", "score", "chance"].map(str::to_owned));
    names.join(",")
}

/// One line of a log, without its end. Encrypted if the function is sealed.
pub fn log_row(spec: &FunctionSpec, report: &Report) -> Result<String, BoxError> {
    let row = row(report);
    #[cfg(feature = "sealed")]
    if spec.sealed {
        let sealed = crate::sealed::key()?.seal_labels(spec.hash, &row);
        return Ok(sealed.iter().map(|byte| format!("{byte:02x}")).collect());
    }
    if spec.sealed {
        return Err("sealed functions need the feature `sealed` of `nemalite`".into());
    }
    Ok(row)
}

fn row(report: &Report) -> String {
    let mut row = String::new();
    let mut cell = |value: Option<f32>| {
        if let Some(value) = value {
            let _ = write!(row, "{value}");
        }
        row.push(',');
    };
    for value in report.input.iter().chain(&report.answer) {
        cell(Some(*value));
    }
    let right = match &report.verdict {
        Verdict::Right(right) => Some(right),
        _ => None,
    };
    for slot in 0..report.answer.len() {
        cell(right.map(|right| right[slot]));
    }
    let (costs, score) = match report.verdict {
        Verdict::Costs { no, yes } => (Some((no, yes)), None),
        Verdict::Score(score) => (None, Some(score)),
        Verdict::Unknown | Verdict::Right(_) => (None, None),
    };
    cell(costs.map(|(no, _)| no));
    cell(costs.map(|(_, yes)| yes));
    cell(score);
    let _ = write!(row, "{}", report.chance);
    row
}
