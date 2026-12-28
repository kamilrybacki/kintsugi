use serde::{Deserialize, Serialize};

const VERSION: u32 = 2;
const PREAMBLE: &str = "# Records which weights each nematic function is frozen to.\n\
                        # Generated; commit it together with `.seams/`.\n\n";

/// Contents of `nemalite.lock`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lockfile {
    version: u32,
    #[serde(default, rename = "function")]
    functions: Vec<LockEntry>,
}

/// The frozen state of one function.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LockEntry {
    /// Module path plus function name.
    pub function: String,
    pub spec_hash: String,
    /// Path of the weights, relative to the crate root.
    pub artifact: String,
    /// `[inputs, hidden, outputs]`, with as many numbers in the middle as there are hidden layers.
    pub shape: Vec<usize>,
    /// Labelled inputs the weights were trained on.
    pub labels: usize,
    /// Eval cases, all of which pass.
    pub eval_cases: usize,
    /// Laws, all of which are proven.
    pub laws: usize,
    /// What became of the goals, as in `few_missed: 0.83% (1 of 120), at most 1%`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub goals: Vec<String>,
}

/// Why `nemalite.lock` could not be read.
#[derive(Debug, thiserror::Error)]
pub enum LockfileError {
    #[error("malformed nemalite.lock: {0}")]
    Malformed(#[from] toml::de::Error),
    #[error(
        "nemalite.lock has version {0}, but only version {VERSION} is supported; \
         delete it and freeze again"
    )]
    UnsupportedVersion(u32),
}

impl Default for Lockfile {
    fn default() -> Self {
        Self {
            version: VERSION,
            functions: Vec::new(),
        }
    }
}

impl Lockfile {
    pub fn parse(text: &str) -> Result<Self, LockfileError> {
        let lockfile: Self = toml::from_str(text)?;
        if lockfile.version != VERSION {
            return Err(LockfileError::UnsupportedVersion(lockfile.version));
        }
        Ok(lockfile)
    }

    pub fn render(&self) -> String {
        let body = toml::to_string(self).expect("a lockfile only holds plain TOML values");
        format!("{PREAMBLE}{body}")
    }

    /// Adds `entry` or replaces the previous one for the same function. Entries stay sorted, so
    /// that unrelated freezes do not conflict in version control.
    pub fn upsert(&mut self, entry: LockEntry) {
        match self
            .functions
            .binary_search_by(|existing| existing.function.cmp(&entry.function))
        {
            Ok(index) => self.functions[index] = entry,
            Err(index) => self.functions.insert(index, entry),
        }
    }

    /// Puts these goals in place of those that were noted for the function before.
    pub fn note_goals(&mut self, function: &str, goals: Vec<String>) {
        if let Some(entry) = (self.functions.iter_mut()).find(|entry| entry.function == function) {
            entry.goals = goals;
        }
    }

    pub fn functions(&self) -> &[LockEntry] {
        &self.functions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(function: &str, spec_hash: &str) -> LockEntry {
        LockEntry {
            function: function.into(),
            spec_hash: spec_hash.into(),
            artifact: format!(".seams/artifacts/{spec_hash}.bin"),
            shape: vec![2, 8, 1],
            labels: 100,
            eval_cases: 14,
            laws: 1,
            goals: Vec::new(),
        }
    }

    #[test]
    fn round_trips_through_toml() {
        let mut lockfile = Lockfile::default();
        lockfile.upsert(entry("app::is_urgent", "ab"));
        lockfile.upsert(entry("app::other", "cd"));
        assert!(!lockfile.render().contains("goals"));
        let goal = "few_missed: 0.83% (1 of 120), at most 1%";
        lockfile.note_goals("app::is_urgent", vec![goal.into()]);
        assert_eq!(Lockfile::parse(&lockfile.render()).unwrap(), lockfile);
    }

    #[test]
    fn upsert_replaces_by_function_and_keeps_order() {
        let mut lockfile = Lockfile::default();
        lockfile.upsert(entry("app::b", "1"));
        lockfile.upsert(entry("app::a", "2"));
        lockfile.upsert(entry("app::b", "3"));
        let summary: Vec<_> = lockfile
            .functions()
            .iter()
            .map(|entry| (entry.function.as_str(), entry.spec_hash.as_str()))
            .collect();
        assert_eq!(summary, [("app::a", "2"), ("app::b", "3")]);
    }

    #[test]
    fn unknown_versions_are_refused() {
        assert!(matches!(
            Lockfile::parse("version = 1"),
            Err(LockfileError::UnsupportedVersion(1))
        ));
        assert!(matches!(
            Lockfile::parse("nonsense"),
            Err(LockfileError::Malformed(_))
        ));
    }
}
