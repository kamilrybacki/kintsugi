use std::fmt::Write;

const VERSION: u32 = 2;
const PREAMBLE: &str = "# Records which weights each nematic function is frozen to.\n\
                        # Generated; commit it together with `.nemalite/`.\n\n";

/// Contents of `nemalite.lock`.
///
/// The file is TOML, but only the few kinds of lines that are ever written there. That is not worth a
/// dependency for everybody whose program learns.
#[derive(Clone, Debug, PartialEq)]
pub struct Lockfile {
    version: u32,
    functions: Vec<LockEntry>,
}

/// The frozen state of one function.
#[derive(Clone, Debug, Default, PartialEq)]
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
    pub goals: Vec<String>,
}

/// Why `nemalite.lock` could not be read.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LockfileError {
    #[error(
        "malformed nemalite.lock, line {line}: {problem}; restore it, or delete it and freeze again"
    )]
    Malformed { line: usize, problem: String },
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
        let mut lockfile = Self {
            version: 0,
            functions: Vec::new(),
        };
        // Lines are counted from 1.
        for (line, text) in (1..).zip(text.lines().map(str::trim)) {
            let malformed = |problem: String| LockfileError::Malformed { line, problem };
            if text.is_empty() || text.starts_with('#') {
                continue;
            }
            if text == "[[function]]" {
                lockfile.functions.push(LockEntry::default());
                continue;
            }
            let (key, value) = (text.split_once('='))
                .map(|(key, value)| (key.trim(), value.trim()))
                .ok_or_else(|| malformed(format!("expected `key = value`, got `{text}`")))?;
            let known = match lockfile.functions.last_mut() {
                None if key == "version" => value.parse().ok().map(|new| lockfile.version = new),
                None => return Err(malformed(format!("`{key}` belongs to no function"))),
                Some(entry) => match key {
                    "function" => string(value).map(|new| entry.function = new),
                    "spec_hash" => string(value).map(|new| entry.spec_hash = new),
                    "artifact" => string(value).map(|new| entry.artifact = new),
                    "shape" => list(value, |one| one.parse().ok()).map(|new| entry.shape = new),
                    "labels" => value.parse().ok().map(|new| entry.labels = new),
                    "eval_cases" => value.parse().ok().map(|new| entry.eval_cases = new),
                    "laws" => value.parse().ok().map(|new| entry.laws = new),
                    "goals" => list(value, string).map(|new| entry.goals = new),
                    _ => return Err(malformed(format!("`{key}` is unknown"))),
                },
            };
            known.ok_or_else(|| malformed(format!("`{value}` is no value for `{key}`")))?;
        }
        if lockfile.version != VERSION {
            return Err(LockfileError::UnsupportedVersion(lockfile.version));
        }
        Ok(lockfile)
    }

    pub fn render(&self) -> String {
        let mut text = format!("{PREAMBLE}version = {}\n", self.version);
        for entry in &self.functions {
            let shape: Vec<_> = entry.shape.iter().map(usize::to_string).collect();
            let _ = write!(
                text,
                "\n[[function]]\n\
                 function = {}\n\
                 spec_hash = {}\n\
                 artifact = {}\n\
                 shape = [{}]\n\
                 labels = {}\n\
                 eval_cases = {}\n\
                 laws = {}\n",
                quoted(&entry.function),
                quoted(&entry.spec_hash),
                quoted(&entry.artifact),
                shape.join(", "),
                entry.labels,
                entry.eval_cases,
                entry.laws,
            );
            if !entry.goals.is_empty() {
                let goals: Vec<_> = entry.goals.iter().map(|goal| quoted(goal)).collect();
                let _ = writeln!(text, "goals = [{}]", goals.join(", "));
            }
        }
        text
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

fn quoted(text: &str) -> String {
    let mut quoted = String::from('"');
    for c in text.chars() {
        match c {
            '"' | '\\' => quoted.extend(['\\', c]),
            c if c.is_control() => {
                let _ = write!(quoted, "\\u{:04X}", c as u32);
            }
            c => quoted.push(c),
        }
    }
    quoted.push('"');
    quoted
}

/// Takes a string off the beginning of `text` and returns what follows, too.
fn take_string(text: &str) -> Option<(String, &str)> {
    // What TOML calls a literal string, without any escapes.
    if let Some(rest) = text.strip_prefix('\'') {
        let (string, rest) = rest.split_once('\'')?;
        return Some((string.to_owned(), rest));
    }
    let rest = text.strip_prefix('"')?;
    let mut string = String::new();
    let mut chars = rest.char_indices();
    while let Some((at, c)) = chars.next() {
        match c {
            '"' => return Some((string, &rest[at + 1..])),
            '\\' => string.push(match chars.next()?.1 {
                'n' => '\n',
                't' => '\t',
                'r' => '\r',
                'u' => {
                    let digits: String = chars.by_ref().take(4).map(|(_, c)| c).collect();
                    char::from_u32(u32::from_str_radix(&digits, 16).ok()?)?
                }
                c @ ('"' | '\\') => c,
                _ => return None,
            }),
            c => string.push(c),
        }
    }
    None
}

fn string(text: &str) -> Option<String> {
    take_string(text)
        .filter(|(_, rest)| rest.is_empty())
        .map(|(string, _)| string)
}

/// Commas inside of strings don't separate anything.
fn list<T>(text: &str, read: impl Fn(&str) -> Option<T>) -> Option<Vec<T>> {
    let mut rest = text.strip_prefix('[')?.strip_suffix(']')?.trim();
    let mut items = Vec::new();
    while !rest.is_empty() {
        let end = match take_string(rest) {
            Some((_, after)) => rest.len() - after.len(),
            None => rest.find(',').unwrap_or(rest.len()),
        };
        items.push(read(rest[..end].trim())?);
        rest = rest[end..].trim_start();
        rest = match rest.strip_prefix(',') {
            Some(more) => more.trim_start(),
            None if rest.is_empty() => rest,
            None => return None,
        };
    }
    Some(items)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(function: &str, spec_hash: &str) -> LockEntry {
        LockEntry {
            function: function.into(),
            spec_hash: spec_hash.into(),
            artifact: format!(".nemalite/artifacts/{spec_hash}.bin"),
            shape: vec![2, 8, 1],
            labels: 100,
            eval_cases: 14,
            laws: 1,
            goals: Vec::new(),
        }
    }

    #[test]
    fn files_of_earlier_versions_stay_as_they_are() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        for folder in ["docs/source/example", "examples/receipts", "examples/worm"] {
            let text = std::fs::read_to_string(root.join(folder).join("nemalite.lock")).unwrap();
            // Git may have changed the line ends on Windows.
            let text = text.replace("\r\n", "\n");
            assert_eq!(Lockfile::parse(&text).unwrap().render(), text, "{folder}");
        }
    }

    #[test]
    fn strings_survive_whatever_is_in_them() {
        let nasty = r#"a "quote", a \ and a ], or [x = 1]"#.to_owned() + "\n\t\u{1}ż";
        let mut lockfile = Lockfile::default();
        lockfile.upsert(entry(&nasty, "ab"));
        lockfile.note_goals(&nasty, vec![nasty.clone(), String::new(), "b".into()]);
        assert_eq!(Lockfile::parse(&lockfile.render()).unwrap(), lockfile);
        assert_eq!(string("'C:\\x'").as_deref(), Some("C:\\x"));
    }

    #[test]
    fn mistakes_name_the_line() {
        for (rest, hint) in [
            ("labels = 1", "line 2: `labels` belongs to no function"),
            ("[[function]]\nlabels = many", "line 3: `many` is no value"),
            ("[[function]]\nshape = [2, 8, 1", "line 3: `[2, 8, 1` is no"),
            ("[[function]]\ncolor = 1", "line 3: `color` is unknown"),
            ("[[function]]\nfunction = \"a", "is no value for `function`"),
        ] {
            let error = Lockfile::parse(&format!("version = 2\n{rest}")).unwrap_err();
            assert!(error.to_string().contains(hint), "{error}");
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
            Err(LockfileError::Malformed { line: 1, .. })
        ));
    }
}
