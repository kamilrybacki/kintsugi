use super::Failure;
use crate::domain::Source;

/// The command line, taken apart.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Arguments {
    pub(super) command: String,
    pub(super) function: Option<String>,
    pub(super) rest: Vec<String>,
    pub(super) count: Option<usize>,
    /// Percent of right answers that a judge needs.
    pub(super) pass: Option<usize>,
    /// Who has labelled.
    pub(super) by: Source,
    /// Where labels are from that don't say so themselves.
    pub(super) from: Option<String>,
    pub(super) near_failures: bool,
    pub(super) without_labels: bool,
    pub(super) replace: bool,
    pub(super) json: bool,
}

impl Arguments {
    pub(super) fn parse(arguments: &[String]) -> Result<Self, Failure> {
        let mut parsed = Self::default();
        let mut words = Vec::new();
        let mut arguments = arguments.iter();
        while let Some(argument) = arguments.next() {
            match argument.as_str() {
                "--json" => parsed.json = true,
                "--near-failures" => parsed.near_failures = true,
                "--without-labels" => parsed.without_labels = true,
                "--replace" => parsed.replace = true,
                "-n" | "--count" => {
                    let count = arguments.next().and_then(|count| count.parse().ok());
                    let count = count.filter(|&count| count > 0);
                    let hint = || Failure::Usage(format!("`{argument}` needs a number above 0"));
                    parsed.count = Some(count.ok_or_else(hint)?);
                }
                "--pass" => {
                    let percent = arguments.next().and_then(|percent| percent.parse().ok());
                    let percent = percent.filter(|percent| *percent <= 100);
                    let hint = || Failure::Usage("`--pass` needs a number up to 100".into());
                    parsed.pass = Some(percent.ok_or_else(hint)?);
                }
                "--by" => {
                    let source = arguments.next().and_then(|name| Source::from_name(name));
                    let source = source.filter(|source| *source != Source::Unsaid);
                    let hint = "`--by` needs `person`, `feedback`, `metric` or `judge`";
                    parsed.by = source.ok_or_else(|| Failure::Usage(hint.into()))?;
                }
                "--from" => {
                    let origin = arguments.next().filter(|name| !name.starts_with("--"));
                    let hint = "`--from` needs the name of a customer, a server or whatever it is";
                    parsed.from = Some(origin.ok_or(Failure::Usage(hint.into()))?.clone());
                }
                "-h" | "--help" => words.insert(0, "help".to_owned()),
                // Negative numbers and `-` for stdin are values.
                option if option.starts_with("--") => {
                    return Err(Failure::Usage(format!("there is no option `{option}`")));
                }
                word => words.push(word.to_owned()),
            }
        }
        let mut words = words.into_iter();
        parsed.command = words.next().unwrap_or_else(|| "status".to_owned());
        parsed.function = words.next();
        parsed.rest = words.collect();
        Ok(parsed)
    }
}
