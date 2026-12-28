use super::Failure;

/// The command line, taken apart.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Arguments {
    pub(super) command: String,
    pub(super) function: Option<String>,
    pub(super) rest: Vec<String>,
    pub(super) count: Option<usize>,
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
