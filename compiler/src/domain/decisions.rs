//! What became of decisions: from the log of a program to labels.

use nemalite::FunctionSpec;
use nemalite::feedback::{Report, Verdict, log_header};

use super::labels::number;
use super::{LockedError, RawSample, SampleError, Source};

/// What is wrong with a log, and in which line.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum LogError {
    #[error(
        "this isn't a log of `{function}` as it's declared now, which begins with `{expected}`"
    )]
    Header {
        function: &'static str,
        expected: String,
    },
    #[error("line {line}: expected {expected} columns, got {actual}")]
    Columns {
        line: usize,
        expected: usize,
        actual: usize,
    },
    #[error("line {line}: `{value}` is not a number")]
    NotANumber { line: usize, value: String },
    #[error("line {line}: {source}")]
    Invalid { line: usize, source: SampleError },
    #[error("line {line}: {source}")]
    Locked { line: usize, source: LockedError },
}

/// Reads what a [`FileLog`](nemalite::feedback::FileLog) has written, oldest first. People may have
/// filled in the right answers.
///
/// A last line without an end is left out: the program may be writing it right now. Rows of a sealed
/// function are encrypted, and `unseal` is asked to open them.
pub fn read_log(
    spec: &FunctionSpec,
    text: &str,
    unseal: impl Fn(&[u8]) -> Result<String, LockedError>,
) -> Result<Vec<Report>, LogError> {
    let expected = log_header(spec);
    let complete = text.rfind('\n').map_or("", |end| &text[..end]);
    let mut lines = complete.lines().map(str::trim).enumerate();
    if lines.next().is_none_or(|(_, line)| line != expected) {
        return Err(LogError::Header {
            function: spec.name,
            expected,
        });
    }
    let lines = lines.filter(|(_, text)| !text.is_empty());
    lines
        .map(|(index, text)| {
            let line = index + 1;
            if !spec.sealed {
                return read_row(spec, line, text);
            }
            let bytes: Option<Vec<u8>> = (text.as_bytes().chunks(2))
                .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok())
                .collect();
            let row = unseal(&bytes.unwrap_or_default())
                .map_err(|source| LogError::Locked { line, source })?;
            read_row(spec, line, &row)
        })
        .collect()
}

fn read_row(spec: &FunctionSpec, line: usize, text: &str) -> Result<Report, LogError> {
    let (inputs, outputs) = (spec.inputs.len(), spec.outputs.len());
    let cells = text.split(',').map(|cell| match cell.trim() {
        "" => Ok(None),
        cell => (number(cell).map(Some)).ok_or_else(|| LogError::NotANumber {
            line,
            value: cell.to_owned(),
        }),
    });
    let cells = cells.collect::<Result<Vec<_>, _>>()?;
    let expected = inputs + 2 * outputs + 4;
    if cells.len() != expected {
        return Err(LogError::Columns {
            line,
            expected,
            actual: cells.len(),
        });
    }
    let known = |cells: &[Option<f32>]| cells.iter().copied().collect::<Option<Vec<_>>>();
    let missing = |_| LogError::NotANumber {
        line,
        value: String::new(),
    };
    let (input, rest) = cells.split_at(inputs);
    let (answer, rest) = rest.split_at(outputs);
    let (right, rest) = rest.split_at(outputs);
    let input = known(input).ok_or(()).map_err(missing)?;
    let answer = known(answer).ok_or(()).map_err(missing)?;
    let verdict = match (known(right), rest) {
        (Some(right), _) => Verdict::Right(right),
        (None, &[Some(no), Some(yes), ..]) => Verdict::Costs { no, yes },
        (None, &[_, _, Some(score), _]) => Verdict::Score(score),
        _ => Verdict::Unknown,
    };
    let target = match &verdict {
        Verdict::Right(right) => right.clone(),
        _ => vec![0.0; outputs],
    };
    (RawSample::new(input.clone(), target).encode(spec))
        .map_err(|source| LogError::Invalid { line, source })?;
    let chance = rest[3].filter(|chance| *chance > 0.0 && *chance <= 1.0);
    Ok(Report {
        input,
        answer,
        chance: chance.unwrap_or(1.0),
        verdict,
    })
}

/// The label that follows from a report on its own. A score says too little for that.
pub fn label_of(report: &Report) -> Option<RawSample> {
    match report.verdict {
        Verdict::Right(ref right) => {
            let label = RawSample::new(report.input.clone(), right.clone());
            Some(label.by(Source::Feedback))
        }
        Verdict::Costs { no, yes } => {
            let better = f32::from(u8::from(yes < no));
            priced(report.input.clone(), better, (no - yes).abs())
        }
        Verdict::Score(_) | Verdict::Unknown => None,
    }
}

/// A label that matters as much as it would cost to ignore it. `None` if it doesn't matter at all.
pub(crate) fn priced(input: Vec<f32>, better: f32, weight: f32) -> Option<RawSample> {
    let label = RawSample::new(input, [better]).by(Source::Metric);
    let matters = weight > 0.0 && weight.is_finite();
    matters.then_some(RawSample { weight, ..label })
}

#[cfg(test)]
mod tests {
    use super::super::SAMPLE_SPEC as SPEC;
    use super::*;

    const HEADER: &str = "load,idle,given result,=result,cost of no,cost of yes,score,chance\n";

    fn read(log: &str) -> Result<Vec<Report>, LogError> {
        read_log(&SPEC, log, |_| unreachable!("nothing is sealed"))
    }

    #[test]
    fn every_kind_of_row_is_understood() {
        let log = format!(
            "{HEADER}9.5,0,1,,,,,1\n1,0,1,0,,,,1\n2,0,0,true,,,,1\n3,0,0,,80,5,,1\n\
             4,1,0,,,,-2.5,0.1\n5,0,1,,,,"
        );
        let reports = read(&log).unwrap();
        let verdicts: Vec<_> = reports.iter().map(|one| one.verdict.clone()).collect();
        assert_eq!(
            verdicts,
            [
                Verdict::Unknown,
                Verdict::Right(vec![0.0]),
                Verdict::Right(vec![1.0]),
                Verdict::Costs { no: 80.0, yes: 5.0 },
                Verdict::Score(-2.5),
            ]
        );
        assert_eq!(reports[4].chance, 0.1);

        let labels: Vec<_> = reports.iter().filter_map(label_of).collect();
        assert_eq!(labels.len(), 3);
        assert_eq!(labels[0].source, Source::Feedback);
        let costly = &labels[2];
        assert_eq!((costly.target[0], costly.weight), (1.0, 75.0));
    }

    #[test]
    fn answers_that_cost_the_same_teach_nothing() {
        let log = format!("{HEADER}3,0,0,,5,5,,1\n");
        let reports = read(&log).unwrap();
        assert_eq!(label_of(&reports[0]), None);
    }

    #[test]
    fn mistakes_are_pointed_out() {
        for (log, hint) in [
            (String::new(), "begins with `load,idle,given result"),
            ("load,=result\n1,1\n".into(), "as it's declared now"),
            (
                format!("{HEADER}1,0,1\n"),
                "line 2: expected 8 columns, got 3",
            ),
            (format!("{HEADER}1,0,x,,,,,1\n"), "line 2: `x` is not"),
            (format!("{HEADER}\n1,,1,,,,,1\n"), "line 3: `` is not"),
            (
                format!("{HEADER}1,0,1,0.5,,,,1\n"),
                "line 2: output `result`",
            ),
        ] {
            let error = read(&log).unwrap_err().to_string();
            assert!(error.contains(hint), "{log:?} gave {error}");
        }
    }
}
