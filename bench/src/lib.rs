//! What the programs of the benchmark share.

use compiler::adapters::LocalEvalRunner;
use compiler::domain::{EvalReport, EvalSuite};
use compiler::ports::EvalRunner;
use nemalite::WeightArtifact;
use nemalite::domain::{Activation, Asked, Feature, FunctionSpec, Hidden, RawCase, SpecHash};

pub type Failure = Box<dyn std::error::Error + Send + Sync>;

/// A task needs an eval case. This one has two, and that's how they are told from the single ones that answers
/// are compared with. They always pass.
#[derive(Debug)]
pub struct WithoutCases;

impl EvalRunner for WithoutCases {
    fn evaluate(
        &self,
        spec: &FunctionSpec,
        weights: &WeightArtifact,
        suite: &EvalSuite,
    ) -> EvalReport {
        if suite.cases().len() == 2 {
            return EvalReport {
                cases: 2,
                loss: 0.0,
                failures: Vec::new(),
            };
        }
        LocalEvalRunner::default().evaluate(spec, weights, suite)
    }
}

/// Rows of numbers with the class in the last column, and what the first line says about the others.
#[derive(Debug)]
pub struct Table {
    pub inputs: Vec<Feature>,
    pub rows: Vec<Vec<f32>>,
    /// Where each row is from. Empty unless the first column is called `from`.
    pub origins: Vec<String>,
}

impl Table {
    pub fn read(path: &str) -> Result<Self, Failure> {
        let text = std::fs::read_to_string(path)?;
        let mut lines = text.lines();
        let mut columns: Vec<_> = lines.next().ok_or("an empty file")?.split(',').collect();
        columns.pop();
        let mut origins = Vec::new();
        let has_origins = columns.first() == Some(&"from");
        if has_origins {
            columns.remove(0);
        }
        let rows = lines.map(|line| {
            let mut cells = line.split(',');
            if has_origins {
                origins.extend(cells.next().map(str::to_owned));
            }
            cells.map(str::parse).collect()
        });
        let rows = rows.collect::<Result<_, _>>()?;
        Ok(Self {
            inputs: columns.into_iter().map(feature).collect(),
            rows,
            origins,
        })
    }

    pub fn class_of(&self, row: &[f32]) -> usize {
        row[self.inputs.len()] as usize
    }

    /// A single flag for two classes, and one flag each for more.
    pub fn outputs(&self) -> Vec<Feature> {
        let most = self.rows.iter().map(|row| self.class_of(row)).max();
        match most.unwrap_or(1) {
            0 | 1 => vec![Feature::flag("yes")],
            most => vec![Feature::flag("option"); most + 1],
        }
    }

    pub fn spec(&self, hidden: Hidden) -> FunctionSpec {
        let outputs = self.outputs();
        FunctionSpec {
            hash: SpecHash::from_raw(1),
            name: "decide",
            module: "bench",
            behavior: "",
            inputs: self.inputs.clone().leak(),
            asked: match outputs.len() {
                1 => Asked::YesOrNo,
                _ => Asked::Largest,
            },
            outputs: outputs.leak(),
            activation: Activation::Sigmoid,
            hidden,
            sealed: false,
            crate_root: "",
        }
    }

    /// See [`WithoutCases`].
    pub fn cases(&self) -> Vec<RawCase> {
        let case = |value: f32| RawCase {
            input: (self.inputs.iter())
                .map(|feature| feature.denormalize(value))
                .collect(),
            expected: one_hot(0, self.outputs().len()),
        };
        vec![case(0.0), case(1.0)]
    }
}

fn feature(column: &str) -> Feature {
    let mut parts = column.split(':');
    let name: &'static str = parts.next().expect("a name").to_owned().leak();
    let number = |part: Option<&str>| part.and_then(|part| part.parse().ok());
    match (number(parts.next()), number(parts.next())) {
        (Some(min), Some(max)) => Feature::range(name, min, max),
        _ => Feature::flag(name),
    }
}

pub fn one_hot(class: usize, outputs: usize) -> Vec<f32> {
    match outputs {
        1 => vec![class as f32],
        count => (0..count).map(|i| f32::from(i == class)).collect(),
    }
}

/// The position of the likeliest class. A single flag stands for two of them.
pub fn class(answer: &[f32]) -> usize {
    match answer {
        [yes] => usize::from(*yes > 0.5),
        all => (1..all.len()).fold(0, |best, i| if all[i] > all[best] { i } else { best }),
    }
}

/// How many neurons `HIDDEN` asks for: `auto` or a number, and 16 without it.
pub fn hidden() -> Result<Hidden, Failure> {
    Ok(match std::env::var("HIDDEN") {
        Ok(hidden) if hidden == "auto" => Hidden::Grown,
        Ok(hidden) => Hidden::Neurons(hidden.parse()?),
        Err(_) => Hidden::Neurons(16),
    })
}
