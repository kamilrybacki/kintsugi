use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::fmt::Write;

use nemalite::FunctionSpec;

use super::{Dataset, RawSample, SampleError, feature_names};

/// Everything a teacher has labelled for one function, with one label per input.
///
/// Always in the same order, no matter how the labels arrived. Together with deterministic training
/// this makes weights a pure function of their labels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LabelSet(BTreeMap<Vec<i32>, RawSample>);

/// What is wrong with a label file, and in which line.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum LabelsError {
    #[error("the header should be `{expected}`")]
    Header { expected: String },
    #[error("line {line} has no label")]
    Unlabelled { line: usize },
    #[error("line {line}: `{value}` is not a number")]
    NotANumber { line: usize, value: String },
    #[error("line {line}: {source}")]
    Invalid { line: usize, source: SampleError },
    #[error("line {line}: this input has a different label further up")]
    Contradiction { line: usize },
}

impl LabelSet {
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether there is a label for this input, given in natural units.
    pub fn contains(&self, input: &[f32]) -> bool {
        self.0.contains_key(&sort_key(input))
    }

    pub fn samples(&self) -> impl Iterator<Item = &RawSample> {
        self.0.values()
    }

    /// Keeps the label an input already has, if any. Returns whether the sample was added.
    pub fn insert(&mut self, sample: RawSample) -> bool {
        match self.0.entry(sort_key(&sample.input)) {
            Entry::Vacant(entry) => {
                entry.insert(sample);
                true
            }
            Entry::Occupied(_) => false,
        }
    }

    /// Puts the label in place of the one the input already has, which it returns.
    pub fn correct(&mut self, sample: RawSample) -> Option<RawSample> {
        self.0.insert(sort_key(&sample.input), sample)
    }

    /// Forgets every input that `other` doesn't have. Returns how many that were.
    pub fn keep_inputs_of(&mut self, other: &Self) -> usize {
        let before = self.len();
        self.0.retain(|input, _| other.0.contains_key(input));
        before - self.len()
    }

    pub fn extend(&mut self, dataset: Dataset) {
        for sample in dataset.samples {
            self.insert(sample);
        }
    }

    /// One line per input, readable and editable by people. Outputs are marked with `=`.
    pub fn to_csv(&self, spec: &FunctionSpec) -> String {
        let mut text = header(spec);
        text.push('\n');
        for sample in self.samples() {
            for (index, value) in sample.input.iter().chain(&sample.target).enumerate() {
                let separator = if index == 0 { "" } else { "," };
                let _ = write!(text, "{separator}{value}");
            }
            text.push('\n');
        }
        text
    }

    pub fn from_csv(spec: &FunctionSpec, text: &str) -> Result<Self, LabelsError> {
        let expected = header(spec);
        let mut lines = text.lines().map(str::trim).enumerate();
        if lines.next().is_none_or(|(_, line)| line != expected) {
            return Err(LabelsError::Header { expected });
        }
        let mut labels = Self::default();
        for (index, text) in lines.filter(|(_, text)| !text.is_empty()) {
            let line = index + 1;
            let mut values = text
                .split(',')
                .enumerate()
                .map(|(slot, value)| match value.trim() {
                    "" if slot >= spec.inputs.len() => Err(LabelsError::Unlabelled { line }),
                    "true" => Ok(1.0),
                    "false" => Ok(0.0),
                    value => value.parse().map_err(|_| LabelsError::NotANumber {
                        line,
                        value: value.to_owned(),
                    }),
                })
                .collect::<Result<Vec<f32>, _>>()?;
            let target = values.split_off(spec.inputs.len().min(values.len()));
            let sample = RawSample::new(values, target);
            if let Err(source) = sample.encode(spec) {
                return Err(LabelsError::Invalid { line, source });
            }
            let known = labels.0.get(&sort_key(&sample.input));
            if known.is_some_and(|known| known.target != sample.target) {
                return Err(LabelsError::Contradiction { line });
            }
            labels.insert(sample);
        }
        Ok(labels)
    }
}

fn header(spec: &FunctionSpec) -> String {
    let outputs = feature_names(spec.outputs);
    let outputs = outputs.iter().map(|name| format!("={name}"));
    let names: Vec<_> = feature_names(spec.inputs)
        .into_iter()
        .chain(outputs)
        .collect();
    names.join(",")
}

/// Integers that compare like the floats they stand for. Both zeros count as the same input.
fn sort_key(input: &[f32]) -> Vec<i32> {
    input
        .iter()
        .map(|value| {
            let bits = (value + 0.0).to_bits() as i32;
            bits ^ (((bits >> 31) as u32) >> 1) as i32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::SAMPLE_SPEC as SPEC;
    use super::*;

    fn labels(samples: &[([f32; 2], f32)]) -> LabelSet {
        let mut labels = LabelSet::default();
        for (input, target) in samples {
            labels.insert(RawSample::new(*input, [*target]));
        }
        labels
    }

    #[test]
    fn order_of_arrival_does_not_matter() {
        let samples = [([9.5, 0.0], 1.0), ([-1.0, 1.0], 0.0), ([0.25, 0.0], 0.0)];
        let mut reversed = samples;
        reversed.reverse();
        assert_eq!(labels(&samples), labels(&reversed));
        let first: Vec<_> = labels(&samples).samples().map(|s| s.input[0]).collect();
        assert_eq!(first, [-1.0, 0.25, 9.5]);
    }

    #[test]
    fn the_first_label_of_an_input_stays() {
        let labels = labels(&[([0.0, 0.0], 1.0), ([-0.0, 0.0], 0.0)]);
        assert_eq!(labels.len(), 1);
        assert_eq!(labels.samples().next().unwrap().target, [1.0]);
    }

    #[test]
    fn corrections_replace_a_label() {
        let mut labels = labels(&[([1.0, 0.0], 1.0)]);
        let old = labels.correct(RawSample::new([1.0, 0.0], [0.0]));
        assert_eq!(old.unwrap().target, [1.0]);
        assert_eq!(labels.samples().next().unwrap().target, [0.0]);
        assert_eq!(labels.len(), 1);
    }

    #[test]
    fn flags_can_be_spelled_out() {
        let spelled = "load,idle,=result\n0.5,true,false\n";
        let numbers = "load,idle,=result\n0.5,1,0\n";
        assert_eq!(
            LabelSet::from_csv(&SPEC, spelled),
            LabelSet::from_csv(&SPEC, numbers)
        );
    }

    #[test]
    fn csv_round_trips_exactly() {
        let labels = labels(&[([0.1, 0.0], 0.0), ([1.0 / 3.0, 1.0], 1.0)]);
        let csv = labels.to_csv(&SPEC);
        assert_eq!(csv, "load,idle,=result\n0.1,0,0\n0.33333334,1,1\n");
        assert_eq!(LabelSet::from_csv(&SPEC, &csv), Ok(labels));
    }

    #[test]
    fn mistakes_in_edited_files_are_pointed_out() {
        for (rows, hint) in [
            ("load,=result\n", "header should be `load,idle,=result`"),
            ("load,idle,=result\n1,0,maybe\n", "line 2: `maybe`"),
            ("load,idle,=result\n1,0,1\n2,0,\n", "line 3 has no label"),
            (
                "load,idle,=result\n1,0,1\n\n1,0\n",
                "line 4: expected 1 output",
            ),
            ("load,idle,=result\n1,0,0.5\n", "line 2: output `result`"),
            (
                "load,idle,=result\n1,0,1\n1,0,0\n",
                "line 3: this input has",
            ),
        ] {
            let error = LabelSet::from_csv(&SPEC, rows).unwrap_err().to_string();
            assert!(error.contains(hint), "{rows:?} gave {error}");
        }
    }
}
