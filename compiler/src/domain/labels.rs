use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::sync::Arc;

use nemalite::FunctionSpec;

use super::{Dataset, RawSample, SampleError, Source, feature_names};

/// Everything that is known about the right answers of one function.
///
/// An input has one label, because there is one right answer. Only what a metric has measured can be
/// there several times: the same case can end one way today and the other way tomorrow, and how often it
/// does says how likely that is.
///
/// Always in the same order, no matter how the labels arrived. Together with deterministic training this
/// makes weights a pure function of their labels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LabelSet(BTreeMap<Vec<i32>, Vec<RawSample>>);

/// What became of a label that was meant to replace another one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Correction {
    /// The input had none.
    Added,
    /// It had another one.
    Changed,
    /// It had the same one.
    Confirmed,
    /// It has one that is trusted more, which stays.
    Refused,
}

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
    #[error(
        "line {line}: this input has a different label further up. If both have happened, they are by `metric`"
    )]
    Contradiction { line: usize },
    #[error(
        "line {line}: a label is by `person`, `feedback`, `metric` or `judge`, not by `{name}`"
    )]
    UnknownSource { line: usize, name: String },
    #[error("line {line}: a weight has to be a number above 0")]
    Weight { line: usize },
}

impl FromIterator<RawSample> for LabelSet {
    fn from_iter<I: IntoIterator<Item = RawSample>>(samples: I) -> Self {
        let mut labels = Self::default();
        for sample in samples {
            labels.insert(sample);
        }
        labels
    }
}

/// Labels of the same input that came later are only of use if there is a chance that both are right.
fn are_outcomes(known: &[RawSample], new: &RawSample) -> bool {
    new.source == Source::Metric && known.iter().all(|one| one.source == Source::Metric)
}

/// What puts several outcomes for the same input in order.
fn place(outcome: &RawSample) -> (Vec<i32>, Vec<i32>, Option<Arc<str>>) {
    let RawSample {
        target,
        weight,
        origin,
        ..
    } = outcome;
    (sort_key(target), sort_key(&[*weight]), origin.clone())
}

impl LabelSet {
    pub fn len(&self) -> usize {
        self.0.values().map(Vec::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether there is a label for this input, given in natural units.
    pub fn contains(&self, input: &[f32]) -> bool {
        self.0.contains_key(&sort_key(input))
    }

    /// Who has labelled this input, given in natural units.
    pub fn source_of(&self, input: &[f32]) -> Option<Source> {
        self.0.get(&sort_key(input)).map(|known| known[0].source)
    }

    pub fn samples(&self) -> impl Iterator<Item = &RawSample> {
        self.0.values().flatten()
    }

    /// What is known about each input. More than one label if a metric has measured several outcomes.
    pub fn inputs(&self) -> impl Iterator<Item = &[RawSample]> {
        self.0.values().map(Vec::as_slice)
    }

    /// Keeps the label an input already has, if any, unless the new one is from a source that is
    /// trusted more. Returns whether the sample was added.
    pub fn insert(&mut self, sample: RawSample) -> bool {
        match self.0.entry(sort_key(&sample.input)) {
            Entry::Vacant(entry) => {
                entry.insert(vec![sample]);
                true
            }
            Entry::Occupied(mut entry) if entry.get()[0].source < sample.source => {
                entry.insert(vec![sample]);
                true
            }
            Entry::Occupied(_) => false,
        }
    }

    /// The same for something that was measured. Next to earlier outcomes for the same input it's one
    /// more, even if it says the opposite.
    pub fn observe(&mut self, sample: RawSample) -> bool {
        match self.0.get_mut(&sort_key(&sample.input)) {
            Some(known) if are_outcomes(known, &sample) => {
                let at = known.partition_point(|one| place(one) <= place(&sample));
                known.insert(at, sample);
                true
            }
            _ => self.insert(sample),
        }
    }

    /// Puts the label in place of what is known about the input already, unless that is from a source that is
    /// trusted more. What the language model says doesn't undo what a person has said.
    pub fn correct(&mut self, sample: RawSample) -> Correction {
        self.correct_with(&[sample])
    }

    /// The same for all outcomes of one input, as [`inputs`](Self::inputs) returns them.
    ///
    /// # Panics
    /// If there are none.
    pub fn correct_with(&mut self, new: &[RawSample]) -> Correction {
        match self.0.entry(sort_key(&new[0].input)) {
            Entry::Vacant(entry) => {
                entry.insert(new.to_vec());
                Correction::Added
            }
            Entry::Occupied(entry) if entry.get()[0].source > new[0].source => Correction::Refused,
            Entry::Occupied(mut entry) => {
                let old = entry.insert(new.to_vec());
                let targets = |of: &[RawSample]| -> Vec<_> {
                    of.iter().map(|one| one.target.clone()).collect()
                };
                if targets(&old) == targets(new) {
                    Correction::Confirmed
                } else {
                    Correction::Changed
                }
            }
        }
    }

    /// Says of all labels that don't name an origin that they are from this one.
    #[must_use]
    pub fn all_of(mut self, origin: &str) -> Self {
        for known in self.0.values_mut() {
            for sample in known.iter_mut().filter(|one| one.origin.is_none()) {
                *sample = sample.clone().of(origin);
            }
            known.sort_by_key(place);
        }
        self
    }

    /// How many different origins the labels name.
    pub fn origins(&self) -> usize {
        let names: BTreeSet<_> = self
            .samples()
            .filter_map(|one| one.origin.as_deref())
            .collect();
        names.len()
    }

    /// How many labels each source has given, without those that have none.
    pub fn sources(&self) -> Vec<(Source, usize)> {
        let count = |source| self.samples().filter(|one| one.source == source).count();
        let counts = Source::ALL.into_iter().rev().map(|one| (one, count(one)));
        counts.filter(|(_, count)| *count > 0).collect()
    }

    /// Forgets every input that `other` doesn't have. Returns how many that were.
    pub fn keep_inputs_of(&mut self, other: &Self) -> usize {
        let before = self.0.len();
        self.0.retain(|input, _| other.0.contains_key(input));
        before - self.0.len()
    }

    pub fn extend(&mut self, dataset: Dataset) {
        for sample in dataset.samples {
            self.insert(sample);
        }
    }

    /// One line per label, readable and editable by people. Outputs are marked with `=`. There are
    /// columns for the source, the origin and the weight if any label has one.
    pub fn to_csv(&self, spec: &FunctionSpec) -> String {
        let has_source = self.samples().any(|one| one.source != Source::Unsaid);
        let has_origin = self.samples().any(|one| one.origin.is_some());
        let has_weight = self.samples().any(|one| one.weight != 1.0);
        let mut text = header(spec);
        for (has_it, name) in [has_source, has_origin, has_weight].iter().zip(MORE) {
            if *has_it {
                let _ = write!(text, ",{name}");
            }
        }
        text.push('\n');
        for sample in self.samples() {
            for (index, value) in sample.input.iter().chain(&sample.target).enumerate() {
                let separator = if index == 0 { "" } else { "," };
                let _ = write!(text, "{separator}{value}");
            }
            if has_source {
                let _ = write!(text, ",{}", sample.source.name());
            }
            if has_origin {
                let _ = write!(text, ",{}", sample.origin.as_deref().unwrap_or_default());
            }
            if has_weight {
                let _ = write!(text, ",{}", sample.weight);
            }
            text.push('\n');
        }
        text
    }

    pub fn from_csv(spec: &FunctionSpec, text: &str) -> Result<Self, LabelsError> {
        Self::from_csv_by(spec, text, Source::Unsaid)
    }

    /// The same if somebody says who has labelled all of it, whatever the file says.
    pub fn from_csv_by(spec: &FunctionSpec, text: &str, by: Source) -> Result<Self, LabelsError> {
        let expected = header(spec);
        let mut lines = text.lines().map(str::trim).enumerate();
        let more = lines
            .next()
            .and_then(|(_, line)| line.strip_prefix(&expected))
            .filter(|more| more.is_empty() || more.starts_with(','));
        let mut more = more.map(|more| more.split(',').skip(1).peekable());
        let mut has = |name: &str| -> bool {
            let found = more
                .as_mut()
                .and_then(|more| more.next_if(|next| next.trim() == name));
            found.is_some()
        };
        let [has_source, has_origin, has_weight] = MORE.map(&mut has);
        if more.is_none_or(|mut more| more.next().is_some()) {
            return Err(LabelsError::Header { expected });
        }
        let mut labels = Self::default();
        for (index, text) in lines.filter(|(_, text)| !text.is_empty()) {
            let line = index + 1;
            let mut cells: Vec<_> = text.split(',').map(str::trim).collect();
            let columns = spec.inputs.len() + spec.outputs.len();
            let mut more = cells.split_off(columns.min(cells.len())).into_iter();
            let mut values = cells
                .into_iter()
                .enumerate()
                .map(|(slot, value)| match value {
                    "" if slot >= spec.inputs.len() => Err(LabelsError::Unlabelled { line }),
                    value => number(value).ok_or_else(|| LabelsError::NotANumber {
                        line,
                        value: value.to_owned(),
                    }),
                })
                .collect::<Result<Vec<f32>, _>>()?;
            let target = values.split_off(spec.inputs.len().min(values.len()));
            let mut sample = RawSample::new(values, target);
            if has_source {
                let name = more.next().unwrap_or_default();
                let unknown = || LabelsError::UnknownSource {
                    line,
                    name: name.to_owned(),
                };
                sample.source = Source::from_name(name).ok_or_else(unknown)?;
            }
            if has_origin {
                sample = sample.of(more.next().unwrap_or_default());
            }
            if has_weight {
                let weight = more.next().unwrap_or_default().parse();
                let weight = weight.ok().filter(|weight: &f32| weight.is_finite());
                let weight = weight.filter(|weight| *weight > 0.0);
                sample.weight = weight.ok_or(LabelsError::Weight { line })?;
            }
            if by != Source::Unsaid {
                sample.source = by;
            }
            // Whatever is left has no column.
            sample.target.extend(more.map(|_| f32::NAN));
            if let Err(source) = sample.encode(spec) {
                return Err(LabelsError::Invalid { line, source });
            }
            let known = labels.0.get(&sort_key(&sample.input));
            let known = known.filter(|known| !are_outcomes(known, &sample));
            if known.is_some_and(|known| known[0].target != sample.target) {
                return Err(LabelsError::Contradiction { line });
            }
            labels.observe(sample);
        }
        Ok(labels)
    }
}

/// Columns that a label file only has if there is something to say, in this order.
const MORE: [&str; 3] = ["by", "from", "weight"];

/// What somebody has written into a table.
pub(crate) fn number(cell: &str) -> Option<f32> {
    match cell {
        "true" => Some(1.0),
        "false" => Some(0.0),
        cell => cell.parse().ok(),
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
        let label = |target| RawSample::new([1.0, 0.0], [target]);
        assert_eq!(labels.correct(label(0.0)), Correction::Changed);
        assert_eq!(labels.correct(label(0.0)), Correction::Confirmed);
        assert_eq!(labels.samples().next().unwrap().target, [0.0]);
        assert_eq!(labels.len(), 1);
    }

    #[test]
    fn a_judge_does_not_undo_what_a_person_has_said() {
        let mut labels = labels(&[([1.0, 0.0], 1.0)]);
        let label = |target, source| RawSample::new([1.0, 0.0], [target]).by(source);
        assert!(labels.insert(label(0.0, Source::Person)));
        assert_eq!(
            labels.correct(label(1.0, Source::Judge)),
            Correction::Refused
        );
        assert!(!labels.insert(label(1.0, Source::Metric)));
        assert_eq!(labels.samples().next().unwrap().target, [0.0]);
        assert_eq!(labels.sources(), [(Source::Person, 1)]);
        assert_eq!(
            labels.correct(label(1.0, Source::Person)),
            Correction::Changed
        );
    }

    #[test]
    fn what_was_measured_twice_counts_twice() {
        let outcome = |target| RawSample::new([1.0, 0.0], [target]).by(Source::Metric);
        let mut labels = LabelSet::default();
        for target in [1.0, 0.0, 1.0] {
            assert!(labels.observe(outcome(target)));
        }
        assert_eq!((labels.len(), labels.inputs().count()), (3, 1));
        let mut other_order = LabelSet::default();
        for target in [1.0, 1.0, 0.0] {
            other_order.observe(outcome(target));
        }
        assert_eq!(labels, other_order);

        // Not even where they are from may depend on who came first.
        let from = |origins: [&str; 3]| {
            let mut labels = LabelSet::default();
            for origin in origins {
                let outcome = outcome(1.0);
                labels.observe(match origin {
                    "" => outcome,
                    origin => outcome.of(origin),
                });
            }
            labels
        };
        assert_eq!(from(["b", "", "a"]), from(["", "a", "b"]));
        let all = |origins| from(origins).all_of("c");
        assert_eq!(all(["b", "", "a"]), from(["a", "b", "c"]));

        let csv = labels.to_csv(&SPEC);
        assert_eq!(
            csv,
            "load,idle,=result,by\n1,0,0,metric\n1,0,1,metric\n1,0,1,metric\n"
        );
        assert_eq!(LabelSet::from_csv(&SPEC, &csv).as_ref(), Ok(&labels));
        // Without the column, somebody has to say so.
        let csv = "load,idle,=result\n1,0,1\n1,0,0\n1,0,1\n";
        assert!(LabelSet::from_csv(&SPEC, csv).is_err());
        assert_eq!(
            LabelSet::from_csv_by(&SPEC, csv, Source::Metric).as_ref(),
            Ok(&labels)
        );

        // New measurements of the same input take the place of the old ones, all at once.
        let again = [outcome(0.0), outcome(1.0)];
        assert_eq!(labels.correct_with(&again), Correction::Changed);
        assert_eq!(labels.correct_with(&again), Correction::Confirmed);
        assert_eq!(labels.len(), 2);
        // Whoever knows better decides alone.
        assert!(labels.observe(outcome(1.0).by(Source::Person)));
        assert!(!labels.observe(outcome(0.0)));
        assert_eq!(labels.len(), 1);
    }

    #[test]
    fn sources_and_weights_get_a_column_once_there_are_any() {
        let mut labels = labels(&[([1.0, 0.0], 1.0)]);
        labels.insert(RawSample::new([2.0, 0.0], [0.0]).by(Source::Person));
        let csv = labels.to_csv(&SPEC);
        assert_eq!(csv, "load,idle,=result,by\n1,0,1,\n2,0,0,person\n");
        assert_eq!(LabelSet::from_csv(&SPEC, &csv).as_ref(), Ok(&labels));

        let costly = RawSample::new([3.0, 0.0], [1.0]).by(Source::Metric);
        labels.insert(RawSample {
            weight: 7.5,
            ..costly
        });
        let csv = labels.to_csv(&SPEC);
        assert!(csv.starts_with("load,idle,=result,by,weight\n1,0,1,,1\n"));
        assert!(csv.ends_with("3,0,1,metric,7.5\n"));
        assert_eq!(LabelSet::from_csv(&SPEC, &csv), Ok(labels));
    }

    #[test]
    fn an_origin_has_a_column_of_its_own() {
        let mut labels = labels(&[([1.0, 0.0], 1.0)]);
        labels.insert(RawSample::new([2.0, 0.0], [0.0]).of("mail, the new one\n"));
        assert_eq!(labels.origins(), 1);
        let csv = labels.to_csv(&SPEC);
        assert_eq!(
            csv,
            "load,idle,=result,from\n1,0,1,\n2,0,0,mail  the new one\n"
        );
        assert_eq!(LabelSet::from_csv(&SPEC, &csv).as_ref(), Ok(&labels));
        // Whoever knows it keeps it.
        let all = labels.all_of("notes");
        let origins: Vec<_> = all.samples().map(|one| one.origin.as_deref()).collect();
        assert_eq!(origins, [Some("notes"), Some("mail  the new one")]);

        let mut costly = RawSample::new([3.0, 0.0], [1.0])
            .by(Source::Metric)
            .of("web");
        costly.weight = 2.0;
        let labels = LabelSet::from_iter([costly]);
        let csv = labels.to_csv(&SPEC);
        assert_eq!(
            csv,
            "load,idle,=result,by,from,weight\n3,0,1,metric,web,2\n"
        );
        assert_eq!(LabelSet::from_csv(&SPEC, &csv), Ok(labels));
        assert_eq!(RawSample::new([1.0], [1.0]).of(" ").origin, None);
        for wrong in [
            ",from,by",
            ",weight,from",
            ",from,from",
            ",origin",
            "_other",
            "s,from",
            ",from,",
        ] {
            let csv = format!("load,idle,=result{wrong}\n");
            let refused = LabelSet::from_csv(&SPEC, &csv).unwrap_err();
            assert!(matches!(refused, LabelsError::Header { .. }), "{wrong}");
        }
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
            ("load,idle,=result\n1,0,1,1\n", "line 2: expected 1 output"),
            ("load,idle,=result,by\n1,0,1,me\n", "not by `me`"),
            ("load,idle,=result,weight\n1,0,1,0\n", "a number above 0"),
            (
                "load,idle,=result,by,weight\n1,0,1,judge\n",
                "a number above 0",
            ),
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
