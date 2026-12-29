use std::collections::HashMap;
use std::fmt;

use nemalite::{FeatureEncode, FunctionSpec, encoding};

use crate::domain::{Dataset, EvalFailure, FeatureRow, InputSampler, RawSample};
use crate::ports::{TeacherError, TeacherProvider};

type Rule = Box<dyn Fn(FeatureRow<'_>) -> Vec<f32> + Send + Sync>;

/// A teacher that answers from hand-written rules instead of a language model.
///
/// Runs offline and is deterministic: the same sequence of calls yields the same samples.
pub struct MockTeacher {
    sampler: InputSampler,
    rules: HashMap<&'static str, Rule>,
}

impl MockTeacher {
    pub fn new(seed: u64) -> Self {
        Self {
            sampler: InputSampler::seeded(seed),
            rules: HashMap::new(),
        }
    }

    /// Teaches the correct answers for the function called `name`.
    #[must_use]
    pub fn with_rule<O: FeatureEncode>(
        mut self,
        name: &'static str,
        rule: impl Fn(FeatureRow<'_>) -> O + Send + Sync + 'static,
    ) -> Self {
        let rule = Box::new(move |row: FeatureRow<'_>| encoding::natural(&rule(row)));
        self.rules.insert(name, rule);
        self
    }

    fn answer(
        &self,
        spec: &FunctionSpec,
        inputs: impl IntoIterator<Item = Vec<f32>>,
    ) -> Result<Dataset, TeacherError> {
        let rule = self
            .rules
            .get(spec.name)
            .ok_or_else(|| TeacherError::new(format!("no rule for `{}`", spec.name)))?;
        let samples = inputs
            .into_iter()
            .map(|input| {
                let target = rule(FeatureRow::new(spec.inputs, &input));
                RawSample::new(input, target)
            })
            .collect();
        Ok(Dataset::new(samples))
    }
}

impl TeacherProvider for MockTeacher {
    async fn synthesize_dataset(
        &self,
        spec: &FunctionSpec,
        count: usize,
    ) -> Result<Dataset, TeacherError> {
        self.answer(spec, self.sampler.random(spec, count))
    }

    async fn refine_on_failures(
        &self,
        spec: &FunctionSpec,
        failures: &[EvalFailure],
        count: usize,
    ) -> Result<Dataset, TeacherError> {
        self.answer(spec, self.sampler.near(spec, failures, count))
    }

    async fn label(
        &self,
        spec: &FunctionSpec,
        inputs: &[Vec<f32>],
    ) -> Result<Dataset, TeacherError> {
        self.answer(spec, inputs.iter().cloned())
    }
}

impl fmt::Debug for MockTeacher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MockTeacher")
            .field("sampler", &self.sampler)
            .field("rules", &self.rules.keys())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::SAMPLE_SPEC;
    use pollster::block_on;

    fn teacher() -> MockTeacher {
        MockTeacher::new(1).with_rule("overloaded", |row| {
            row.number("load") > 5.0 && !row.flag("idle")
        })
    }

    #[test]
    fn labels_follow_the_rule() {
        let inputs = [vec![9.0, 0.0], vec![9.0, 1.0], vec![1.0, 0.0]];
        let dataset = block_on(teacher().label(&SAMPLE_SPEC, &inputs)).unwrap();
        let targets: Vec<_> = dataset.samples.iter().map(|s| s.target[0]).collect();
        assert_eq!(targets, [1.0, 0.0, 0.0]);
    }

    #[test]
    fn synthesis_is_deterministic_valid_and_varied() {
        let spec = SAMPLE_SPEC;
        let (first, second) = (teacher(), teacher());
        let dataset = block_on(first.synthesize_dataset(&spec, 200)).unwrap();
        assert_eq!(
            dataset,
            block_on(second.synthesize_dataset(&spec, 200)).unwrap()
        );
        assert_ne!(
            dataset,
            block_on(first.synthesize_dataset(&spec, 200)).unwrap()
        );
        assert_eq!(dataset.encode(&spec).unwrap().len(), 200);
        let positives = dataset.samples.iter().filter(|s| s.target[0] == 1.0);
        assert!((20..180).contains(&positives.count()));
    }

    #[test]
    fn refinement_stays_close_to_failures_without_leaking_them() {
        let failure = EvalFailure {
            input: vec![5.0, 0.0],
            expected: vec![0.0],
            actual: vec![0.8],
        };
        let dataset = block_on(teacher().refine_on_failures(&SAMPLE_SPEC, &[failure], 50));
        for sample in dataset.unwrap().samples {
            assert!((sample.input[0] - 5.0).abs() <= 0.5);
            assert_ne!(sample.input, [5.0, 0.0]);
        }
    }

    #[test]
    fn functions_without_a_rule_are_an_error() {
        let result = block_on(MockTeacher::new(1).synthesize_dataset(&SAMPLE_SPEC, 1));
        assert!(result.unwrap_err().to_string().contains("overloaded"));
    }
}
