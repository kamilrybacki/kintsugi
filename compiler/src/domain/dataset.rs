use kintsugi::domain::{FunctionSpec, RawCase};

use super::{EncodedSample, RawSample, SampleError};

/// Labelled examples to train on.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Dataset {
    pub samples: Vec<RawSample>,
}

impl Dataset {
    pub fn new(samples: Vec<RawSample>) -> Self {
        Self { samples }
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn extend(&mut self, other: Dataset) {
        self.samples.extend(other.samples);
    }

    /// Validates and scales every sample; one malformed sample rejects the whole set.
    pub fn encode(&self, spec: &FunctionSpec) -> Result<Vec<EncodedSample>, SampleError> {
        self.samples
            .iter()
            .map(|sample| sample.encode(spec))
            .collect()
    }
}

/// What is wrong with the eval cases.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum EvalSuiteError {
    #[error("the eval suite has no cases")]
    Empty,
    #[error("eval case #{index}: {source}")]
    InvalidCase { index: usize, source: SampleError },
}

/// The held-out cases a network is judged by. Never part of a [`Dataset`].
#[derive(Clone, Debug, PartialEq)]
pub struct EvalSuite {
    cases: Vec<(RawSample, EncodedSample)>,
}

impl EvalSuite {
    pub fn new(
        spec: &FunctionSpec,
        cases: impl IntoIterator<Item = RawCase>,
    ) -> Result<Self, EvalSuiteError> {
        let cases = cases
            .into_iter()
            .enumerate()
            .map(|(index, case)| {
                let raw = RawSample::from(case);
                match raw.encode(spec) {
                    Ok(encoded) => Ok((raw, encoded)),
                    Err(source) => Err(EvalSuiteError::InvalidCase { index, source }),
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        if cases.is_empty() {
            return Err(EvalSuiteError::Empty);
        }
        Ok(Self { cases })
    }

    /// Every case in natural units and in network units. Never empty.
    pub fn cases(&self) -> &[(RawSample, EncodedSample)] {
        &self.cases
    }
}

#[cfg(test)]
mod tests {
    use super::super::SAMPLE_SPEC as SPEC;
    use super::*;

    #[test]
    fn an_empty_suite_is_rejected() {
        assert_eq!(EvalSuite::new(&SPEC, []), Err(EvalSuiteError::Empty));
    }

    #[test]
    fn a_broken_case_is_reported_with_its_position() {
        let case = |load| RawCase {
            input: vec![load, 0.0],
            expected: vec![0.0],
        };
        let error = EvalSuite::new(&SPEC, [case(1.0), case(f32::INFINITY)]).unwrap_err();
        assert!(matches!(
            error,
            EvalSuiteError::InvalidCase { index: 1, .. }
        ));
    }
}
