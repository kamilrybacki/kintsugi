use nemalite::domain::{Feature, FeatureKind, FunctionSpec, RawCase};

/// A labelled example in natural units, as a teacher produces it. Untrusted until encoded.
#[derive(Clone, Debug, PartialEq)]
pub struct RawSample {
    pub input: Vec<f32>,
    pub target: Vec<f32>,
}

/// A validated example in network units, ready for training.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodedSample {
    pub input: Vec<f32>,
    pub target: Vec<f32>,
    /// What is at stake with each output, or nothing if no goal has a say. See [`Stake`].
    pub stakes: Vec<Stake>,
}

/// How much an answer matters, and to which side it should lean if in doubt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stake {
    /// Next to 1 for an ordinary sample.
    pub weight: f32,
    /// Comes on top of the logit that the labels alone would give. Positive if a wrong no is more
    /// expensive than a wrong yes.
    pub lean: f32,
}

/// Why some values do not fit the features of a function.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum SampleError {
    #[error("expected {expected} {side} values, got {actual}")]
    Arity {
        side: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("{side} `{feature}` is not a finite number")]
    NotFinite {
        side: &'static str,
        feature: &'static str,
    },
    #[error("{side} `{feature}` is a flag and must be 0 or 1, got {value}")]
    NotAFlag {
        side: &'static str,
        feature: &'static str,
        value: f32,
    },
}

impl RawSample {
    pub fn new(input: impl Into<Vec<f32>>, target: impl Into<Vec<f32>>) -> Self {
        Self {
            input: input.into(),
            target: target.into(),
        }
    }

    /// Checks the sample against the schema of `spec` and scales it to network units.
    pub fn encode(&self, spec: &FunctionSpec) -> Result<EncodedSample, SampleError> {
        Ok(EncodedSample {
            input: encode_side("input", spec.inputs, &self.input)?,
            target: encode_side("output", spec.outputs, &self.target)?,
            stakes: Vec::new(),
        })
    }
}

impl From<RawCase> for RawSample {
    fn from(case: RawCase) -> Self {
        Self::new(case.input, case.expected)
    }
}

fn encode_side(
    side: &'static str,
    features: &[Feature],
    values: &[f32],
) -> Result<Vec<f32>, SampleError> {
    if features.len() != values.len() {
        return Err(SampleError::Arity {
            side,
            expected: features.len(),
            actual: values.len(),
        });
    }
    features
        .iter()
        .zip(values)
        .map(|(feature, &value)| {
            let feature_name = feature.name;
            if !value.is_finite() {
                Err(SampleError::NotFinite {
                    side,
                    feature: feature_name,
                })
            } else if feature.kind == FeatureKind::Flag && value != 0.0 && value != 1.0 {
                Err(SampleError::NotAFlag {
                    side,
                    feature: feature_name,
                    value,
                })
            } else {
                Ok(feature.normalize(value))
            }
        })
        .collect()
}

/// Feature names, numbered if they are not unique, as with plain arrays.
pub fn feature_names(features: &[Feature]) -> Vec<String> {
    let is_unique = |feature: &Feature| {
        let same = features.iter().filter(|other| other.name == feature.name);
        same.count() == 1
    };
    features
        .iter()
        .enumerate()
        .map(|(index, feature)| {
            if is_unique(feature) {
                feature.name.to_owned()
            } else {
                format!("{}_{}", feature.name, index + 1)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::SAMPLE_SPEC as SPEC;
    use super::*;

    #[test]
    fn encoding_scales_to_network_units() {
        let encoded = RawSample::new([10.0, 1.0], [1.0]).encode(&SPEC).unwrap();
        assert_eq!(encoded.input, [1.0, 1.0]);
        assert_eq!(encoded.target, [1.0]);
    }

    #[test]
    fn encoding_rejects_malformed_teacher_output() {
        let encode = |input: &[f32], target: &[f32]| RawSample::new(input, target).encode(&SPEC);
        assert!(matches!(
            encode(&[1.0], &[1.0]),
            Err(SampleError::Arity { side: "input", .. })
        ));
        assert!(matches!(
            encode(&[1.0, 0.0], &[]),
            Err(SampleError::Arity { side: "output", .. })
        ));
        assert!(matches!(
            encode(&[f32::NAN, 0.0], &[1.0]),
            Err(SampleError::NotFinite {
                feature: "load",
                ..
            })
        ));
        assert!(matches!(
            encode(&[1.0, 0.0], &[0.4]),
            Err(SampleError::NotAFlag {
                feature: "result",
                ..
            })
        ));
    }
}
