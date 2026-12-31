use std::sync::Arc;

use nemalite::domain::{Feature, FeatureKind, FunctionSpec, RawCase, SpecHash};

/// A labelled example in natural units, as a teacher produces it. Untrusted until encoded.
#[derive(Clone, Debug, PartialEq)]
pub struct RawSample {
    pub input: Vec<f32>,
    pub target: Vec<f32>,
    /// Who says so.
    pub source: Source,
    /// Where it's from, if anybody has said: a customer, a server, a machine. Labels of the same origin
    /// resemble each other, so nobody is graded on an origin that they have learned from.
    pub origin: Option<Arc<str>>,
    /// How much it matters, 1 unless a metric says otherwise: then it's the difference between what
    /// the wrong and the right answer would have cost.
    pub weight: f32,
}

/// Where a label comes from. The later ones are trusted more: they win if two sources disagree about
/// the same input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Source {
    /// Nobody has said. That's what labels of a teacher have, and of any list without a column for it.
    #[default]
    Unsaid,
    /// A language model that has looked at a real decision.
    Judge,
    /// A measured outcome.
    Metric,
    /// The program was told what would have been right.
    Feedback,
    /// Somebody has looked at it.
    Person,
}

impl Source {
    pub const ALL: [Self; 5] = [
        Self::Unsaid,
        Self::Judge,
        Self::Metric,
        Self::Feedback,
        Self::Person,
    ];

    /// How label files call it.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Unsaid => "",
            Self::Judge => "judge",
            Self::Metric => "metric",
            Self::Feedback => "feedback",
            Self::Person => "person",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|source| source.name() == name)
    }

    /// Whether it knows how things really are, rather than what a description says about them.
    pub fn is_fact(self) -> bool {
        self >= Self::Metric
    }
}

/// A validated example in network units, ready for training.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodedSample {
    pub input: Vec<f32>,
    pub target: Vec<f32>,
    /// What is at stake with each output, or nothing if no goal has a say. See [`Stake`].
    pub stakes: Vec<Stake>,
    /// A number that all labels of the same origin have, or 0 if nobody has said where it's from.
    pub origin: u64,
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
            source: Source::Unsaid,
            origin: None,
            weight: 1.0,
        }
    }

    /// The same label, said by somebody else.
    #[must_use]
    pub fn by(mut self, source: Source) -> Self {
        self.source = source;
        self
    }

    /// The same label, from this customer, server or machine. Label files split their columns at commas, so
    /// a name doesn't keep any.
    #[must_use]
    pub fn of(mut self, origin: &str) -> Self {
        let name = origin.replace([',', '\n', '\r'], " ");
        self.origin = Some(name.trim())
            .filter(|name| !name.is_empty())
            .map(Arc::from);
        self
    }

    /// See [`EncodedSample::origin`].
    pub(crate) fn origin_id(&self) -> u64 {
        let id = |name: &Arc<str>| SpecHash::of(&[name]).as_raw().max(1);
        self.origin.as_ref().map_or(0, id)
    }

    /// Checks the sample against the schema of `spec` and scales it to network units.
    pub fn encode(&self, spec: &FunctionSpec) -> Result<EncodedSample, SampleError> {
        Ok(EncodedSample {
            input: encode_side("input", spec.inputs, &self.input)?,
            target: encode_side("output", spec.outputs, &self.target)?,
            stakes: Vec::new(),
            origin: self.origin_id(),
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
