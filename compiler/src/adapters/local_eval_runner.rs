use nemalite::domain::{Asked, Feature, FeatureKind};
use nemalite::macro_support::likeliest;
use nemalite::{FunctionSpec, WeightArtifact};

use crate::domain::{EvalFailure, EvalReport, EvalSuite, loss};
use crate::ports::EvalRunner;

/// Evaluates in-process with the runtime's own forward pass.
#[derive(Clone, Copy, Debug)]
pub struct LocalEvalRunner {
    /// Largest deviation, in network units, at which a numeric output still counts as correct.
    pub tolerance: f32,
}

impl Default for LocalEvalRunner {
    fn default() -> Self {
        Self { tolerance: 0.05 }
    }
}

impl EvalRunner for LocalEvalRunner {
    fn evaluate(
        &self,
        spec: &FunctionSpec,
        weights: &WeightArtifact,
        suite: &EvalSuite,
    ) -> EvalReport {
        let network = weights.network();
        let mut hidden = vec![0.0; weights.shape.hidden];
        let mut output = vec![0.0; weights.shape.outputs];
        let mut total_loss = 0.0;
        let mut failures = Vec::new();

        for (raw, encoded) in suite.cases() {
            network.logits(&encoded.input, &mut hidden, &mut output);
            total_loss += loss(weights.activation, &output, &encoded.target);

            network.forward(&encoded.input, &mut hidden, &mut output);
            let is_right =
                |(feature, (&actual, &expected)): (&Feature, (&f32, &f32))| match feature.kind {
                    FeatureKind::Flag => (actual > 0.5) == (expected > 0.5),
                    FeatureKind::Range { .. } | FeatureKind::Real => {
                        (actual - expected).abs() <= self.tolerance
                    }
                };
            let correct = match spec.asked {
                // The function takes the likeliest one, however unlikely that is.
                Asked::Largest => encoded.target[likeliest(&output)] > 0.5,
                Asked::Values | Asked::YesOrNo => {
                    let pairs = output.iter().zip(&encoded.target);
                    spec.outputs.iter().zip(pairs).all(is_right)
                }
            };
            if !correct {
                failures.push(EvalFailure {
                    input: raw.input.clone(),
                    expected: raw.target.clone(),
                    actual: spec
                        .outputs
                        .iter()
                        .zip(&output)
                        .map(|(feature, &value)| feature.denormalize(value))
                        .collect(),
                });
            }
        }

        EvalReport {
            cases: suite.cases().len(),
            loss: total_loss / suite.cases().len() as f32,
            failures,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nemalite::domain::{Activation, Hidden, RawCase, SpecHash};

    const INPUTS: &[Feature] = &[Feature::real("value")];
    const NUMBER: &[Feature] = &[Feature::real("result")];
    const FLAG: &[Feature] = &[Feature::flag("result")];

    /// `result = relu(value)` with weights written by hand.
    fn fixture(
        activation: Activation,
        outputs: &'static [Feature],
    ) -> (FunctionSpec, WeightArtifact) {
        let spec = FunctionSpec {
            hash: SpecHash::from_raw(1),
            name: "relu",
            module: "tests",
            behavior: "",
            inputs: INPUTS,
            outputs,
            activation,
            asked: Asked::Values,
            hidden: Hidden::Neurons(1),
            sealed: false,
            crate_root: "",
        };
        let mut weights = WeightArtifact::zeroed(&spec);
        weights.params = vec![1.0, 0.0, 1.0, 0.0];
        (spec, weights)
    }

    fn case(input: f32, expected: f32) -> RawCase {
        RawCase {
            input: vec![input],
            expected: vec![expected],
        }
    }

    #[test]
    fn numbers_pass_within_tolerance() {
        let (spec, weights) = fixture(Activation::Identity, NUMBER);
        let suite = EvalSuite::new(&spec, [case(0.5, 0.54), case(-1.0, 0.0), case(1.0, 2.0)]);
        let report = LocalEvalRunner::default().evaluate(&spec, &weights, &suite.unwrap());

        assert_eq!(report.cases, 3);
        assert_eq!(
            report.failures,
            [EvalFailure {
                input: vec![1.0],
                expected: vec![2.0],
                actual: vec![1.0],
            }]
        );
        assert!((report.loss - (0.04f32 * 0.04 + 1.0) / 3.0).abs() < 1e-6);
    }

    #[test]
    fn of_several_options_the_likeliest_is_the_answer() {
        const OPTIONS: &[Feature] = &[
            Feature::flag("retry"),
            Feature::flag("wait"),
            Feature::flag("give_up"),
        ];
        let (spec, _) = fixture(Activation::Sigmoid, OPTIONS);
        let mut weights = WeightArtifact::zeroed(&spec);
        // None of them is likelier than not, whatever comes in.
        let biases = weights.params.len() - 3;
        weights.params[biases..].copy_from_slice(&[-0.4, -0.9, -1.4]);
        let case = |answer: usize| RawCase {
            input: vec![1.0],
            expected: (0..3).map(|i| f32::from(u8::from(i == answer))).collect(),
        };
        let passes = |asked: Asked, answer: usize| {
            let spec = FunctionSpec { asked, ..spec };
            let suite = EvalSuite::new(&spec, [case(answer)]).unwrap();
            let report = LocalEvalRunner::default().evaluate(&spec, &weights, &suite);
            report.is_perfect()
        };
        assert_eq!(
            [0, 1, 2].map(|one| passes(Asked::Largest, one)),
            [true, false, false]
        );
        // A function that looks at each of them on its own answers no three times.
        assert_eq!([0, 1, 2].map(|one| passes(Asked::YesOrNo, one)), [false; 3]);
    }

    #[test]
    fn flags_pass_on_the_right_side_of_one_half() {
        let (spec, weights) = fixture(Activation::Sigmoid, FLAG);
        let suite = EvalSuite::new(&spec, [case(3.0, 1.0), case(-3.0, 0.0), case(3.0, 0.0)]);
        let report = LocalEvalRunner::default().evaluate(&spec, &weights, &suite.unwrap());
        assert_eq!(report.failures.len(), 1);
        assert!(report.failures[0].actual[0] > 0.9);
    }
}
