use std::hint::black_box;
use std::time::{Duration, Instant};

use kintsugi::domain::FeatureKind;
use kintsugi::{FunctionSpec, WeightArtifact};

use crate::domain::{EvalFailure, EvalReport, EvalSuite, loss};
use crate::ports::EvalRunner;

/// Evaluates in-process with the runtime's own forward pass.
#[derive(Clone, Copy, Debug)]
pub struct LocalEvalRunner {
    /// Largest deviation, in network units, at which a numeric output still counts as correct.
    pub tolerance: f32,
    /// Forward passes to time; the median is reported.
    pub latency_probes: usize,
}

impl Default for LocalEvalRunner {
    fn default() -> Self {
        Self {
            tolerance: 0.05,
            latency_probes: 33,
        }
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
            let correct = spec
                .outputs
                .iter()
                .zip(output.iter().zip(&encoded.target))
                .all(|(feature, (&actual, &expected))| match feature.kind {
                    FeatureKind::Flag => (actual > 0.5) == (expected > 0.5),
                    FeatureKind::Range { .. } | FeatureKind::Real => {
                        (actual - expected).abs() <= self.tolerance
                    }
                });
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
            latency: self.median_latency(weights, &suite.cases()[0].1.input),
            failures,
        }
    }
}

impl LocalEvalRunner {
    fn median_latency(&self, weights: &WeightArtifact, input: &[f32]) -> Duration {
        let network = weights.network();
        let mut hidden = vec![0.0; weights.shape.hidden];
        let mut output = vec![0.0; weights.shape.outputs];
        let mut probes: Vec<_> = (0..self.latency_probes.max(1))
            .map(|_| {
                let start = Instant::now();
                network.forward(black_box(input), &mut hidden, &mut output);
                black_box(&output);
                start.elapsed()
            })
            .collect();
        probes.sort_unstable();
        probes[probes.len() / 2]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kintsugi::domain::{Acceptance, Activation, Feature, RawCase, SpecHash};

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
            acceptance: Acceptance::new(1.0, None),
            inputs: INPUTS,
            outputs,
            activation,
            hidden: 1,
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
        assert!((report.loss - (0.04f32.powi(2) + 1.0) / 3.0).abs() < 1e-6);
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
