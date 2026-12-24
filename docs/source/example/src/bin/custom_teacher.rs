// docs:custom_teacher
use compiler::domain::{
    Dataset, EvalFailure, FeatureRow, InputSampler, RawSample,
};
use compiler::ports::{TeacherError, TeacherProvider};
use kintsugi::FunctionSpec;

/// Learns from a rule engine that is correct but too slow for the hot path.
struct LegacyRules {
    sampler: InputSampler,
}

impl LegacyRules {
    fn answer(&self, spec: &FunctionSpec, inputs: Vec<Vec<f32>>) -> Dataset {
        let label = |input: Vec<f32>| {
            let row = FeatureRow::new(spec.inputs, &input);
            let urgent = legacy_is_urgent(
                row.number("error_rate"),
                row.flag("is_billing"),
            );
            RawSample::new(input, [f32::from(urgent)])
        };
        Dataset::new(inputs.into_iter().map(label).collect())
    }
}

impl TeacherProvider for LegacyRules {
    async fn synthesize_dataset(
        &self,
        spec: &FunctionSpec,
        count: usize,
    ) -> Result<Dataset, TeacherError> {
        Ok(self.answer(spec, self.sampler.random(spec, count)))
    }

    async fn refine_on_failures(
        &self,
        spec: &FunctionSpec,
        failures: &[EvalFailure],
        count: usize,
    ) -> Result<Dataset, TeacherError> {
        Ok(self.answer(spec, self.sampler.near(spec, failures, count)))
    }

    async fn label(
        &self,
        spec: &FunctionSpec,
        inputs: &[Vec<f32>],
    ) -> Result<Dataset, TeacherError> {
        Ok(self.answer(spec, inputs.to_vec()))
    }
}
// docs:end
fn legacy_is_urgent(error_rate: f32, is_billing: bool) -> bool {
    error_rate > 40.0 && !is_billing
}
fn main() {
    compiler::install(LegacyRules {
        sampler: InputSampler::seeded(1),
    })
    .unwrap();
    let t = triage::outages()[1].input;
    let f = triage::is_urgent::unfreeze();
    while f.stats().is_none_or(|s| s.samples < 50) {
        f.call(t);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    println!(
        "custom teacher: {:?} errors {:?}",
        f.stats().unwrap(),
        f.last_error()
    );
}
