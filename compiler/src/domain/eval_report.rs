/// An eval case the network got wrong, in natural units.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalFailure {
    pub input: Vec<f32>,
    pub expected: Vec<f32>,
    pub actual: Vec<f32>,
}

/// Verdict on one set of weights.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalReport {
    pub cases: usize,
    pub loss: f32,
    pub failures: Vec<EvalFailure>,
}

impl EvalReport {
    pub fn pass_rate(&self) -> f32 {
        if self.cases == 0 {
            return 0.0;
        }
        (self.cases - self.failures.len()) as f32 / self.cases as f32
    }

    pub fn is_perfect(&self) -> bool {
        self.failures.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_rate_counts_failures() {
        let failure = EvalFailure {
            input: vec![],
            expected: vec![],
            actual: vec![],
        };
        let report = EvalReport {
            cases: 4,
            loss: 0.1,
            failures: vec![failure],
        };
        assert_eq!(report.pass_rate(), 0.75);
        assert!(!report.is_perfect());
    }
}
