use std::fmt;
use std::time::Duration;

/// The bar a network has to clear before its weights may be frozen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Acceptance {
    /// Smallest acceptable share of passing eval cases, in `0.0..=1.0`.
    pub min_pass_rate: f32,
    /// Exclusive upper bound for a single forward pass. `None` means "not checked".
    pub max_latency: Option<Duration>,
}

impl Acceptance {
    pub const fn new(min_pass_rate: f32, max_latency: Option<Duration>) -> Self {
        Self {
            min_pass_rate,
            max_latency,
        }
    }

    pub fn is_met_by(&self, pass_rate: f32, latency: Duration) -> bool {
        pass_rate >= self.min_pass_rate && self.max_latency.is_none_or(|max| latency < max)
    }
}

impl fmt::Display for Acceptance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pass rate >= {}", self.min_pass_rate)?;
        if let Some(max) = self.max_latency {
            write!(f, ", latency < {max:?}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_both_criteria() {
        let acceptance = Acceptance::new(0.98, Some(Duration::from_micros(100)));
        assert!(acceptance.is_met_by(0.98, Duration::from_micros(99)));
        assert!(!acceptance.is_met_by(0.97, Duration::from_micros(1)));
        assert!(!acceptance.is_met_by(1.0, Duration::from_micros(100)));
        assert!(!acceptance.is_met_by(f32::NAN, Duration::ZERO));
        assert_eq!(acceptance.to_string(), "pass rate >= 0.98, latency < 100µs");
    }

    #[test]
    fn latency_is_optional() {
        assert!(Acceptance::new(0.5, None).is_met_by(0.5, Duration::from_secs(1)));
    }
}
