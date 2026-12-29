use std::fmt;

use nemalite::domain::RawGoal;
use nemalite::goal::{Aim, Subject};
use nemalite::inference::HEADER_LEN;
use nemalite::{FunctionSpec, WeightArtifact};

use super::RawSample;

/// What a network has made of a goal.
#[derive(Clone, Debug, PartialEq)]
pub struct Measured {
    /// Name of the function that states the goal.
    pub name: &'static str,
    pub aim: Aim,
    /// The metric, or not a number if no label has anything to do with it.
    pub value: f64,
    /// For a plain share: how many labels it counts, and of how many.
    pub counts: Option<(u64, u64)>,
    is_share: bool,
}

/// Sums over the labels for one term of a metric.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Total {
    pub(crate) amount: f64,
    pub(crate) whole: f64,
}

impl Total {
    pub(crate) fn add(&mut self, (amount, whole): (f32, f32)) {
        self.amount += f64::from(amount);
        self.whole += f64::from(whole);
    }

    pub(crate) fn ratio(&self) -> f64 {
        self.amount / self.whole
    }
}

/// Size of the file with these weights.
pub(crate) fn size_of(weights: &WeightArtifact) -> usize {
    HEADER_LEN + 4 * weights.params.len()
}

impl Measured {
    /// Measures the goal on labels and the answers of a network to them, both in natural units.
    pub fn of<'a>(
        goal: &RawGoal,
        spec: &FunctionSpec,
        bytes: usize,
        answered: impl IntoIterator<Item = (&'a RawSample, &'a [f32])>,
    ) -> Self {
        let mut totals = vec![Total::default(); goal.terms.len()];
        for (sample, answer) in answered {
            for (total, term) in totals.iter_mut().zip(&goal.terms) {
                total.add(term.judge(spec.inputs, &sample.input, &sample.target, answer));
            }
        }
        Self::from_totals(goal, bytes, &totals)
    }

    pub(crate) fn from_totals(goal: &RawGoal, bytes: usize, totals: &[Total]) -> Self {
        let value = goal.terms.iter().zip(totals).map(|(term, total)| {
            let value = match term.subject {
                Subject::Answers(_) => total.ratio(),
                Subject::Bytes => bytes as f64,
            };
            f64::from(term.factor) * value
        });
        let is_share = goal.is_share();
        let is_counted = is_share && goal.terms[0].weighted_by.is_none();
        Self {
            name: goal.name,
            aim: goal.aim,
            value: value.sum(),
            counts: is_counted.then(|| (totals[0].amount as u64, totals[0].whole as u64)),
            is_share,
        }
    }

    /// Whether the limit is kept, if there is one.
    pub fn is_met(&self) -> bool {
        self.excess() <= 0.0
    }

    /// How far the metric is beyond its limit, next to the size of the limit. Negative on the right
    /// side of it.
    pub(crate) fn excess(&self) -> f64 {
        let beyond = |value: f64, limit: f64| {
            // One label more or less is the finest that can be told apart.
            let grain = self.counts.map_or(0.0, |(_, whole)| 1.0 / whole as f64);
            (value - limit) / limit.abs().max(grain).max(1e-9)
        };
        // As far as the limit was written, not as far as an `f32` can tell.
        let limit = |limit: f32| limit.to_string().parse().expect("it was a number");
        match self.aim {
            _ if self.value.is_nan() && self.aim_is_limit() => f64::INFINITY,
            Aim::AtMost(most) => beyond(self.value, limit(most)),
            Aim::AtLeast(least) => beyond(-self.value, -limit(least)),
            Aim::Minimize | Aim::Maximize => 0.0,
        }
    }

    /// Asks for more than the goal does: only this share of the limit may be used up.
    pub(crate) fn tighten(&mut self, allowed: f64) {
        if allowed == 1.0 {
            return;
        }
        let allowed = allowed as f32;
        self.aim = match self.aim {
            Aim::AtMost(limit) if limit >= 0.0 => Aim::AtMost(limit * allowed),
            // Of a share, what is missing to all of it.
            Aim::AtLeast(limit) if self.is_share => Aim::AtLeast(1.0 - (1.0 - limit) * allowed),
            Aim::AtLeast(limit) if limit >= 0.0 => Aim::AtLeast(limit / allowed),
            other => other,
        };
    }

    fn aim_is_limit(&self) -> bool {
        matches!(self.aim, Aim::AtMost(_) | Aim::AtLeast(_))
    }

    fn write(&self, f: &mut fmt::Formatter<'_>, value: f64) -> fmt::Result {
        if self.is_share {
            let digits = usize::from(value * 100.0 % 1.0 != 0.0) * 2;
            let percent = format!("{:.digits$}", value * 100.0);
            let tidy = if percent.contains('.') {
                percent.trim_end_matches('0').trim_end_matches('.')
            } else {
                &percent
            };
            write!(f, "{tidy}%")
        } else {
            let tidy: f64 = format!("{value:.3e}").parse().unwrap_or(value);
            write!(f, "{tidy}")
        }
    }
}

/// `few_missed: 0.83% (1 of 120), at most 1%`
impl fmt::Display for Measured {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: ", self.name)?;
        if self.value.is_nan() {
            return f.write_str("there is no label that it looks at");
        }
        self.write(f, self.value)?;
        if let Some((amount, whole)) = self.counts {
            write!(f, " ({amount} of {whole})")?;
        }
        match self.aim {
            Aim::AtMost(limit) => f.write_str(", at most ").and_then(|()| {
                let limit = limit.to_string().parse().map_err(|_| fmt::Error)?;
                self.write(f, limit)
            }),
            Aim::AtLeast(limit) => f.write_str(", at least ").and_then(|()| {
                let limit = limit.to_string().parse().map_err(|_| fmt::Error)?;
                self.write(f, limit)
            }),
            Aim::Minimize | Aim::Maximize => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use nemalite::goal::{Goal, bytes, false_alarms, misses};

    use super::super::SAMPLE_SPEC as SPEC;
    use super::*;

    /// 200 machines that need help and 100 that don't. The network overlooks three and is wrong
    /// about ten.
    fn measured(goal: Goal<bool>) -> Measured {
        let answers = (0..300).map(|i| {
            let right = i < 200;
            let answer = if right { i >= 3 } else { i < 210 };
            let sample = RawSample::new([5.0, 0.0], [f32::from(right)]);
            (sample, [if answer { 0.9 } else { 0.1 }])
        });
        let answers: Vec<_> = answers.collect();
        let pairs = answers.iter().map(|(sample, answer)| (sample, &answer[..]));
        Measured::of(&goal.named("goal"), &SPEC, 372, pairs)
    }

    #[test]
    fn results_are_readable() {
        for (goal, text, is_met) in [
            (
                misses().at_most(0.02),
                "goal: 1.5% (3 of 200), at most 2%",
                true,
            ),
            (
                misses().at_most(0.015),
                "goal: 1.5% (3 of 200), at most 1.5%",
                true,
            ),
            (
                misses().at_most(0.01),
                "goal: 1.5% (3 of 200), at most 1%",
                false,
            ),
            (
                false_alarms().at_least(0.1),
                "goal: 10% (10 of 100), at least 10%",
                true,
            ),
            (
                false_alarms().at_least(0.2),
                "goal: 10% (10 of 100), at least 20%",
                false,
            ),
            (false_alarms().minimize(), "goal: 10% (10 of 100)", true),
            (
                misses().weighted_by("load").at_most(0.1),
                "goal: 1.5%, at most 10%",
                true,
            ),
            (
                (misses() * 10.0 + false_alarms()).minimize(),
                "goal: 0.25",
                true,
            ),
            (bytes().at_most(400.0), "goal: 372, at most 400", true),
        ] {
            let measured = measured(goal);
            assert_eq!(
                (measured.to_string().as_str(), measured.is_met()),
                (text, is_met)
            );
        }
    }

    #[test]
    fn without_a_label_to_look_at_a_limit_is_missed() {
        let nobody = misses().when(nemalite::law::at_least("load", 9.0));
        let measured = measured(nobody.at_most(0.5));
        assert!(!measured.is_met());
        assert!(measured.to_string().contains("no label"));
    }
}
