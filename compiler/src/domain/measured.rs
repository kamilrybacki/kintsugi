use std::fmt;

use nemalite::domain::RawGoal;
use nemalite::goal::{Aim, Subject};
use nemalite::inference::HEADER_LEN;
use nemalite::{FunctionSpec, WeightArtifact};

use super::RawSample;
use super::certainty::{DEVIATIONS, labels_needed, most_hits, share_at_worst};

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
    /// Whether a limit only has to be kept on these labels.
    on_average: bool,
    /// Whether it depends on labels at all.
    is_luck: bool,
    /// How many labels say as much as these if all of them count the same.
    labels: f64,
    /// Standard deviation of the metric among other labels of the same kind.
    spread: f64,
    /// How much of the limit may be used up.
    allowed: f64,
}

/// Sums over the labels for one term of a metric.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Total {
    pub(crate) amount: f64,
    pub(crate) whole: f64,
    /// Sums of the squares of both, and of their products.
    squares: [f64; 3],
}

impl Total {
    pub(crate) fn add(&mut self, (amount, whole): (f32, f32)) {
        let (amount, whole) = (f64::from(amount), f64::from(whole));
        self.amount += amount;
        self.whole += whole;
        for (sum, square) in
            (self.squares.iter_mut()).zip([amount * amount, whole * whole, amount * whole])
        {
            *sum += square;
        }
    }

    pub(crate) fn ratio(&self) -> f64 {
        self.amount / self.whole
    }

    /// If some labels count more than others, they say less than as many equal ones would. This is how many
    /// equal ones say the same (Kish, 1965).
    fn labels(&self) -> f64 {
        if self.whole == 0.0 {
            return 0.0;
        }
        self.whole * self.whole / self.squares[1]
    }

    /// How much the ratio usually differs from one set of labels to the next.
    fn spread(&self) -> f64 {
        let (ratio, labels) = (self.ratio(), self.labels());
        if labels <= 1.0 {
            return f64::INFINITY;
        }
        let [amounts, wholes, products] = self.squares;
        let sum = amounts - 2.0 * ratio * products + ratio * ratio * wholes;
        (sum.max(0.0) * labels / (labels - 1.0)).sqrt() / self.whole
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
        let spread = (goal.terms.iter().zip(totals)).map(|(term, total)| match term.subject {
            // As if all of them were off in the same direction, which is too careful.
            Subject::Answers(_) => f64::from(term.factor.abs()) * total.spread(),
            Subject::Bytes => 0.0,
        });
        let is_share = goal.is_share();
        let is_counted = is_share && goal.terms[0].weighted_by.is_none();
        Self {
            name: goal.name,
            aim: goal.aim,
            value: value.sum(),
            counts: is_counted.then(|| (totals[0].amount as u64, totals[0].whole as u64)),
            is_share,
            on_average: goal.on_average,
            is_luck: !goal.is_about_size(),
            labels: totals.first().map_or(0.0, Total::labels),
            spread: spread.sum(),
            allowed: 1.0,
        }
    }

    /// Whether the limit is kept, if there is one, and whether that is more than luck.
    pub fn is_met(&self) -> bool {
        self.excess() <= 0.0 && !self.has_too_few_labels()
    }

    /// Whether these labels keep the limit, even if that may be luck.
    pub fn is_met_so_far(&self) -> bool {
        self.clone().on_average().excess() <= 0.0
    }

    /// The same, for whoever only wants to know about these labels.
    pub(crate) fn on_average(self) -> Self {
        Self {
            on_average: true,
            ..self
        }
    }

    /// Whether nothing that a network does with these labels could make anybody sure.
    fn has_too_few_labels(&self) -> bool {
        self.is_promise() && self.bar().is_none()
    }

    /// Whether it's a limit for inputs that nobody has labelled, too.
    fn is_promise(&self) -> bool {
        self.aim_is_limit() && self.is_luck && !self.on_average
    }

    /// What the metric could really be, if it isn't more bad luck than [`SURE`](super::SURE) allows. `None` if
    /// nobody promised anything.
    pub fn at_worst(&self) -> Option<f64> {
        if !self.is_promise() || self.value.is_nan() {
            return None;
        }
        let is_least = matches!(self.aim, Aim::AtLeast(_));
        Some(match (self.is_share, is_least) {
            (true, false) => share_at_worst(self.hits(self.value), self.whole_labels()),
            (true, true) => 1.0 - share_at_worst(self.hits(1.0 - self.value), self.whole_labels()),
            (false, false) => self.value + DEVIATIONS * self.spread,
            (false, true) => self.value - DEVIATIONS * self.spread,
        })
    }

    /// Labels as a whole number, rounded to the careful side.
    fn whole_labels(&self) -> u64 {
        (self.labels + 1e-6) as u64
    }

    fn hits(&self, share: f64) -> u64 {
        (share * self.labels - 1e-6).ceil().max(0.0) as u64
    }

    /// The limit as it was written, not as far as an `f32` can tell.
    fn limit(&self) -> Option<f64> {
        match self.aim {
            Aim::AtMost(limit) | Aim::AtLeast(limit) => limit.to_string().parse().ok(),
            Aim::Minimize | Aim::Maximize => None,
        }
    }

    /// What the metric has to keep to on these labels, so that the limit holds for all others. `None` if there
    /// is no limit, or if there are too few labels for it.
    fn bar(&self) -> Option<f64> {
        let limit = self.limit()?;
        let is_least = matches!(self.aim, Aim::AtLeast(_));
        if !self.is_promise() {
            return Some(limit);
        }
        if self.is_share {
            let share = if is_least { 1.0 - limit } else { limit };
            if share >= 1.0 {
                // No answer can break it.
                return Some(limit);
            }
            let most = most_hits(self.whole_labels(), share)? as f64 / self.labels;
            return Some(if is_least { 1.0 - most } else { most });
        }
        let margin = Some(DEVIATIONS * self.spread).filter(|margin| margin.is_finite())?;
        Some(if is_least {
            limit + margin
        } else {
            limit - margin
        })
    }

    /// How far the metric is beyond what it has to keep to, next to the size of that. Negative on the right
    /// side of it.
    ///
    /// With too few labels it's about the limit as it is, so that a network still learns something useful.
    pub(crate) fn excess(&self) -> f64 {
        let beyond = |value: f64, limit: f64| {
            // One label more or less is the finest that can be told apart.
            let grain = self.counts.map_or(0.0, |(_, whole)| 1.0 / whole as f64);
            let size = limit.abs().max(grain).max(1e-9);
            // The same share can come out differently in the last digit.
            let excess = (value - limit) / size;
            if excess.abs() < 1e-9 { 0.0 } else { excess }
        };
        let Some(limit) = self.bar().or(self.limit()) else {
            return 0.0;
        };
        if self.value.is_nan() {
            return f64::INFINITY;
        }
        match self.aim {
            Aim::AtLeast(_) => beyond(-self.value, -self.tightened(limit)),
            _ => beyond(self.value, self.tightened(limit)),
        }
    }

    /// Asks for more than the goal does: only this share of the limit may be used up.
    pub(crate) fn tighten(&mut self, allowed: f64) {
        self.allowed = allowed;
    }

    fn tightened(&self, limit: f64) -> f64 {
        match self.aim {
            _ if self.allowed == 1.0 => limit,
            Aim::AtMost(_) if limit >= 0.0 => limit * self.allowed,
            // Of a share, what is missing to all of it.
            Aim::AtLeast(_) if self.is_share => 1.0 - (1.0 - limit) * self.allowed,
            Aim::AtLeast(_) if limit >= 0.0 => limit / self.allowed,
            _ => limit,
        }
    }

    /// What is wrong, and what to do if it's only that nobody can be sure.
    pub fn problem(&self) -> String {
        if !self.is_met_so_far() || self.is_met() {
            return self.to_string();
        }
        let share = match self.aim {
            Aim::AtMost(_) => self.limit(),
            _ => self.limit().map(|limit| 1.0 - limit),
        };
        let needed = share.filter(|_| self.is_share).and_then(labels_needed);
        let more = match needed {
            Some(needed) if self.has_too_few_labels() => {
                format!("it takes at least {needed} labels that it looks at to be sure")
            }
            None if self.is_share => "no number of labels is enough to be sure of that".into(),
            _ => "that could be luck, and more labels would tell".into(),
        };
        format!("{self}: {more}. If it's enough to keep it on these labels, write `.on_average()`")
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

/// `few_missed: 0.36% (4 of 1117, at worst 0.82%), at most 1%`
impl fmt::Display for Measured {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: ", self.name)?;
        if self.value.is_nan() {
            return f.write_str("there is no label that it looks at");
        }
        self.write(f, self.value)?;
        let counts = (self.counts).map(|(amount, whole)| format!("{amount} of {whole}"));
        let worst = self.at_worst().map(|worst| Worst(self, worst).to_string());
        let details: Vec<_> = counts.into_iter().chain(worst).collect();
        if !details.is_empty() {
            write!(f, " ({})", details.join(", "))?;
        }
        let Some(limit) = self.limit() else {
            return Ok(());
        };
        let is_least = matches!(self.aim, Aim::AtLeast(_));
        f.write_str(if is_least {
            ", at least "
        } else {
            ", at most "
        })?;
        self.write(f, limit)?;
        if self.on_average && self.is_luck {
            f.write_str(" on average")?;
        }
        Ok(())
    }
}

/// `at worst 2.47%`
struct Worst<'a>(&'a Measured, f64);

impl fmt::Display for Worst<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("at worst ")?;
        self.0.write(f, self.1)
    }
}

#[cfg(test)]
mod tests {
    use nemalite::goal::{Goal, bytes, false_alarms, mean, misses};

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
                misses().at_most(0.05),
                "goal: 1.5% (3 of 200, at worst 3.83%), at most 5%",
                true,
            ),
            (
                misses().at_most(0.02),
                "goal: 1.5% (3 of 200, at worst 3.83%), at most 2%",
                false,
            ),
            (
                misses().at_most(0.015).on_average(),
                "goal: 1.5% (3 of 200), at most 1.5% on average",
                true,
            ),
            (
                misses().at_most(0.01).on_average(),
                "goal: 1.5% (3 of 200), at most 1% on average",
                false,
            ),
            (
                false_alarms().at_least(0.05),
                "goal: 10% (10 of 100, at worst 5.53%), at least 5%",
                true,
            ),
            (
                false_alarms().at_least(0.1),
                "goal: 10% (10 of 100, at worst 5.53%), at least 10%",
                false,
            ),
            (
                false_alarms().at_least(0.1).on_average(),
                "goal: 10% (10 of 100), at least 10% on average",
                true,
            ),
            (false_alarms().minimize(), "goal: 10% (10 of 100)", true),
            (
                misses().weighted_by("load").at_most(0.1),
                "goal: 1.5% (at worst 3.83%), at most 10%",
                true,
            ),
            (
                (misses() * 10.0 + false_alarms()).minimize(),
                "goal: 0.25",
                true,
            ),
            (
                (misses() * 10.0 + false_alarms()).at_most(0.5),
                "goal: 0.25 (at worst 0.4413), at most 0.5",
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

    /// What a limit needs is written as a number of labels in one place and as a share in another. They
    /// have to agree to the last label.
    #[test]
    fn the_worst_case_decides() {
        for hundredths in 1..=20 {
            let limit = hundredths as f32 / 100.0;
            for goal in [misses().at_most(limit), false_alarms().at_least(limit)] {
                let measured = measured(goal);
                let worst = measured.at_worst().unwrap();
                let is_kept = match measured.aim {
                    Aim::AtMost(_) => worst <= f64::from(limit),
                    _ => worst >= f64::from(limit),
                };
                assert_eq!(measured.is_met(), is_kept, "{measured}");
            }
        }
    }

    #[test]
    fn it_says_what_to_do_if_nobody_can_be_sure() {
        for (goal, text) in [
            (misses().at_most(0.004), "0.4%"),
            (misses().at_most(0.02), "could be luck"),
            (misses().at_most(0.0).on_average(), "at most 0% on average"),
            (mean(|_, _, _| 1.0).at_most(1.0), "at worst 1"),
        ] {
            let problem = measured(goal).problem();
            assert!(problem.contains(text), "{problem}");
        }
        let few = misses().when(nemalite::law::at_most("load", 5.0));
        let perfect = |limit: f32| {
            let sample = RawSample::new([5.0, 0.0], [1.0]);
            let goal = few.clone().at_most(limit).named("goal");
            let pairs = std::iter::repeat_n((&sample, &[0.9][..]), 120);
            Measured::of(&goal, &SPEC, 372, pairs)
        };
        assert_eq!(
            perfect(0.01).problem(),
            "goal: 0% (0 of 120, at worst 2.47%), at most 1%: it takes at least 299 labels that it \
             looks at to be sure. If it's enough to keep it on these labels, write `.on_average()`"
        );
        assert!(perfect(0.0).problem().contains("no number of labels"));
        assert!(perfect(0.05).is_met());
        assert!(perfect(0.01).is_met_so_far() && !perfect(0.01).is_met());
        // Too few labels are no reason to learn nonsense.
        assert!(perfect(0.01).excess() < 0.0);
    }

    /// Ten labels that count a hundred times as much as all others are not much more than ten labels.
    #[test]
    fn labels_that_count_more_do_not_make_more_labels() {
        let sample = |load: f32| RawSample::new([load, 0.0], [1.0]);
        let samples: Vec<_> = (0..1000)
            .map(|i| sample(if i < 10 { 10.0 } else { 0.1 }))
            .collect();
        let pairs = || samples.iter().map(|sample| (sample, &[0.9][..]));
        let worst = |goal: Goal<bool>| {
            let measured = Measured::of(&goal.named("goal"), &SPEC, 372, pairs());
            measured.at_worst().unwrap()
        };
        assert!(worst(misses().at_most(0.1)) < 0.004);
        assert!(worst(misses().weighted_by("load").at_most(0.1)) > 0.07);
    }

    /// Three labels that count 1, 2 and 2 say as much as 2.8 equal ones, which isn't a whole number.
    #[test]
    fn a_limit_that_nothing_can_break_is_never_missed() {
        let samples = [1.0, 2.0, 2.0].map(|load| RawSample::new([load, 0.0], [1.0]));
        for (answer, goal) in [
            (0.1, misses().weighted_by("load").at_most(1.0)),
            (0.9, misses().weighted_by("load").at_least(0.0)),
        ] {
            let answer = [answer];
            let pairs = samples.iter().map(|sample| (sample, &answer[..]));
            let measured = Measured::of(&goal.named("goal"), &SPEC, 372, pairs);
            assert!(measured.is_met(), "{measured}");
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
