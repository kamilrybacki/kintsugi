//! Goals: what a network should be good at, measured on labels that it hasn't seen.
//!
//! They are listed in `goals = [..]`. Each one says how to measure something and what should become
//! of it:
//!
//! ```
//! use nemalite::domain::FeatureRow;
//! use nemalite::goal::{Goal, false_alarms, mean, misses};
//!
//! /// Of the people hit by an outage, at most one in a hundred is overlooked.
//! fn few_overlooked() -> Goal<bool> {
//!     misses().weighted_by("affected_users").at_most(0.01)
//! }
//!
//! /// Apart from that, as little trouble as possible.
//! fn little_trouble() -> Goal<bool> {
//!     (false_alarms() * 2.0 + mean(minutes_lost)).minimize()
//! }
//!
//! fn minutes_lost(ticket: FeatureRow<'_>, urgent: bool, answer: bool) -> f32 {
//!     match (urgent, answer) {
//!         (false, true) if ticket.flag("at_night") => 30.0,
//!         (false, true) => 5.0,
//!         _ => 0.0,
//!     }
//! }
//! ```
//!
//! All limits have to be met, or nothing is frozen. Within them, everything that is minimized gets as
//! small as it can. A law is stricter than a goal: it holds for every input, not for most labels.
//!
//! A limit is about all inputs and not only about those with a label. So it has to be kept with something
//! to spare, as much as it takes to be 95% sure. The fewer labels, the more that is. With
//! [`on_average`](Goal::on_average) it's enough if the labels keep it.

use std::fmt;
use std::marker::PhantomData;
use std::ops::{Add, Mul};
use std::sync::Arc;

use super::{Condition, Feature, FeatureRow};
use crate::encoding::{FeatureDecode, natural};

/// Input, right answer and given answer to an amount and what it is a part of. A metric is the sum
/// of the one divided by the sum of the other.
type Judge = dyn Fn(FeatureRow<'_>, &[f32], &[f32]) -> (f32, f32) + Send + Sync;

/// Something that can be measured about a function with this output.
#[derive(Clone)]
#[must_use = "a metric does nothing until it becomes a goal"]
pub struct Metric<O> {
    terms: Vec<Term>,
    output: PhantomData<fn(O)>,
}

/// One part of a [`Metric`], with its output type erased.
#[derive(Clone)]
pub struct Term {
    /// How much it counts next to the others.
    pub factor: f32,
    /// What it looks at.
    pub subject: Subject,
    /// An input that says how much each label counts.
    pub weighted_by: Option<&'static str>,
    /// What an input has to meet to be looked at.
    pub conditions: Vec<Condition>,
    /// Whether it is a share between 0 and 1.
    pub is_share: bool,
}

/// What a [`Term`] is about.
#[derive(Clone)]
pub enum Subject {
    /// Every single answer.
    Answers(Arc<Judge>),
    /// The size of the weights in bytes, which doesn't depend on any answer.
    Bytes,
}

/// What should become of a metric.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Aim {
    /// It may not be more than this.
    AtMost(f32),
    /// It may not be less than this.
    AtLeast(f32),
    /// The less the better.
    Minimize,
    /// The more the better.
    Maximize,
}

/// A metric and what should become of it, as listed in `goals = [..]`.
#[derive(Clone)]
pub struct Goal<O> {
    metric: Metric<O>,
    aim: Aim,
    on_average: bool,
}

/// The function that states a goal.
pub type GoalFn<O> = fn() -> Goal<O>;

/// A [`Goal`] with its output type erased and the name of the function that states it.
#[derive(Clone)]
pub struct RawGoal {
    /// Name of the function in `goals = [..]`.
    pub name: &'static str,
    /// The metric is the sum of these.
    pub terms: Vec<Term>,
    /// What should become of it.
    pub aim: Aim,
    /// Whether it's enough if the labels keep a limit, see [`Goal::on_average`].
    pub on_average: bool,
}

/// The share of answers for which `counts` says yes. It gets the input, the right answer and the
/// given one. See also [`among`](Metric::among).
pub fn share<O: FeatureDecode + 'static>(
    counts: impl Fn(FeatureRow<'_>, O, O) -> bool + Send + Sync + 'static,
) -> Metric<O> {
    let mut metric = mean(move |row, right, answer| f32::from(counts(row, right, answer)));
    metric.terms[0].is_share = true;
    metric
}

/// The mean of what `value` says about each answer. It gets the input, the right answer and the
/// given one.
pub fn mean<O: FeatureDecode + 'static>(
    value: impl Fn(FeatureRow<'_>, O, O) -> f32 + Send + Sync + 'static,
) -> Metric<O> {
    let judge = move |row: FeatureRow<'_>, right: &[f32], answer: &[f32]| {
        (value(row, O::read(right), O::read(answer)), 1.0)
    };
    Metric::of(Subject::Answers(Arc::new(judge)))
}

/// The share of wrong answers.
pub fn mistakes<O: FeatureDecode + 'static>() -> Metric<O> {
    share(|_, right: O, answer: O| natural(&right) != natural(&answer))
}

/// Of the inputs that deserve a yes, the share that gets a no.
pub fn misses() -> Metric<bool> {
    share(|_, _, answer: bool| !answer).among(|_, right, _| right)
}

/// Of the inputs that deserve a no, the share that gets a yes.
pub fn false_alarms() -> Metric<bool> {
    share(|_, _, answer: bool| answer).among(|_, right, _| !right)
}

/// How far a number is off, on average.
pub fn error() -> Metric<f32> {
    mean(|_, right: f32, answer: f32| (right - answer).abs())
}

/// The size of the weight file in bytes. Only of use for networks with `hidden = auto`.
pub fn bytes<O>() -> Metric<O> {
    Metric::of(Subject::Bytes)
}

impl<O> Metric<O> {
    fn of(subject: Subject) -> Self {
        let term = Term {
            factor: 1.0,
            subject,
            weighted_by: None,
            conditions: Vec::new(),
            is_share: false,
        };
        Self {
            terms: vec![term],
            output: PhantomData,
        }
    }

    /// Lets every label count as much as this input says, for example a number of people.
    pub fn weighted_by(mut self, feature: &'static str) -> Self {
        for term in &mut self.terms {
            term.weighted_by = Some(feature);
        }
        self
    }

    /// Only looks at inputs that meet the condition, as in a [law](super::law).
    pub fn when(mut self, condition: Condition) -> Self {
        for term in &mut self.terms {
            term.conditions.push(condition);
        }
        self
    }

    /// The metric may not be more than this, and that has to be 95% sure, see [`Goal::on_average`].
    pub fn at_most(self, limit: f32) -> Goal<O> {
        self.aiming(Aim::AtMost(limit))
    }

    /// The metric may not be less than this, and that has to be 95% sure, see [`Goal::on_average`].
    pub fn at_least(self, limit: f32) -> Goal<O> {
        self.aiming(Aim::AtLeast(limit))
    }

    /// The less the better, as long as all limits are met.
    pub fn minimize(self) -> Goal<O> {
        self.aiming(Aim::Minimize)
    }

    /// The more the better, as long as all limits are met.
    pub fn maximize(self) -> Goal<O> {
        self.aiming(Aim::Maximize)
    }

    fn aiming(self, aim: Aim) -> Goal<O> {
        Goal {
            metric: self,
            aim,
            on_average: false,
        }
    }
}

impl<O: FeatureDecode + 'static> Metric<O> {
    /// Only looks at answers for which `belongs` says yes: `share(wrong).among(alarms)` is the share
    /// of alarms that are wrong. It gets the input, the right answer and the given one.
    pub fn among(
        mut self,
        belongs: impl Fn(FeatureRow<'_>, O, O) -> bool + Send + Sync + 'static,
    ) -> Self {
        let belongs = Arc::new(belongs);
        for term in &mut self.terms {
            let Subject::Answers(judge) = &term.subject else {
                continue;
            };
            let (judge, belongs) = (Arc::clone(judge), Arc::clone(&belongs));
            term.subject = Subject::Answers(Arc::new(move |row, right, answer| {
                if belongs(row, O::read(right), O::read(answer)) {
                    judge(row, right, answer)
                } else {
                    (0.0, 0.0)
                }
            }));
        }
        self
    }
}

impl<O> Add for Metric<O> {
    type Output = Self;

    fn add(mut self, other: Self) -> Self {
        self.terms.extend(other.terms);
        self
    }
}

impl<O> Mul<f32> for Metric<O> {
    type Output = Self;

    fn mul(mut self, factor: f32) -> Self {
        for term in &mut self.terms {
            term.factor *= factor;
        }
        self
    }
}

impl<O> Goal<O> {
    /// Takes a limit less seriously: it is enough if the labels keep it. Then about half of all networks
    /// break it a little on inputs that they haven't seen, but it costs less and takes fewer labels.
    pub fn on_average(self) -> Self {
        Self {
            on_average: true,
            ..self
        }
    }

    /// The same goal without its type.
    pub fn named(self, name: &'static str) -> RawGoal {
        RawGoal {
            name,
            terms: self.metric.terms,
            aim: self.aim,
            on_average: self.on_average,
        }
    }
}

impl Term {
    /// The amount that one answer adds to this term, and what that is a part of. Both are zero if the
    /// term doesn't look at the input.
    ///
    /// All values are in natural units, and probabilities stand for flags.
    pub fn judge(
        &self,
        inputs: &[Feature],
        input: &[f32],
        right: &[f32],
        answer: &[f32],
    ) -> (f32, f32) {
        let row = FeatureRow::new(inputs, input);
        let Subject::Answers(judge) = &self.subject else {
            return (0.0, 0.0);
        };
        if !self.conditions.iter().all(|condition| row.meets(condition)) {
            return (0.0, 0.0);
        }
        let weight = self.weighted_by.map_or(1.0, |name| row.number(name));
        let (amount, whole) = judge(row, right, answer);
        (weight * amount, weight * whole)
    }
}

impl RawGoal {
    /// Whether it can be missed. The others only ask for the best that is possible.
    pub fn is_limit(&self) -> bool {
        matches!(self.aim, Aim::AtMost(_) | Aim::AtLeast(_))
    }

    /// Whether it is about nothing but the size of the network.
    pub fn is_about_size(&self) -> bool {
        (self.terms.iter()).all(|term| matches!(term.subject, Subject::Bytes))
    }

    /// Whether the metric is a single share between 0 and 1.
    pub fn is_share(&self) -> bool {
        matches!(self.terms.as_slice(), [term] if term.is_share && term.factor == 1.0)
    }
}

/// Two goals are the same if they come from the same function.
impl PartialEq for RawGoal {
    fn eq(&self, other: &Self) -> bool {
        (self.name, self.aim, self.on_average) == (other.name, other.aim, other.on_average)
            && self.terms.len() == other.terms.len()
    }
}

impl fmt::Display for Aim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AtMost(limit) => write!(f, "at most {limit}"),
            Self::AtLeast(limit) => write!(f, "at least {limit}"),
            Self::Minimize => f.write_str("the less the better"),
            Self::Maximize => f.write_str("the more the better"),
        }
    }
}

impl fmt::Debug for Term {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Term")
            .field("factor", &self.factor)
            .field("weighted_by", &self.weighted_by)
            .field("conditions", &self.conditions)
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for Subject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Answers(_) => "Answers(..)",
            Self::Bytes => "Bytes",
        })
    }
}

impl<O> fmt::Debug for Metric<O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(&self.terms).finish()
    }
}

impl<O> fmt::Debug for Goal<O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Goal({:?}, {})", self.metric, self.aim)
    }
}

impl fmt::Debug for RawGoal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RawGoal({}: {:?}, {})", self.name, self.terms, self.aim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::law::at_least;

    const INPUTS: &[Feature] = &[Feature::range("users", 0.0, 100.0), Feature::flag("night")];

    /// Users, night, right answer and given answer.
    const ANSWERS: [([f32; 2], f32, f32); 5] = [
        ([10.0, 0.0], 1.0, 0.9),
        ([30.0, 0.0], 1.0, 0.2),
        ([50.0, 1.0], 0.0, 0.8),
        ([10.0, 1.0], 0.0, 0.1),
        ([20.0, 0.0], 0.0, 0.4),
    ];

    fn measured<O>(metric: Metric<O>) -> f32 {
        let ratio = |term: &Term| {
            let (mut amount, mut whole) = (0.0, 0.0);
            for (input, right, answer) in &ANSWERS {
                let part = term.judge(INPUTS, input, &[*right], &[*answer]);
                amount += part.0;
                whole += part.1;
            }
            term.factor * amount / whole
        };
        metric.terms.iter().map(ratio).sum()
    }

    #[test]
    fn metrics_measure_what_they_say() {
        assert_eq!(measured(mistakes::<bool>()), 2.0 / 5.0);
        assert_eq!(measured(misses()), 1.0 / 2.0);
        assert_eq!(measured(false_alarms()), 1.0 / 3.0);
        assert_eq!(measured(misses().weighted_by("users")), 30.0 / 40.0);
        assert_eq!(measured(misses().when(at_least("users", 20.0))), 1.0);
        assert_eq!(measured(misses() * 2.0 + false_alarms() * 3.0), 2.0);
        let wrong_alarms = share(|_, right: bool, _| !right).among(|_, _, answer| answer);
        assert_eq!(measured(wrong_alarms), 1.0 / 2.0);
        let users = |row: FeatureRow<'_>, right: bool, answer: bool| {
            f32::from(right != answer) * row.number("users")
        };
        assert_eq!(measured(mean(users)), 80.0 / 5.0);
        assert!((measured(error()) - (0.1 + 0.8 + 0.8 + 0.1 + 0.4) / 5.0).abs() < 1e-6);
    }

    #[test]
    fn goals_know_what_they_are() {
        let limit = misses().at_most(0.5).named("few_misses");
        assert!(limit.is_limit() && limit.is_share());
        assert_eq!(limit.aim.to_string(), "at most 0.5");
        assert_ne!(
            limit,
            misses().at_most(0.5).on_average().named("few_misses")
        );
        let both = (misses() + false_alarms()).minimize().named("both");
        assert!(!both.is_limit() && !both.is_share());
        assert_ne!(limit, both);
        assert_eq!(both, both.clone());
    }
}
