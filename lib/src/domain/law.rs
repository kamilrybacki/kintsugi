//! Laws: what a function has to do for every input, not only for the ones somebody has tried.
//!
//! They are listed in `always = [..]` and proven before weights can be frozen.

use std::fmt;
use std::marker::PhantomData;

use super::Feature;
use crate::encoding::{FeatureDecode, natural};

/// Restricts one input feature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Condition {
    /// The flag is set.
    Is(&'static str),
    /// The flag is not set.
    IsNot(&'static str),
    /// The number is at least this large, in natural units.
    AtLeast(&'static str, f32),
    /// The number is at most this large, in natural units.
    AtMost(&'static str, f32),
}

impl Condition {
    /// The input feature that it is about.
    pub const fn feature(&self) -> &'static str {
        match self {
            Self::Is(name) | Self::IsNot(name) | Self::AtLeast(name, _) | Self::AtMost(name, _) => {
                name
            }
        }
    }
}

impl fmt::Display for Condition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Is(name) => write!(f, "{name}"),
            Self::IsNot(name) => write!(f, "not {name}"),
            Self::AtLeast(name, value) => write!(f, "{name} >= {value}"),
            Self::AtMost(name, value) => write!(f, "{name} <= {value}"),
        }
    }
}

/// The flag `feature` is set.
pub const fn is(feature: &'static str) -> Condition {
    Condition::Is(feature)
}

/// The flag `feature` is not set.
pub const fn is_not(feature: &'static str) -> Condition {
    Condition::IsNot(feature)
}

/// The number `feature` is `value` or more, in natural units.
pub const fn at_least(feature: &'static str, value: f32) -> Condition {
    Condition::AtLeast(feature, value)
}

/// The number `feature` is `value` or less, in natural units.
pub const fn at_most(feature: &'static str, value: f32) -> Condition {
    Condition::AtMost(feature, value)
}

/// Something that has to hold for every possible input, not just for the ones somebody thought of.
///
/// ```
/// use nemalite::law::{Law, at_least, is, is_not};
///
/// fn never_for_billing() -> Law<bool> {
///     Law::when(is("is_billing")).returns(false)
/// }
///
/// fn always_when_most_requests_fail() -> Law<bool> {
///     Law::when(at_least("error_rate", 80.0)).and(is_not("is_billing")).returns(true)
/// }
/// ```
///
/// Weights can only be frozen once all laws of a function are proven for them.
#[derive(Clone, Debug, PartialEq)]
pub struct Law<O> {
    conditions: Vec<Condition>,
    expected: Vec<f32>,
    output: PhantomData<O>,
}

/// A law that still lacks its conclusion; see [`Law::when`].
#[derive(Clone, Debug, PartialEq)]
pub struct Conditions(Vec<Condition>);

impl Law<()> {
    /// Begins a law with the inputs that it is about.
    pub fn when(condition: Condition) -> Conditions {
        Conditions(vec![condition])
    }
}

impl Conditions {
    /// Narrows the law down to inputs that meet this condition as well.
    #[must_use]
    pub fn and(mut self, condition: Condition) -> Self {
        self.0.push(condition);
        self
    }

    /// States what the function returns whenever the conditions are met.
    pub fn returns<O: FeatureDecode>(self, output: O) -> Law<O> {
        Law {
            conditions: self.0,
            expected: natural(&output),
            output: PhantomData,
        }
    }
}

/// The law of a function, as listed in `always = [..]`.
pub type LawFn<O> = fn() -> Law<O>;

/// A [`Law`] with its output type erased.
#[derive(Clone, Debug, PartialEq)]
pub struct RawLaw {
    /// What an input has to meet for the law to say something about it.
    pub conditions: Vec<Condition>,
    /// Required output in natural units and schema order.
    pub expected: Vec<f32>,
}

impl RawLaw {
    /// Whether the law says what the answer to this input is, given in natural units. Sees numbers the
    /// way a network does: whatever is beyond the range of a feature counts as the end of it.
    pub fn covers(&self, features: &[Feature], input: &[f32]) -> bool {
        self.conditions.iter().all(|condition| {
            let name = condition.feature();
            let Some(slot) = features.iter().position(|feature| feature.name == name) else {
                return false;
            };
            let seen = |value: f32| features[slot].normalize(value);
            let value = seen(input[slot]);
            match *condition {
                Condition::Is(_) => value > 0.5,
                Condition::IsNot(_) => value <= 0.5,
                Condition::AtLeast(_, limit) => value >= seen(limit),
                Condition::AtMost(_, limit) => value <= seen(limit),
            }
        })
    }
}

impl<O> From<Law<O>> for RawLaw {
    fn from(law: Law<O>) -> Self {
        Self {
            conditions: law.conditions,
            expected: law.expected,
        }
    }
}

impl fmt::Display for RawLaw {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("when ")?;
        for (index, condition) in self.conditions.iter().enumerate() {
            let separator = if index == 0 { "" } else { " and " };
            write!(f, "{separator}{condition}")?;
        }
        write!(f, ", always {:?}", self.expected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn laws_cover_what_a_network_sees() {
        const FEATURES: &[Feature] = &[Feature::range("load", 0.0, 10.0), Feature::flag("idle")];
        let law = Law::when(at_least("load", 9.0)).and(is_not("idle"));
        let law = RawLaw::from(law.returns(true));
        assert!(law.covers(FEATURES, &[9.0, 0.0]) && law.covers(FEATURES, &[99.0, 0.0]));
        assert!(!law.covers(FEATURES, &[8.9, 0.0]) && !law.covers(FEATURES, &[9.5, 1.0]));
    }

    #[test]
    fn laws_read_like_sentences() {
        let law = Law::when(at_least("error_rate", 80.0))
            .and(is_not("is_billing"))
            .returns(true);
        let law = RawLaw::from(law);
        assert_eq!(law.expected, [1.0]);
        assert_eq!(
            law.to_string(),
            "when error_rate >= 80 and not is_billing, always [1.0]"
        );
    }
}
