use std::fmt;

use super::{Condition, Feature, FeatureKind};

/// Read access to feature values by name.
#[derive(Clone, Copy, Debug)]
pub struct FeatureRow<'a> {
    features: &'a [Feature],
    values: &'a [f32],
}

impl<'a> FeatureRow<'a> {
    /// Values in natural units, in the order of the features.
    ///
    /// # Panics
    /// If there is not exactly one value per feature.
    pub fn new(features: &'a [Feature], values: &'a [f32]) -> Self {
        assert_eq!(features.len(), values.len(), "one value per feature");
        Self { features, values }
    }

    /// All values in the order of the features, in natural units.
    pub fn values(&self) -> &'a [f32] {
        self.values
    }

    /// The value of a feature, 0 or 1 for a flag.
    ///
    /// # Panics
    /// If there is no feature called `name`.
    pub fn number(&self, name: &str) -> f32 {
        self.features
            .iter()
            .position(|feature| feature.name == name)
            .map(|slot| self.values[slot])
            .unwrap_or_else(|| panic!("no feature called `{name}`"))
    }

    /// Whether a flag is set.
    ///
    /// # Panics
    /// If there is no feature called `name`.
    pub fn flag(&self, name: &str) -> bool {
        self.number(name) > 0.5
    }

    /// Whether a condition holds, as in a [law](super::Law).
    ///
    /// # Panics
    /// If it is about a feature that isn't there.
    pub fn meets(&self, condition: &Condition) -> bool {
        match *condition {
            Condition::Is(name) => self.flag(name),
            Condition::IsNot(name) => !self.flag(name),
            Condition::AtLeast(name, value) => self.number(name) >= value,
            Condition::AtMost(name, value) => self.number(name) <= value,
        }
    }
}

/// `name = value` pairs, for people to read.
impl fmt::Display for FeatureRow<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (slot, (feature, value)) in self.features.iter().zip(self.values).enumerate() {
            let separator = if slot == 0 { "" } else { ", " };
            write!(f, "{separator}{} = ", feature.name)?;
            match feature.kind {
                FeatureKind::Flag => write!(f, "{}", *value > 0.5)?,
                FeatureKind::Range { .. } | FeatureKind::Real => write!(f, "{value}")?,
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::law::{at_least, at_most, is, is_not};

    const FEATURES: &[Feature] = &[Feature::range("load", 0.0, 10.0), Feature::flag("idle")];

    #[test]
    fn rows_are_readable_by_name() {
        let row = FeatureRow::new(FEATURES, &[7.5, 1.0]);
        assert_eq!(row.number("load"), 7.5);
        assert!(row.flag("idle"));
        assert_eq!(row.to_string(), "load = 7.5, idle = true");
    }

    #[test]
    fn rows_meet_conditions() {
        let row = FeatureRow::new(FEATURES, &[7.5, 1.0]);
        assert!(row.meets(&at_least("load", 7.5)) && row.meets(&at_most("load", 7.5)));
        assert!(!row.meets(&at_least("load", 8.0)) && !row.meets(&at_most("load", 7.0)));
        assert!(row.meets(&is("idle")) && !row.meets(&is_not("idle")));
    }
}
