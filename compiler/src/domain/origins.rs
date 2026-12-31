//! Labels that belong together.
//!
//! The tools of one server are described by the same person, and a customer calls more than once. So labels
//! of the same origin resemble each other, and whoever has learned from some of them knows more about the
//! others than about a new server or a new customer. An exam with both on it would be too easy.

use std::collections::BTreeMap;

use super::{EncodedSample, Rng};

/// Which labels are of the same origin. One that says nothing about its origin has one of its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Origins {
    /// The number of its origin for each label, counted from the first label on.
    of: Vec<usize>,
    count: usize,
    is_known: bool,
}

impl Origins {
    pub(crate) fn of(samples: &[EncodedSample]) -> Self {
        Self::from_ids(samples.iter().map(|one| one.origin))
    }

    /// From the numbers in [`EncodedSample::origin`].
    pub(crate) fn from_ids(ids: impl IntoIterator<Item = u64>) -> Self {
        let mut numbers = BTreeMap::new();
        let mut count = 0;
        let mut next = || {
            count += 1;
            count - 1
        };
        let of: Vec<_> = (ids.into_iter())
            .map(|id| match id {
                0 => next(),
                id => *numbers.entry(id).or_insert_with(&mut next),
            })
            .collect();
        Self {
            is_known: !numbers.is_empty(),
            of,
            count,
        }
    }

    /// Whether any label says where it's from.
    pub(crate) fn is_known(&self) -> bool {
        self.is_known
    }

    pub(crate) fn count(&self) -> usize {
        self.count
    }

    pub(crate) fn number_of(&self, label: usize) -> usize {
        self.of[label]
    }

    /// Deals the labels to this many hands of about the same size, without splitting an origin. Returns
    /// positions, or `None` if nobody knows about origins or if there are fewer than hands.
    pub(crate) fn deal(&self, hands: usize, rng: &mut Rng) -> Option<Vec<Vec<usize>>> {
        if !self.is_known || self.count < hands.max(2) {
            return None;
        }
        let mut groups = vec![Vec::new(); self.count];
        for (label, &origin) in self.of.iter().enumerate() {
            groups[origin].push(label);
        }
        // Chance decides about equal ones. The largest come first, because the small ones fill the gaps.
        rng.shuffle(&mut groups);
        groups.sort_by_key(|group| std::cmp::Reverse(group.len()));
        let mut dealt = vec![Vec::new(); hands];
        for group in groups {
            let smallest = dealt.iter_mut().min_by_key(|hand| hand.len());
            smallest.expect("there are hands").extend(group);
        }
        // Otherwise the first hand always has the largest origin.
        rng.shuffle(&mut dealt);
        dealt.iter_mut().for_each(|hand| rng.shuffle(hand));
        Some(dealt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nobody_shares_an_origin_with_a_label_that_has_none() {
        let origins = Origins::from_ids([0, 7, 0, 9, 7]);
        assert!(origins.is_known());
        assert_eq!(origins.count(), 4);
        let numbers: Vec<_> = (0..5).map(|label| origins.number_of(label)).collect();
        assert_eq!(numbers, [0, 1, 2, 3, 1]);
        let nobody = Origins::from_ids([0, 0]);
        assert_eq!((nobody.is_known(), nobody.count()), (false, 2));
        assert_eq!(nobody.deal(2, &mut Rng::seeded(1)), None);
    }

    #[test]
    fn an_origin_is_never_split_and_hands_are_about_the_same_size() {
        // One of 40, some of 5 and a lot with a single label.
        let ids = (0..200_u64).map(|label| match label {
            0..40 => 1,
            40..100 => 2 + label / 5,
            _ => 1000 + label,
        });
        let origins = Origins::from_ids(ids);
        for seed in 0..20 {
            let hands = origins.deal(5, &mut Rng::seeded(seed)).unwrap();
            assert_eq!(hands.iter().map(Vec::len).collect::<Vec<_>>(), [40; 5]);
            let mut all = hands.concat();
            all.sort_unstable();
            assert_eq!(all, (0..200).collect::<Vec<_>>());
            for origin in 0..origins.count() {
                let holders = hands
                    .iter()
                    .filter(|hand| (hand.iter()).any(|&label| origins.number_of(label) == origin));
                assert_eq!(holders.count(), 1);
            }
        }
        // Nobody gets nothing.
        assert_eq!(
            Origins::from_ids([1, 1, 2, 2]).deal(3, &mut Rng::seeded(1)),
            None
        );
        assert_eq!(Origins::from_ids([1, 1]).deal(1, &mut Rng::seeded(1)), None);
    }
}
