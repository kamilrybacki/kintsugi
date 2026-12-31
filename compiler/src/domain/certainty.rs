//! What a few labels can say about all the inputs that nobody has labelled.
//!
//! If 11 of 1,117 outages were missed, that is 1%. The share among all outages may still be a little more,
//! and about half of the time it is. So a network has to do better than a limit by as much as luck
//! could explain. This is the test of Clopper and Pearson (1934), used as in "Neyman-Pearson
//! classification algorithms and NP receiver operating characteristics" (Tong, Feng and Li, 2018).
//!
//! Everything here is made of the four basic operations, which give the same bits everywhere.

/// How likely a limit has to be kept.
pub const SURE: f64 = 0.95;
/// The same, in standard deviations of a sum of many things.
pub(crate) const DEVIATIONS: f64 = 1.645;

/// How many standard deviations it takes to be [`SURE`] if the deviation itself is only known from this many
/// cases: the one-sided quantile of Student's t distribution.
pub(crate) fn deviations(cases: u64) -> f64 {
    /// For 2 to 11 cases.
    const FEW: [f64; 10] = [
        6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812,
    ];
    match cases {
        0 | 1 => f64::INFINITY,
        2..=11 => FEW[cases as usize - 2],
        _ => {
            // Fisher and Cornish, "The percentile points of distributions having known cumulants" (1960).
            let (z, free) = (DEVIATIONS, (cases - 1) as f64);
            let (z3, z5) = (z * z * z, z * z * z * z * z);
            z + (z3 + z) / (4.0 * free) + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * free * free)
        }
    }
}

/// Chances smaller than this, next to the largest one, don't count.
const NEGLIGIBLE: f64 = 1e-20;

/// Out of `labels`, each of them hit with this `chance`: how likely every number of hits is, from the
/// first number that isn't next to impossible.
fn chances(labels: u64, chance: f64) -> (u64, Vec<f64>) {
    let n = labels as f64;
    // Starting from the likeliest number, so nothing gets too small for an `f64`.
    let likeliest = (((n + 1.0) * chance) as u64).min(labels);
    let odds = |hits: f64| (n - hits + 1.0) * chance / (hits * (1.0 - chance));
    let mut fewer = Vec::new();
    let (mut first, mut one) = (likeliest, 1.0);
    while first > 0 {
        one /= odds(first as f64);
        if one < NEGLIGIBLE {
            break;
        }
        fewer.push(one);
        first -= 1;
    }
    fewer.reverse();
    let mut all = fewer;
    all.push(1.0);
    let (mut hits, mut one) = (likeliest, 1.0);
    while hits < labels {
        hits += 1;
        one *= odds(hits as f64);
        if one < NEGLIGIBLE {
            break;
        }
        all.push(one);
    }
    let sum: f64 = all.iter().sum();
    all.iter_mut().for_each(|one| *one /= sum);
    (first, all)
}

/// The most hits among this many labels that still make it [`SURE`] that the share of hits is no more than
/// `limit` everywhere. `None` if not even zero hits do.
pub(crate) fn most_hits(labels: u64, limit: f64) -> Option<u64> {
    if limit >= 1.0 {
        return Some(labels);
    }
    if labels == 0 || limit <= 0.0 {
        return None;
    }
    let (first, chances) = chances(labels, limit);
    let mut most = first.checked_sub(1);
    let mut sum = 0.0;
    for (hits, chance) in (first..).zip(chances) {
        sum += chance;
        if sum > 1.0 - SURE {
            break;
        }
        most = Some(hits);
    }
    most
}

/// The largest share that this many hits could come from, if it isn't more bad luck than [`SURE`] allows.
pub(crate) fn share_at_worst(hits: u64, labels: u64) -> f64 {
    if hits >= labels {
        return 1.0;
    }
    let (mut low, mut high) = (hits as f64 / labels as f64, 1.0);
    for _ in 0..50 {
        let middle = 0.5 * (low + high);
        let (first, chances) = chances(labels, middle);
        let few = (hits + 1).saturating_sub(first) as usize;
        let luck: f64 = chances.iter().take(few).sum();
        if luck > 1.0 - SURE {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}

/// Labels that it takes at least to be [`SURE`] of a limit, all of them without a hit. `None` if no number is
/// enough.
pub(crate) fn labels_needed(limit: f64) -> Option<u64> {
    if limit <= 0.0 {
        return None;
    }
    let is_enough = |labels: u64| most_hits(labels, limit).is_some();
    let mut high = 1;
    while !is_enough(high) {
        high = 2_u64.checked_mul(high).filter(|&labels| labels < 1 << 40)?;
    }
    let mut low = high / 2;
    while low + 1 < high {
        let middle = low + (high - low) / 2;
        if is_enough(middle) {
            high = middle;
        } else {
            low = middle;
        }
    }
    Some(high)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::Rng;

    /// Compared with tables for the one-sided limits of Clopper and Pearson.
    #[test]
    fn the_worst_case_is_the_one_from_the_tables() {
        for (hits, labels, worst) in [
            (0, 10, 0.2589),
            (0, 40, 0.0722),
            (1, 10, 0.3942),
            (5, 10, 0.7776),
            (10, 100, 0.1637),
            (10, 10, 1.0),
        ] {
            let found = share_at_worst(hits, labels);
            assert!((found - worst).abs() < 6e-5, "{hits} of {labels}: {found}");
        }
    }

    #[test]
    fn with_few_cases_nobody_is_sure_how_much_they_differ() {
        for (cases, expected) in [
            (2, 6.314),
            (11, 1.812),
            (12, 1.796),
            (31, 1.697),
            (121, 1.658),
        ] {
            let found = deviations(cases);
            assert!((found - expected).abs() < 1e-3, "{cases}: {found}");
        }
        assert_eq!(deviations(1), f64::INFINITY);
        assert!(deviations(1_000_000) - DEVIATIONS < 1e-5);
    }

    #[test]
    fn it_takes_59_labels_for_5_percent_and_299_for_1_percent() {
        assert_eq!(labels_needed(0.05), Some(59));
        assert_eq!(labels_needed(0.01), Some(299));
        assert_eq!(labels_needed(0.001), Some(2995));
        assert_eq!(labels_needed(1.0), Some(1));
        assert_eq!(labels_needed(0.0), None);
        for limit in [0.3, 0.05, 0.01] {
            let labels = labels_needed(limit).unwrap();
            assert_eq!(most_hits(labels, limit), Some(0));
            assert_eq!(most_hits(labels - 1, limit), None);
        }
    }

    #[test]
    fn both_ways_to_ask_agree() {
        for (labels, limit) in [(1117, 0.01), (300, 0.05), (80, 0.5), (200_000, 0.3)] {
            let most = most_hits(labels, limit).unwrap();
            assert!(share_at_worst(most, labels) <= limit);
            assert!(share_at_worst(most + 1, labels) > limit);
        }
        assert_eq!(most_hits(1117, 0.01), Some(5));
        assert_eq!(most_hits(50, 1.0), Some(50));
    }

    /// Whoever keeps to it breaks the limit in one of 20 cases at most.
    #[test]
    fn it_keeps_its_word() {
        let mut rng = Rng::seeded(1);
        let (labels, limit) = (400, 0.05);
        let most = most_hits(labels, limit).unwrap();
        // The real share is a tiny bit more than allowed.
        let fooled = (0..4_000).filter(|_| {
            let hits = (0..labels).filter(|_| rng.unit() < 0.0501).count();
            hits as u64 <= most
        });
        let fooled = fooled.count() as f64 / 4_000.0;
        assert!(fooled < 0.06, "{fooled}");
    }
}
