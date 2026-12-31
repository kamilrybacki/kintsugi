use std::collections::BTreeMap;

use nemalite::domain::{Activation, FunctionSpec, Hidden, Shape};
use nemalite::feedback::{Report, Verdict};
use nemalite::{Feature, WeightArtifact};

use crate::domain::{EncodedSample, RawSample, Rng, TrainingSession, decisions::priced};
use crate::ports::{ModelTrainer, TrainError};

/// Decisions with the less likely answer that it takes to learn from scores. With fewer, a handful of
/// lucky or unlucky outcomes decides about everything.
pub const ENOUGH_TRIED: usize = 20;
/// Neurons of the networks that guess scores.
const NEURONS: usize = 16;
/// Every score is guessed by a network that hasn't seen it.
const FOLDS: usize = 5;

/// What scores have to say.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settled {
    /// One label per decision with a score, in the same order. Not for training on their own: only
    /// together they are right on average.
    pub labels: Vec<RawSample>,
    /// Scores that can be compared: those of decisions where both answers were possible.
    pub scores: usize,
    /// How many of these decisions tried the less likely answer.
    pub tried: usize,
}

impl Settled {
    /// Whether there are enough decisions to learn from.
    pub fn is_enough(&self) -> bool {
        self.tried >= ENOUGH_TRIED
    }
}

/// Turns scores into labels: which answer would have been better, and by how much.
///
/// A score only tells how it went with the answer that was given. What the other one would have
/// brought is guessed by a small network from all other scores. Where that guess can be compared with
/// what happened, the difference counts as many times as such a decision is rare, so that errors of
/// the guess even out. That's known as doubly robust estimation.
///
/// Empty unless there are [`ENOUGH_TRIED`] decisions that tried the less likely answer.
pub fn settle(
    trainer: &impl ModelTrainer,
    spec: &FunctionSpec,
    reports: &[Report],
) -> Result<Settled, TrainError> {
    let rows: Vec<_> = (reports.iter())
        .filter(|report| report.chance < 1.0)
        .filter_map(|report| match report.verdict {
            Verdict::Score(score) => Some((report, score)),
            _ => None,
        })
        .collect();
    let mut settled = Settled {
        labels: Vec::new(),
        scores: rows.len(),
        tried: (rows.iter().filter(|(row, _)| row.chance <= 0.5)).count(),
    };
    if !settled.is_enough() {
        return Ok(settled);
    }

    let count = rows.len() as f32;
    let mean = rows.iter().map(|(_, score)| score / count).sum::<f32>();
    let spread = (rows.iter()).map(|(_, score)| (score - mean) * (score - mean) / count);
    let spread = spread.sum::<f32>().sqrt();
    if spread == 0.0 {
        return Ok(settled);
    }
    let seen = |row: &Report, answer: f32| -> Vec<f32> {
        let input = spec.inputs.iter().zip(&row.input);
        let input = input.map(|(feature, &value)| feature.normalize(value));
        input.chain([answer]).collect()
    };
    let lessons: Vec<_> = (rows.iter())
        .map(|(row, score)| EncodedSample {
            input: seen(row, row.answer[0]),
            target: vec![(score - mean) / spread],
            stakes: Vec::new(),
            origin: 0,
        })
        .collect();
    let guessers = (0..FOLDS)
        .map(|fold| {
            let lessons: Vec<_> = (lessons.iter().enumerate())
                .filter(|(i, _)| i % FOLDS != fold)
                .map(|(_, lesson)| lesson.clone())
                .collect();
            guesser(trainer, spec, &lessons)
        })
        .collect::<Result<Vec<_>, _>>()?;

    settled.labels = (rows.iter().zip(&lessons).enumerate())
        .filter_map(|(i, ((row, _), lesson))| {
            let guess = |answer: f32| {
                let network: &WeightArtifact = &guessers[i % FOLDS];
                let mut hidden = vec![0.0; network.shape.hidden];
                let mut score = [0.0];
                (network.network()).logits(&seen(row, answer), &mut hidden, &mut score);
                score[0]
            };
            let (no, yes) = (guess(0.0), guess(1.0));
            let surprise = |guess: f32| (lesson.target[0] - guess) / row.chance;
            let gain = if row.answer[0] > 0.5 {
                yes - no + surprise(yes)
            } else {
                yes - no - surprise(no)
            };
            let better = f32::from(u8::from(gain > 0.0));
            priced(row.input.clone(), better, gain.abs() * spread)
        })
        .collect();
    Ok(settled)
}

/// Learns to guess a score from an input and an answer.
fn guesser(
    trainer: &impl ModelTrainer,
    spec: &FunctionSpec,
    lessons: &[EncodedSample],
) -> Result<WeightArtifact, TrainError> {
    const SCORE: &[Feature] = &[Feature::real("score")];
    let spec = FunctionSpec {
        outputs: SCORE,
        activation: Activation::Identity,
        hidden: Hidden::Neurons(NEURONS),
        ..*spec
    };
    let mut rng = Rng::seeded(spec.hash.as_raw());
    let shape = Shape::new(spec.inputs.len() + 1, NEURONS, 1);
    let weights = trainer.initialize_in(&spec, shape, &mut rng);
    let mut session = TrainingSession::new(weights, rng);
    // Twenty times each, in batches of 32.
    let updates = (lessons.len() * 20 / 32).max(400);
    trainer.practise(&mut session, lessons, updates)?;
    Ok(session.weights)
}

/// Combines labels of a metric for the very same input into one, because a list of labels has only
/// room for one.
pub fn pool(labels: Vec<RawSample>) -> Vec<RawSample> {
    let mut sums: BTreeMap<Vec<u32>, (Vec<f32>, f32, f32)> = BTreeMap::new();
    for label in labels {
        let key = label.input.iter().map(|value| value.to_bits()).collect();
        let (_, sum, count) = sums.entry(key).or_insert((label.input, 0.0, 0.0));
        let sign = if label.target[0] > 0.5 { 1.0 } else { -1.0 };
        *sum += sign * label.weight;
        *count += 1.0;
    }
    (sums.into_values())
        .filter_map(|(input, sum, count)| {
            let better = f32::from(u8::from(sum > 0.0));
            priced(input, better, sum.abs() / count)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::SimpleMlpTrainer;
    use crate::domain::SAMPLE_SPEC as SPEC;

    /// Machines above a load of 4 need help. Ignoring that is worse than helping in vain, and the
    /// busier a machine is, the worse everything gets, which nobody can do anything about.
    fn reports(count: usize, share: f32) -> Vec<Report> {
        let mut rng = Rng::seeded(3);
        (0..count)
            .map(|_| {
                let load = rng.between(0.0, 10.0);
                let tries = rng.unit() < share;
                let answer = (load > 6.0) != tries;
                let harm = match (answer, load > 4.0) {
                    (true, false) => 5.0,
                    (false, true) => 20.0,
                    _ => 0.0,
                };
                Report {
                    input: vec![load, 0.0],
                    answer: vec![f32::from(u8::from(answer))],
                    chance: if tries { share } else { 1.0 - share },
                    verdict: Verdict::Score(-harm - 3.0 * load + rng.between(-2.0, 2.0)),
                }
            })
            .collect()
    }

    #[test]
    fn scores_say_which_answer_is_better_on_average() {
        let trainer = SimpleMlpTrainer::default();
        let settled = settle(&trainer, &SPEC, &reports(1500, 0.1)).unwrap();
        assert!(settled.is_enough() && settled.labels.len() > 1400);
        // What a yes brings more than a no, for machines with about this load.
        let gain = |from: f32, to: f32| {
            let near = settled.labels.iter();
            let near: Vec<_> = near
                .filter(|one| (from..to).contains(&one.input[0]))
                .collect();
            let signed = near
                .iter()
                .map(|one| one.weight * (2.0 * one.target[0] - 1.0));
            signed.sum::<f32>() / near.len() as f32
        };
        for (from, to, right) in [(0.5, 3.5, -5.0), (4.5, 6.0, 20.0), (6.5, 9.5, 20.0)] {
            let gain = gain(from, to);
            assert!((gain - right).abs() < 4.0, "{gain} instead of {right}");
        }
    }

    #[test]
    fn too_few_tries_teach_nothing() {
        let trainer = SimpleMlpTrainer::default();
        let settled = settle(&trainer, &SPEC, &reports(300, 0.02)).unwrap();
        assert!(!settled.is_enough() && settled.labels.is_empty());
        assert_eq!(settled.scores, 300);
        // Without `explore` there's nothing to compare at all.
        let mut sure = reports(300, 0.1);
        sure.iter_mut().for_each(|report| report.chance = 1.0);
        assert_eq!(settle(&trainer, &SPEC, &sure), Ok(Settled::default()));
    }

    #[test]
    fn labels_for_the_same_input_are_combined() {
        let label = |load: f32, better: f32, weight| priced(vec![load, 0.0], better, weight);
        let labels = [
            label(1.0, 1.0, 30.0),
            label(1.0, 0.0, 10.0),
            label(2.0, 0.0, 4.0),
            label(3.0, 1.0, 4.0),
            label(3.0, 0.0, 4.0),
        ];
        let pooled = pool(labels.into_iter().flatten().collect());
        let pooled: Vec<_> = (pooled.iter())
            .map(|one| (one.input[0], one.target[0], one.weight))
            .collect();
        assert_eq!(pooled, [(1.0, 1.0, 10.0), (2.0, 0.0, 4.0)]);
    }
}
