use super::balancing::is_choice;
use super::weighing::{Train, WORST, base_weights, fault, in_halves, with_weight};
use crate::domain::{EncodedSample, RawSample, SampleError, Task, losses};
use crate::ports::TrainError;

/// Fewer of the newest facts can't stand on their own.
const FEWEST: usize = 20;
/// Newest facts that decide how far back it's worth looking: a quarter of all, but at least and at most as
/// many as this.
const EXAM: (usize, usize) = (10, 100);
/// Standard errors that the memory in use may be behind the best one and still be as good.
const TOLERANCE: f32 = 0.5;

/// How much of what a function was told it should still go by.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Memory {
    /// How many of the newest facts to learn from.
    pub newest: usize,
    /// The last facts, which networks were asked about that had learned from the others.
    pub exam: usize,
    /// The share of what these facts weigh that was wrong. `None` if there are too few to tell.
    pub error: Option<f32>,
}

#[derive(Debug, thiserror::Error)]
pub(super) enum MemoryError {
    #[error(transparent)]
    Train(#[from] TrainError),
    #[error("invalid label: {0}")]
    InvalidLabel(#[from] SampleError),
}

/// Finds out how far back it's worth looking, given facts from the oldest to the newest.
///
/// The world changes, and nobody says when. So this tries all facts, the newer half, the newer quarter and
/// so on, and also the ones that the function goes by now. Two networks learn from each of them, both without one half of the very newest facts, and are
/// asked about that half. The longest memory wins that isn't measurably worse than the best one, so that
/// nothing is forgotten by chance. But it only gets longer than it is now if that is the best: what was
/// forgotten once was probably wrong.
///
/// If the newest facts are `suspects`, because they came as a surprise, the exam is about them and as many
/// before them. In a longer one, facts from before the change would outvote them.
///
/// All facts have to stay around, also those that nobody goes by any more: next time they may be worth
/// something again. Unless it `may_forget`, this only finds out how good a network is that knows all of them.
pub(super) fn remember(
    task: &Task,
    facts: &[RawSample],
    current: usize,
    suspects: Option<usize>,
    may_forget: bool,
    train: &mut Train<'_>,
) -> Result<Memory, MemoryError> {
    let count = facts.len();
    if count < 2 * FEWEST {
        return Ok(Memory {
            newest: count,
            ..Memory::default()
        });
    }
    let raw: Vec<_> = facts.iter().map(|one| task.overrule(one)).collect();
    let base = base_weights(&raw);
    let is_even = base.iter().all(|weight| *weight == 1.0);
    let encoded = (raw.iter().zip(&base))
        .map(|(one, &weight)| {
            let encoded = one.encode(&task.spec)?;
            Ok(match is_even {
                true => encoded,
                false => with_weight(&encoded, weight),
            })
        })
        .collect::<Result<Vec<EncodedSample>, SampleError>>()?;
    let is_choice = is_choice(&task.spec, &raw);

    let mut exam = (count / 4).clamp(EXAM.0, EXAM.1);
    if let Some(suspects) = suspects {
        exam = exam.min((2 * suspects).max(FEWEST));
    }
    let start = count - exam;
    let halves = in_halves(count - start);
    let mut lengths = vec![count];
    if may_forget {
        let halves = std::iter::successors(Some(count / 2), |half| Some(half / 2));
        lengths.extend(halves.take_while(|&half| half >= FEWEST));
        lengths.extend(Some(current).filter(|current| (FEWEST..count).contains(current)));
        lengths.sort_unstable_by(|a, b| b.cmp(a));
        lengths.dedup();
    }
    let mut tried = Vec::new();
    for length in lengths {
        let mut losses_of = vec![0.0; count - start];
        let mut faults = vec![0.0; count - start];
        for half in [false, true] {
            let is_asked = |i: usize| i >= start && halves[i - start] == half;
            let lessons = (count - length..count).filter(|&i| !is_asked(i));
            let lessons: Vec<_> = lessons.map(|i| encoded[i].clone()).collect();
            let network = train(&lessons)?;
            for i in (start..count).filter(|&i| is_asked(i)) {
                let loss = losses(&network, &encoded[i..=i])[0];
                losses_of[i - start] = loss.min(WORST * base[i]);
                faults[i - start] = fault(task, is_choice, &network, &encoded[i], &raw[i]);
            }
        }
        tried.push((length, losses_of, faults));
    }

    let sum = |losses: &[f32]| losses.iter().sum::<f32>();
    let best = tried.iter().map(|(_, losses, _)| losses);
    let best = best.min_by(|a, b| sum(a).total_cmp(&sum(b)));
    let best = best.expect("all facts are always tried").clone();
    let is_as_good = |length: usize, losses: &[f32]| {
        let gaps = || losses.iter().zip(&best).map(|(a, b)| a - b);
        let count = best.len() as f32;
        let mean = gaps().sum::<f32>() / count;
        let spread = gaps().map(|gap| (gap - mean) * (gap - mean)).sum::<f32>() / (count - 1.0);
        let tolerance = if length > current { 0.0 } else { TOLERANCE };
        mean <= tolerance * (spread / count).sqrt()
    };
    let (newest, _, faults) = (tried.into_iter())
        .find(|(length, losses, _)| is_as_good(*length, losses))
        .expect("the best one is as good as itself");
    let weights = &base[start..];
    let wrong = faults
        .iter()
        .zip(weights)
        .map(|(fault, weight)| fault * weight);
    let error = wrong.sum::<f32>() / weights.iter().sum::<f32>();
    Ok(Memory {
        newest,
        exam: count - start,
        error: Some(error),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{BoundProver, LocalEvalRunner, SimpleMlpTrainer};
    use crate::domain::{InputSampler, SAMPLE_SPEC as SPEC, Source};
    use crate::services::{BuildConfig, Builder, Habits};
    use nemalite::domain::RawCase;

    /// What people say about machines that are overloaded above each of these limits, one after the other.
    fn facts(limits: &[(f32, usize)]) -> Vec<RawSample> {
        let count = limits.iter().map(|(_, count)| count).sum();
        let mut inputs = InputSampler::seeded(4).random(&SPEC, count).into_iter();
        let said = |(limit, count): &(f32, usize)| -> Vec<_> {
            let inputs = inputs.by_ref().take(*count);
            inputs
                .map(|input| {
                    let target = [f32::from(u8::from(input[0] > *limit))];
                    RawSample::new(input, target).by(Source::Feedback)
                })
                .collect()
        };
        limits.iter().flat_map(said).collect()
    }

    fn look_back(facts: &[RawSample], current: usize, may_forget: bool) -> Memory {
        let case = |load: f32, expected: f32| RawCase {
            input: vec![load, 0.0],
            expected: vec![expected],
        };
        let task = Task::new(SPEC, [case(9.5, 1.0), case(0.5, 0.0)], []).unwrap();
        let builder = Builder {
            trainer: &SimpleMlpTrainer::default(),
            evaluator: &LocalEvalRunner::default(),
            prover: &BoundProver::default(),
            config: BuildConfig::default(),
        };
        let habits = Habits::first(&SPEC);
        let mut train = |lessons: &[_]| builder.try_out(&task, lessons, habits, 1);
        remember(&task, facts, current, None, may_forget, &mut train).unwrap()
    }

    #[test]
    fn little_is_forgotten_as_long_as_the_world_stays_the_same() {
        for count in [30, 100, 700] {
            let memory = look_back(&facts(&[(6.0, count)]), usize::MAX, true);
            // Half of what there is can be as good by chance, but not a quarter.
            assert!(memory.newest >= count / 2, "{memory:?}");
            assert_eq!(memory.error.is_some(), count >= 40);
            assert!(memory.error.is_none_or(|error| error < 0.1), "{memory:?}");
        }
    }

    #[test]
    fn facts_that_come_in_turns_are_no_problem() {
        let mut facts = facts(&[(6.0, 200)]);
        let (mut yes, mut no) = (Vec::new(), Vec::new());
        for fact in facts.drain(..) {
            if fact.target[0] > 0.5 {
                yes.push(fact)
            } else {
                no.push(fact)
            }
        }
        let turns: Vec<_> = yes.into_iter().zip(no).flat_map(|(a, b)| [a, b]).collect();
        let memory = look_back(&turns, usize::MAX, true);
        assert_eq!(memory.newest, turns.len());
        assert!(memory.error.unwrap() < 0.1, "{memory:?}");
    }

    #[test]
    fn what_was_right_before_the_world_changed_is_forgotten() {
        let facts = facts(&[(7.0, 600), (3.0, 150)]);
        let memory = look_back(&facts, usize::MAX, true);
        assert!((20..=190).contains(&memory.newest), "{}", memory.newest);
        assert!(memory.error.unwrap() < 0.1, "{memory:?}");

        let everything = look_back(&facts, usize::MAX, false);
        assert_eq!(everything.newest, 750);
        assert!(everything.error > memory.error);
    }

    #[test]
    fn what_was_forgotten_too_early_comes_back() {
        let memory = look_back(&facts(&[(6.0, 700)]), 40, true);
        assert!(memory.newest > 150, "{}", memory.newest);
    }
}
