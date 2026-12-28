use std::fmt;

use nemalite::WeightArtifact;
use nemalite::domain::Activation;

use super::balancing::{answer, is_choice, is_wrong, logits};
use super::growing::{GrowthConfig, Split};
use crate::domain::{EncodedSample, RawSample, Rng, Source, Stake, Task};
use crate::ports::TrainError;

/// How many times as much as any other label a fact may count.
const FACTORS: [f32; 4] = [1.0, 4.0, 16.0, 64.0];
/// Most that a label of a metric may count next to an ordinary one. A single expensive outcome
/// shouldn't decide about everything.
const MOST: f32 = 20.0;

/// How much facts count next to all other labels, and what came of it.
///
/// Labels that describe how things should be come by the thousand, because a teacher makes them. What
/// is known about real decisions is rare. If both counted the same, the few would be outvoted, even
/// where the many are wrong.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attention {
    /// Labels by people, by feedback or by a metric.
    pub facts: usize,
    /// Everything else.
    pub opinions: usize,
    /// How many times as much each fact counts.
    pub factor: f32,
    /// Labels by a judge that turned out to count as much as facts, because networks got more facts
    /// right with them. Zero if they count like all other opinions.
    pub trusted: usize,
    /// The share of the facts that a network gets wrong which has only learned the opinions. Weighted,
    /// if a metric says how much they matter. For numbers, how far it's off, as a share of the range.
    pub before: f32,
    /// The same for networks that have learned from the other facts, too.
    pub after: f32,
    is_numeric: bool,
}

impl Attention {
    fn choice(&self) -> (f32, bool) {
        (self.factor, self.trusted > 0)
    }
}

/// `200 labels are facts and count 16 times as much as the other 1000: ..`
impl fmt::Display for Attention {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            facts,
            opinions,
            factor,
            trusted,
            before,
            after,
            is_numeric,
        } = self;
        let count = if *factor == 1.0 {
            "count as much as".to_owned()
        } else {
            format!("count {factor} times as much as")
        };
        let judge = match trusted {
            0 => String::new(),
            trusted => format!(", and so do {trusted} by a judge"),
        };
        let what = if *is_numeric { "off by" } else { "wrong for" };
        let percent = |share: &f32| format!("{:.1}%", share * 100.0);
        write!(
            f,
            "{facts} labels are facts and {count} the other {opinions}{judge}: {what} {} of those it \
             hasn't seen, before {}",
            percent(after),
            percent(before)
        )
    }
}

/// Decides how much each label counts.
#[derive(Debug)]
pub(super) struct Weigher<'a> {
    task: &'a Task,
    raw: &'a [RawSample],
    encoded: &'a [EncodedSample],
    /// How much each label counts among its own kind, 1 on average.
    base: Vec<f32>,
    facts: Vec<usize>,
}

/// Trains a network on some labels.
pub(super) type Train<'a> = dyn FnMut(&[EncodedSample]) -> Result<WeightArtifact, TrainError> + 'a;

impl<'a> Weigher<'a> {
    pub(super) fn new(task: &'a Task, raw: &'a [RawSample], encoded: &'a [EncodedSample]) -> Self {
        let facts = (0..raw.len()).filter(|&i| raw[i].source.is_fact());
        Self {
            task,
            raw,
            encoded,
            base: base_weights(raw),
            facts: facts.collect(),
        }
    }

    /// Finds out how much facts should count: as much as it takes to get those right that a network
    /// hasn't seen, and no more. `None` if there are no facts, or nothing else.
    pub(super) fn attention(
        &self,
        config: &GrowthConfig,
        seed: u64,
        train: &mut Train<'_>,
    ) -> Result<Option<Attention>, TrainError> {
        let split = Split::new(self.facts.len(), config, &mut Rng::seeded(seed));
        let Some(split) = split.filter(|_| self.facts.len() < self.raw.len()) else {
            return Ok(None);
        };
        // Positions among all labels.
        let exams: Vec<Vec<usize>> = (split.exams().into_iter())
            .map(|exam| exam.into_iter().map(|i| self.facts[i]).collect())
            .collect();
        let mut is_lesson: Vec<_> = self.raw.iter().map(|one| !one.source.is_fact()).collect();
        let before = {
            let network = train(&self.lessons((1.0, false), &is_lesson))?;
            self.faults(&[network], &[exams.concat()])
        };
        is_lesson.fill(true);
        let judged = self.raw.iter().filter(|one| one.source == Source::Judge);
        let judged = judged.count();
        // First without trust in the judge, so that it has to earn that.
        let mut choices: Vec<_> = FACTORS.map(|factor| (factor, false)).into();
        if judged > 0 {
            choices.extend(FACTORS[1..].iter().map(|&factor| (factor, true)));
        }
        let mut best: Option<((f32, bool), f32)> = None;
        for choice in choices {
            let mut networks = Vec::new();
            for exam in &exams {
                exam.iter().for_each(|&i| is_lesson[i] = false);
                networks.push(train(&self.lessons(choice, &is_lesson))?);
                exam.iter().for_each(|&i| is_lesson[i] = true);
            }
            let faults = self.faults(&networks, &exams);
            if best.is_none_or(|(_, fewest)| faults < fewest) {
                best = Some((choice, faults));
            }
            if faults == 0.0 {
                break;
            }
        }
        let ((factor, trusts_judge), after) = best.expect("there is a first choice");
        Ok(Some(Attention {
            facts: self.facts.len(),
            opinions: self.raw.len() - self.facts.len(),
            factor,
            trusted: if trusts_judge { judged } else { 0 },
            before,
            after,
            is_numeric: self.is_numeric(),
        }))
    }

    /// How much each label has to say in a goal. Nothing if it's the same for all.
    pub(super) fn say(&self, attention: Option<&Attention>) -> Vec<f32> {
        match attention {
            Some(attention) if attention.factor > 1.0 => (self.raw.iter())
                .map(|one| factor_of(one, attention.choice()))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// All labels with how much they count. Without facts and weights they stay as they are, down to
    /// the last bit of what is learned from them.
    pub(super) fn weighed(&self, attention: Option<&Attention>) -> Vec<EncodedSample> {
        let choice = attention.map_or((1.0, false), Attention::choice);
        self.lessons(choice, &vec![true; self.raw.len()])
    }

    fn lessons(&self, choice: (f32, bool), is_lesson: &[bool]) -> Vec<EncodedSample> {
        let chosen = || (0..self.raw.len()).filter(|&i| is_lesson[i]);
        let weight = |i: usize| self.base[i] * factor_of(&self.raw[i], choice);
        let mean = chosen().map(weight).sum::<f32>() / chosen().count().max(1) as f32;
        let is_even = chosen().all(|i| weight(i) == 1.0);
        chosen()
            .map(|i| {
                let mut sample = self.encoded[i].clone();
                if !is_even {
                    let stake = Stake {
                        weight: weight(i) / mean,
                        lean: 0.0,
                    };
                    sample.stakes = vec![stake; sample.target.len()];
                }
                sample
            })
            .collect()
    }

    fn is_numeric(&self) -> bool {
        self.task.spec.activation == Activation::Identity
    }

    /// Of what the labels in the exams weigh, the share that the networks get wrong.
    fn faults(&self, networks: &[WeightArtifact], exams: &[Vec<usize>]) -> f32 {
        let is_choice = is_choice(self.raw);
        let (mut faults, mut all) = (0.0, 0.0);
        for (network, exam) in networks.iter().zip(exams) {
            for &i in exam {
                let logits = logits(network, &self.encoded[i]);
                let fault = if self.is_numeric() {
                    let target = &self.encoded[i].target;
                    let off = logits.iter().zip(target).map(|(a, b)| (a - b).abs());
                    off.sum::<f32>() / (2 * target.len()) as f32
                } else {
                    let answer = answer(&self.task.spec, &logits, None);
                    f32::from(u8::from(is_wrong(is_choice, &answer, &self.raw[i].target)))
                };
                faults += self.base[i] * fault;
                all += self.base[i];
            }
        }
        faults / all
    }
}

/// How much more than an opinion this label counts. The second half of the choice says whether that goes
/// for a judge, too.
fn factor_of(sample: &RawSample, (factor, trusts_judge): (f32, bool)) -> f32 {
    let is_trusted = trusts_judge && sample.source == Source::Judge;
    if sample.source.is_fact() || is_trusted {
        factor
    } else {
        1.0
    }
}

/// How much each label counts among its own kind. Those of a metric come in any unit, so they are made
/// to weigh 1 on average.
pub(super) fn base_weights(samples: &[RawSample]) -> Vec<f32> {
    let is_measured = |one: &&RawSample| one.source == Source::Metric;
    let mut measured: Vec<_> = (samples.iter().filter(is_measured))
        .map(|one| one.weight)
        .collect();
    measured.sort_by(f32::total_cmp);
    let median = measured.get(measured.len() / 2).copied().unwrap_or(1.0);
    let capped = |weight: f32| weight.min(MOST * median) / median;
    let mean = measured.iter().map(|one| capped(*one)).sum::<f32>() / measured.len() as f32;
    (samples.iter())
        .map(|one| match one.source {
            Source::Metric => capped(one.weight) / mean,
            _ => one.weight,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{BoundProver, LocalEvalRunner, SimpleMlpTrainer};
    use crate::domain::{InputSampler, LabelSet, SAMPLE_SPEC as SPEC};
    use crate::services::{BuildConfig, Builder, Built};
    use nemalite::domain::RawCase;

    fn build(labels: &LabelSet) -> Built {
        let case = |load: f32, expected: f32| RawCase {
            input: vec![load, 0.0],
            expected: vec![expected],
        };
        let task = Task::new(SPEC, [case(9.5, 1.0), case(0.5, 0.0)], []).unwrap();
        Builder {
            trainer: &SimpleMlpTrainer::default(),
            evaluator: &LocalEvalRunner::default(),
            prover: &BoundProver::default(),
            config: BuildConfig::default(),
        }
        .build_watched(&task, labels, &mut |_| {})
        .unwrap()
    }

    /// Machines that are overloaded above `limit`, unless they are idle.
    fn learn(labels: &mut LabelSet, seed: u64, count: usize, limit: f32, source: Source) {
        for input in InputSampler::seeded(seed).random(&SPEC, count) {
            let overloaded = input[0] > limit && input[1] < 0.5;
            let target = [f32::from(u8::from(overloaded))];
            labels.insert(RawSample::new(input, target).by(source));
        }
    }

    /// Share of machines that aren't idle for which the answer changes at another load.
    fn wrong(weights: &WeightArtifact, limit: f32) -> f32 {
        let wrong = (0..1000).filter(|step| {
            let load = *step as f32 / 100.0;
            let sample = RawSample::new([load, 0.0], [0.0]).encode(&SPEC).unwrap();
            (logits(weights, &sample)[0] > 0.0) != (load > limit)
        });
        wrong.count() as f32 / 1000.0
    }

    #[test]
    fn a_few_facts_win_against_many_outdated_labels() {
        let mut labels = LabelSet::default();
        learn(&mut labels, 1, 1000, 6.0, Source::Unsaid);
        assert_eq!(build(&labels).attention, None);

        let mut both = labels.clone();
        learn(&mut both, 2, 60, 4.0, Source::Unsaid);
        let outvoted = wrong(&build(&both).weights, 4.0);

        learn(&mut labels, 2, 60, 4.0, Source::Feedback);
        let built = build(&labels);
        let attention = built.attention.unwrap();
        assert!(attention.factor > 1.0 && attention.after < attention.before);
        let heard = wrong(&built.weights, 4.0);
        assert!(outvoted > 0.15 && heard < 0.08, "{outvoted} and {heard}");
        let text = attention.to_string();
        assert!(text.starts_with("60 labels are facts and count "), "{text}");
    }

    #[test]
    fn a_judge_who_agrees_with_people_counts_as_much() {
        for (limit, trusted) in [(4.0, 300), (6.0, 0)] {
            let mut labels = LabelSet::default();
            learn(&mut labels, 1, 1000, 6.0, Source::Unsaid);
            learn(&mut labels, 2, 40, 4.0, Source::Person);
            learn(&mut labels, 3, 300, limit, Source::Judge);
            let built = build(&labels);
            let attention = built.attention.unwrap();
            assert_eq!(attention.trusted, trusted, "{attention}");
            assert_eq!(attention.to_string().contains("by a judge"), trusted > 0);
        }
    }

    #[test]
    fn facts_that_agree_do_not_count_more() {
        let mut labels = LabelSet::default();
        learn(&mut labels, 1, 1000, 6.0, Source::Unsaid);
        learn(&mut labels, 2, 60, 6.0, Source::Person);
        let built = build(&labels);
        assert_eq!(built.attention.unwrap().factor, 1.0);
        assert!(wrong(&built.weights, 6.0) < 0.02);
    }

    #[test]
    fn expensive_outcomes_matter_more_but_only_up_to_a_point() {
        let label = |weight| RawSample {
            weight,
            ..RawSample::new([1.0, 0.0], [1.0]).by(Source::Metric)
        };
        let weights = base_weights(&[label(10.0), label(30.0), RawSample::new([], [])]);
        assert_eq!(weights, [0.5, 1.5, 1.0]);

        let mut samples = vec![label(1.0); 999];
        samples.push(label(1e9));
        let weights = base_weights(&samples);
        // Without a limit it would be all that counts.
        assert!((weights[999] / weights[0] - MOST).abs() < 1e-3);
    }
}
