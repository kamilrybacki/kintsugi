use std::collections::BTreeSet;
use std::fmt;

use nemalite::WeightArtifact;
use nemalite::domain::Activation;

use super::balancing::{answer, is_choice, is_wrong, logits};
use super::growing::{GrowthConfig, Split};
use crate::domain::{EncodedSample, Origins, RawSample, Rng, Source, Stake, Task, losses};
use crate::ports::TrainError;

/// How many times as much as any other label a fact may count.
const FACTORS: [f32; 4] = [1.0, 4.0, 16.0, 64.0];
/// Most that a label of a metric may count next to an ordinary one. A single expensive outcome
/// shouldn't decide about everything.
const MOST: f32 = 20.0;
/// Standard errors that a network may be behind after the first half of an exam.
const HOPELESS: f32 = 0.25;
/// Most that a single fact may say against a network. Otherwise one that is certain and wrong about an
/// oddity would lose, however good it is.
pub(super) const WORST: f32 = 3.0;
/// Fewer facts can't stand on their own.
#[cfg(feature = "online-tuning")]
const ENOUGH_ALONE: usize = 30;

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

/// One way to weigh the labels.
#[derive(Clone, Copy, Debug)]
struct Choice {
    factor: f32,
    /// Whether that goes for a judge, too.
    trusts_judge: bool,
    /// Whether all others are left out.
    is_alone: bool,
}

impl Choice {
    const EQUAL: Self = Self {
        factor: 1.0,
        trusts_judge: false,
        is_alone: false,
    };

    /// How much more than an opinion this label counts.
    fn factor_of(self, sample: &RawSample) -> f32 {
        let is_judged = sample.source == Source::Judge;
        match sample.source.is_fact() || (self.trusts_judge && is_judged) {
            true => self.factor,
            false if self.is_alone => 0.0,
            false => 1.0,
        }
    }
}

impl Attention {
    fn choice(&self) -> Choice {
        Choice {
            factor: self.factor,
            trusts_judge: self.trusted > 0,
            is_alone: false,
        }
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

/// What a network makes of a fact that it hasn't seen.
#[derive(Clone, Copy, Debug)]
pub(super) struct Grade {
    /// Position among all labels.
    label: usize,
    fault: f32,
    /// Also says how close it was. There are few facts, and many networks get the same number of them right.
    loss: f32,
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
        let Some(exams) = self.exams(config, seed) else {
            return Ok(None);
        };
        let before = self.grade_opinions(&exams, train)?;
        let (choice, grades) = self.best(&exams, train)?;
        let judged = self.raw.iter().filter(|one| one.source == Source::Judge);
        Ok(Some(Attention {
            facts: self.facts.len(),
            opinions: self.raw.len() - self.facts.len(),
            factor: choice.factor,
            trusted: if choice.trusts_judge {
                judged.count()
            } else {
                0
            },
            before,
            after: self.share(&grades, |one| one.fault),
            is_numeric: self.is_numeric(),
        }))
    }

    /// Which labels networks are measurably better off without, however much facts count: all opinions, or
    /// all but those of the judge. `None` if they are of use, or if nobody can tell.
    ///
    /// Only for facts that are a fair sample. If people only talk about mistakes, nobody can see from them
    /// what the opinions are still right about.
    #[cfg(feature = "online-tuning")]
    pub(super) fn outdated(
        &self,
        config: &GrowthConfig,
        seed: u64,
        train: &mut Train<'_>,
    ) -> Result<Option<Vec<bool>>, TrainError> {
        let exams = (self.exams(config, seed)).filter(|_| self.facts.len() >= ENOUGH_ALONE);
        let Some(exams) = exams else { return Ok(None) };
        let (_, together) = self.best(&exams, train)?;
        let mut lowest = self.share(&together, |one| one.loss);
        let mut choice = None;
        let has_judge = self.raw.iter().any(|one| one.source == Source::Judge);
        for trusts_judge in [false, true].into_iter().take(1 + usize::from(has_judge)) {
            let alone = Choice {
                trusts_judge,
                is_alone: true,
                ..Choice::EQUAL
            };
            let grades = self.grade(alone, &exams, train)?;
            let (gain, error) = self.gap(&together, &grades);
            let loss = self.share(&grades, |one| one.loss);
            // By more than a standard error, so that it takes more than luck.
            if gain > error && loss < lowest {
                lowest = loss;
                choice = Some(alone);
            }
        }
        let is_outdated = |choice: Choice| {
            let factors = self.raw.iter().map(|one| choice.factor_of(one));
            factors.map(|factor| factor == 0.0).collect()
        };
        Ok(choice.map(is_outdated))
    }

    /// The same way to weigh, for these labels.
    pub(super) fn renewed(&self, attention: Attention) -> Attention {
        Attention {
            facts: self.facts.len(),
            opinions: self.raw.len() - self.facts.len(),
            ..attention
        }
    }

    pub(super) fn facts(&self) -> usize {
        self.facts.len()
    }

    /// How two networks do that have each learned from one half of the facts and are asked about the other
    /// one. All other labels are for both. `None` if the first one is so much worse than that of its rival that
    /// the second one has little hope to make up for it.
    pub(super) fn halves(
        &self,
        attention: Option<&Attention>,
        rival: Option<&[Grade]>,
        train: &mut Train<'_>,
    ) -> Result<Option<Vec<Grade>>, TrainError> {
        let [first, second] = self.half_and_half();
        let choice = attention.map_or(Choice::EQUAL, Attention::choice);
        let mut grades = self.grade(choice, &[first], train)?;
        if let Some(rival) = rival {
            let (gain, error) = self.gap(&rival[..grades.len()], &grades);
            if gain < -HOPELESS * error {
                return Ok(None);
            }
        }
        grades.extend(self.grade(choice, &[second], train)?);
        Ok(Some(grades))
    }

    /// The facts in two halves. No origin is in both of them, if there is more than one.
    fn half_and_half(&self) -> [Vec<usize>; 2] {
        let count = self.facts.len();
        let origins = Origins::from_ids(self.facts.iter().map(|&i| self.encoded[i].origin));
        let mut halves = in_halves(count);
        if let Some(hands) = origins.deal(2, &mut Rng::seeded(count as u64)) {
            hands[0].iter().for_each(|&fact| halves[fact] = false);
            hands[1].iter().for_each(|&fact| halves[fact] = true);
        }
        [false, true].map(|which| {
            let own = self.facts.iter().zip(&halves);
            own.filter(|(_, half)| **half == which)
                .map(|(&fact, _)| fact)
                .collect()
        })
    }

    /// Groups of facts to grade networks on that haven't seen them, as positions among all labels. `None`
    /// if there are too few, or nothing else.
    fn exams(&self, config: &GrowthConfig, seed: u64) -> Option<Vec<Vec<usize>>> {
        let origins = Origins::from_ids(self.facts.iter().map(|&i| self.encoded[i].origin));
        let split = Split::new(self.facts.len(), &origins, config, &mut Rng::seeded(seed));
        let split = split.filter(|_| self.facts.len() < self.raw.len())?;
        let exams = split.exams().into_iter();
        Some(
            exams
                .map(|exam| exam.into_iter().map(|i| self.facts[i]).collect())
                .collect(),
        )
    }

    /// The choice after which networks know most about facts that they haven't seen, and how they do then.
    ///
    /// Also if others are nearly as good. To listen to facts too much costs a little where the opinions are
    /// right, and to listen too little costs a lot where they aren't.
    fn best(
        &self,
        exams: &[Vec<usize>],
        train: &mut Train<'_>,
    ) -> Result<(Choice, Vec<Grade>), TrainError> {
        let mut best: Option<(Choice, Vec<_>, f32)> = None;
        // First without trust in the judge, so that it has to earn that.
        let has_judge = self.raw.iter().any(|one| one.source == Source::Judge);
        for trusts_judge in [false, true].into_iter().take(1 + usize::from(has_judge)) {
            let mut before = f32::INFINITY;
            for &factor in &FACTORS[usize::from(trusts_judge)..] {
                let choice = Choice {
                    factor,
                    trusts_judge,
                    is_alone: false,
                };
                let grades = self.grade(choice, exams, train)?;
                let loss = self.share(&grades, |one| one.loss);
                if best.as_ref().is_none_or(|(_, _, lowest)| loss < *lowest) {
                    best = Some((choice, grades, loss));
                }
                if loss >= before {
                    // From here on it only gets worse.
                    break;
                }
                before = loss;
            }
        }
        let (choice, grades, _) = best.expect("there is a first choice");
        Ok((choice, grades))
    }

    pub(super) fn wrong(&self, grades: &[Grade]) -> f32 {
        self.share(grades, |one| one.fault)
    }

    pub(super) fn loss(&self, grades: &[Grade]) -> f32 {
        self.share(grades, |one| one.loss)
    }

    /// How much more the first networks lose on average than the second ones, and the standard error of that.
    pub(super) fn gap(&self, first: &[Grade], second: &[Grade]) -> (f32, f32) {
        let gaps = first.iter().zip(second);
        let gaps: Vec<_> = (gaps.map(|(a, b)| self.base[a.label] * (a.loss - b.loss))).collect();
        let count = gaps.len() as f32;
        let mean = gaps.iter().sum::<f32>() / count;
        let squares = gaps.iter().map(|gap| (gap - mean) * (gap - mean));
        (mean, (squares.sum::<f32>() / (count - 1.0) / count).sqrt())
    }

    /// How networks do in each exam that have learned from everything else.
    fn grade(
        &self,
        choice: Choice,
        exams: &[Vec<usize>],
        train: &mut Train<'_>,
    ) -> Result<Vec<Grade>, TrainError> {
        let mut networks = Vec::new();
        for exam in exams {
            networks.push(train(&self.lessons(choice, &self.is_lesson(exam)))?);
        }
        Ok(self.grades(&networks, exams))
    }

    /// The share of the facts in all exams that networks get wrong which have only learned the opinions.
    fn grade_opinions(
        &self,
        exams: &[Vec<usize>],
        train: &mut Train<'_>,
    ) -> Result<f32, TrainError> {
        let opinions = |exam: &[usize]| -> Vec<bool> {
            let is_lesson = self.is_lesson(exam).into_iter().zip(self.raw);
            is_lesson
                .map(|(is_lesson, one)| is_lesson && !one.source.is_fact())
                .collect()
        };
        let all: Vec<_> = self.raw.iter().map(|one| !one.source.is_fact()).collect();
        let grades = if exams.iter().all(|exam| opinions(exam) == all) {
            // Then one network can sit all of them.
            let network = train(&self.lessons(Choice::EQUAL, &all))?;
            self.grades(&[network], &[exams.concat()])
        } else {
            let mut networks = Vec::new();
            for exam in exams {
                let own = opinions(exam);
                let own = if own.contains(&true) { &own } else { &all };
                networks.push(train(&self.lessons(Choice::EQUAL, own))?);
            }
            self.grades(&networks, exams)
        };
        Ok(self.share(&grades, |one| one.fault))
    }

    /// What somebody may learn from who sits this exam: nothing that is in it, and no opinion from an origin that is
    /// in it.
    fn is_lesson(&self, exam: &[usize]) -> Vec<bool> {
        let mut is_lesson = vec![true; self.raw.len()];
        exam.iter().for_each(|&i| is_lesson[i] = false);
        let origin = |i: usize| Some(self.encoded[i].origin).filter(|&origin| origin != 0);
        let own: BTreeSet<_> = exam.iter().filter_map(|&i| origin(i)).collect();
        let is_own = |i: usize| origin(i).is_some_and(|origin| own.contains(&origin));
        // If all facts are from one origin, nobody can be kept apart from it.
        let is_apart = !(self.facts.iter()).any(|&i| is_lesson[i] && is_own(i));
        if is_apart {
            (0..is_lesson.len()).for_each(|i| is_lesson[i] &= !is_own(i));
        }
        is_lesson
    }

    /// How much each label has to say in a goal. Nothing if it's the same for all.
    pub(super) fn say(&self, attention: Option<&Attention>) -> Vec<f32> {
        match attention {
            Some(attention) if attention.factor > 1.0 => (self.raw.iter())
                .map(|one| attention.choice().factor_of(one))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// All labels with how much they count. Without facts and weights they stay as they are, down to
    /// the last bit of what is learned from them.
    pub(super) fn weighed(&self, attention: Option<&Attention>) -> Vec<EncodedSample> {
        let choice = attention.map_or(Choice::EQUAL, Attention::choice);
        self.lessons(choice, &vec![true; self.raw.len()])
    }

    fn lessons(&self, choice: Choice, is_lesson: &[bool]) -> Vec<EncodedSample> {
        let weight = |i: usize| self.base[i] * choice.factor_of(&self.raw[i]);
        let chosen = || (0..self.raw.len()).filter(|&i| is_lesson[i] && weight(i) > 0.0);
        let mean = chosen().map(weight).sum::<f32>() / chosen().count().max(1) as f32;
        let is_even = chosen().all(|i| weight(i) == 1.0);
        chosen()
            .map(|i| {
                if is_even {
                    self.encoded[i].clone()
                } else {
                    with_weight(&self.encoded[i], weight(i) / mean)
                }
            })
            .collect()
    }

    fn is_numeric(&self) -> bool {
        self.task.spec.activation == Activation::Identity
    }

    /// How each network does in its exam.
    fn grades(&self, networks: &[WeightArtifact], exams: &[Vec<usize>]) -> Vec<Grade> {
        let is_choice = is_choice(&self.task.spec, self.raw);
        let all = networks.iter().zip(exams);
        all.flat_map(|(network, exam)| {
            exam.iter().map(move |&label| {
                let (encoded, raw) = (&self.encoded[label], &self.raw[label]);
                Grade {
                    label,
                    fault: fault(self.task, is_choice, network, encoded, raw),
                    loss: losses(network, std::slice::from_ref(encoded))[0].min(WORST),
                }
            })
        })
        .collect()
    }

    /// The average, going by how much each label counts among its own kind.
    fn share(&self, grades: &[Grade], what: fn(&Grade) -> f32) -> f32 {
        let sum = grades.iter().map(|one| self.base[one.label] * what(one));
        sum.sum::<f32>() / grades.iter().map(|one| self.base[one.label]).sum::<f32>()
    }
}

/// 1 if the network gets a label wrong and 0 if not. For numbers, how far it's off, as a share of the
/// range.
pub(super) fn fault(
    task: &Task,
    is_choice: bool,
    network: &WeightArtifact,
    encoded: &EncodedSample,
    raw: &RawSample,
) -> f32 {
    let logits = logits(network, encoded);
    if task.spec.activation == Activation::Identity {
        let off = (logits.iter().zip(&encoded.target)).map(|(a, b)| (a - b).abs());
        return off.sum::<f32>() / (2 * encoded.target.len()) as f32;
    }
    let answer = answer(&task.spec, &logits, None);
    f32::from(u8::from(is_wrong(is_choice, &answer, &raw.target)))
}

/// The same sample, but it counts this many times.
pub(super) fn with_weight(sample: &EncodedSample, weight: f32) -> EncodedSample {
    let stake = Stake { weight, lean: 0.0 };
    EncodedSample {
        stakes: vec![stake; sample.target.len()],
        ..sample.clone()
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

/// Puts everybody in one of two halves, by chance. Every other one would be easier, but facts can come in
/// turns, and then one half would never have heard of what the other one is asked about.
pub(super) fn in_halves(count: usize) -> Vec<bool> {
    let mut halves: Vec<_> = (0..count).map(|i| i % 2 == 1).collect();
    Rng::seeded(count as u64).shuffle(&mut halves);
    halves
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{BoundProver, LocalEvalRunner, SimpleMlpTrainer};
    use crate::domain::{InputSampler, LabelSet, SAMPLE_SPEC as SPEC};
    #[cfg(feature = "online-tuning")]
    use crate::services::Habits;
    use crate::services::{BuildConfig, Builder, Built};
    use nemalite::domain::RawCase;

    fn task() -> Task {
        let case = |load: f32, expected: f32| RawCase {
            input: vec![load, 0.0],
            expected: vec![expected],
        };
        Task::new(SPEC, [case(9.5, 1.0), case(0.5, 0.0)], []).unwrap()
    }

    fn build(labels: &LabelSet) -> Built {
        Builder {
            trainer: &SimpleMlpTrainer::default(),
            evaluator: &LocalEvalRunner::default(),
            prover: &BoundProver::default(),
            config: BuildConfig::default(),
        }
        .build_watched(&task(), labels, &mut |_| {})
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

    /// What everybody may learn from who sits an exam: the origins, and those of the exam. Nobody learns anything here.
    #[test]
    fn nobody_is_graded_on_an_origin_that_they_have_heard_of() {
        let sample = |i: usize, source: Source, origin: &str| {
            RawSample::new([i as f32 / 100.0, 0.0], [f32::from(u8::from(i > 50))])
                .by(source)
                .of(origin)
        };
        // Ten customers have facts, five of them have opinions as well, and some opinions are from nowhere.
        let facts = (0..60).map(|i| sample(i, Source::Metric, &format!("customer {}", i % 10)));
        let opinions = (60..90).map(|i| sample(i, Source::Judge, &format!("customer {}", i % 5)));
        let others = (90..100).map(|i| sample(i, Source::Judge, ""));
        let raw: Vec<_> = facts.chain(opinions).chain(others).collect();
        let encoded: Vec<_> = raw.iter().map(|one| one.encode(&SPEC).unwrap()).collect();
        let task = task();
        let weigher = Weigher::new(&task, &raw, &encoded);
        let exams = weigher.exams(&GrowthConfig::default(), 1).unwrap();
        assert!(exams.len() > 1);
        let origins = |labels: &[usize]| -> BTreeSet<u64> {
            labels.iter().map(|&i| encoded[i].origin).collect()
        };

        let network = || WeightArtifact::zeroed(&SPEC);
        let mut lessons: Vec<Vec<EncodedSample>> = Vec::new();
        let mut watch = |own: &[EncodedSample]| {
            lessons.push(own.to_vec());
            Ok(network())
        };
        weigher.grade(Choice::EQUAL, &exams, &mut watch).unwrap();
        weigher.grade_opinions(&exams, &mut watch).unwrap();
        let halves = weigher.half_and_half();
        assert_eq!(halves[0].len() + halves[1].len(), 60);
        assert!(origins(&halves[0]).is_disjoint(&origins(&halves[1])));
        weigher.halves(None, None, &mut watch).unwrap();
        let asked = exams.iter().chain(&exams).chain(&halves);
        assert_eq!(lessons.len(), 2 * exams.len() + 2);
        for (own, exam) in lessons.iter().zip(asked) {
            assert!(own.len() >= 10);
            let heard: BTreeSet<_> = own.iter().map(|one| one.origin).collect();
            assert!(heard.contains(&0) && heard.is_disjoint(&origins(exam)));
        }
    }

    /// Without any other origin, exams are as they would be if nobody had said where the labels are from.
    #[test]
    fn a_single_origin_is_kept_apart_from_nobody() {
        let raw: Vec<_> = (0..60)
            .map(|i| {
                let source = if i < 40 {
                    Source::Metric
                } else {
                    Source::Judge
                };
                let label = RawSample::new([i as f32 / 10.0, 0.0], [f32::from(u8::from(i > 30))]);
                label.by(source).of("shop")
            })
            .collect();
        let encoded: Vec<_> = raw.iter().map(|one| one.encode(&SPEC).unwrap()).collect();
        let task = task();
        let weigher = Weigher::new(&task, &raw, &encoded);
        let exams = weigher.exams(&GrowthConfig::default(), 1).unwrap();
        for exam in &exams {
            let lessons = weigher.is_lesson(exam);
            assert_eq!(lessons.iter().filter(|is| **is).count(), 60 - exam.len());
        }
        let mut networks = 0;
        let mut count = |own: &[EncodedSample]| {
            assert_eq!(own.len(), 20);
            networks += 1;
            Ok(WeightArtifact::zeroed(&SPEC))
        };
        weigher.grade_opinions(&exams, &mut count).unwrap();
        assert_eq!(networks, 1);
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
    #[cfg(feature = "online-tuning")]
    fn opinions_are_outdated_only_if_facts_do_better_without_them() {
        let outdated = |limit: f32, facts: usize, judge: Option<f32>| {
            let mut labels = LabelSet::default();
            learn(&mut labels, 1, 5000, 6.0, Source::Unsaid);
            learn(&mut labels, 2, facts, limit, Source::Feedback);
            if let Some(judge) = judge {
                learn(&mut labels, 3, 100, judge, Source::Judge);
            }
            let task = task();
            let builder = Builder {
                trainer: &SimpleMlpTrainer::default(),
                evaluator: &LocalEvalRunner::default(),
                prover: &BoundProver::default(),
                config: BuildConfig::default(),
            };
            let raw: Vec<_> = labels.samples().cloned().collect();
            let encoded: Vec<_> = raw.iter().map(|one| one.encode(&SPEC).unwrap()).collect();
            let weigher = Weigher::new(&task, &raw, &encoded);
            let outdated = weigher.outdated(&builder.config.growth, 1, &mut |lessons| {
                builder.try_out(&task, lessons, Habits::first(&SPEC), 1)
            });
            outdated.unwrap().map(|outdated| {
                let gone = raw.iter().zip(outdated).filter(|(_, gone)| *gone);
                gone.map(|(one, _)| one.clone()).collect::<LabelSet>()
            })
        };
        assert_eq!(outdated(6.0, 60, None), None);
        assert_eq!(outdated(2.0, 25, None), None);
        let gone = outdated(2.0, 60, None).unwrap().sources();
        assert!(matches!(gone[..], [(Source::Unsaid, 4_900..)]), "{gone:?}");
        let gone = outdated(2.0, 60, Some(6.0)).unwrap();
        assert_eq!(gone.sources().len(), 2);
    }

    #[test]
    fn facts_that_agree_change_little() {
        let mut labels = LabelSet::default();
        learn(&mut labels, 1, 1000, 6.0, Source::Unsaid);
        learn(&mut labels, 2, 60, 6.0, Source::Person);
        let built = build(&labels);
        let attention = built.attention.unwrap();
        // How much they count is all the same then.
        assert!(attention.after < 0.03, "{attention}");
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
