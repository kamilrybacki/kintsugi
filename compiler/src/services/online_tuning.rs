use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nemalite::domain::{Hidden, RawCase};
use nemalite::feedback::{Report, Verdict as Outcome};
use nemalite::tuning::{BoxError, Checkpoint, FreezeError, Learner, TuningBackend, TuningTask};
use nemalite::{SpecHash, WeightArtifact};
use pollster::block_on;

use super::balancing::{is_choice, standing};
use super::building::{BuildConfig, BuildError, Builder, Built, Experience};
use super::examining::examine;
use super::forgetting::{Memory, remember};
use super::learning::Habits;
use super::live_growth::LiveGrowth;
use super::settling::{pool, settle};
use super::weighing::{Attention, Weigher, base_weights, fault};
use crate::domain::{
    Current, EvalSuite, History, LabelSet, Progress, RawSample, ReplayBuffer, Rng, Source, Task,
    TrainingSession, label_of,
};
use crate::ports::{
    ArtifactStore, EvalRunner, LawProver, ModelTrainer, Provenance, TeacherProvider, Verdict,
};

/// Live inputs that count for the agreement with the teacher.
const RECENT: usize = 500;
/// Most live inputs two sets of weights are compared on.
const MAX_HELD_OUT: usize = 500;
/// So many more mistakes than expected, in standard deviations, are no bad luck any more.
const SURPRISING: f32 = 2.0;
/// It waits for this many times as much news if all of it was as it said.
const PATIENCE: usize = 3;
/// Fewer new facts are no reason to be surprised.
const FEWEST_SURPRISES: f32 = 5.0;

/// How much shadow mode remembers, what it writes down, and when it freezes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnlineTuningConfig {
    /// Labelled live inputs the network keeps training on between freezes.
    pub replay_capacity: usize,
    /// Write live inputs and their labels to `.nemalite/labels/` when freezing, so that anyone can
    /// review them and reproduce the weights.
    ///
    /// Off by default: live inputs may contain things that do not belong into a repository.
    pub record_labels: bool,
    /// Live labels to remember for freezing. The oldest ones are forgotten first. Labels from
    /// `.nemalite/labels/` don't count and are never forgotten.
    ///
    /// More labels take more memory and make freezing slower.
    pub label_capacity: usize,
    /// Try to freeze whenever this many new labels have come in, starting with the first ones.
    ///
    /// New weights replace the old ones only if they pass every eval case, keep every law and agree
    /// with the teacher more often on the newest labels, which they were not trained on. From then on they
    /// answer calls of the plain function.
    ///
    /// What the program was told about its decisions is learned from right away. It also tries sooner if
    /// there are more mistakes than expected. If it is told about most decisions, it leaves out what no longer
    /// holds: what it was told long ago, or what the teacher said, if networks get more of the newest right
    /// without that. It never does with `record_labels`.
    pub freeze_every: Option<usize>,
    /// Wait until so many percent of all labels are new, if that is more than `freeze_every`. A function
    /// that knows little learns fast that way, and one that knows a lot doesn't keep the machine busy.
    pub freeze_after_growth: usize,
    /// Write down what becomes of decisions, and go on from there after a restart. As many as
    /// `label_capacity` are kept, in `.nemalite/decisions/`, which Git ignores. They contain live inputs. Older
    /// ones are thrown away now and then, before there are three times as many.
    pub remember_decisions: bool,
    /// Percent of the questions that the teacher has to answer like people do before anybody listens to
    /// it as a judge of decisions that nobody else has said anything about. 101 for no judge at all.
    ///
    /// The questions are the eval cases, and later also what the program was told about decisions.
    pub judge_passes_at: usize,
    /// Write scores to `.nemalite/live/` for `cargo nemalite watch`. They don't contain any inputs.
    pub record_progress: bool,
    pub build: BuildConfig,
}

impl Default for OnlineTuningConfig {
    fn default() -> Self {
        Self {
            replay_capacity: 4096,
            record_labels: false,
            label_capacity: 20_000,
            freeze_every: None,
            freeze_after_growth: 0,
            remember_decisions: false,
            judge_passes_at: 80,
            record_progress: false,
            build: BuildConfig::default(),
        }
    }
}

impl OnlineTuningConfig {
    /// For a program that learns wherever it runs: it remembers what it was told, and swaps in better
    /// weights by itself, often at first and more rarely the more it knows.
    pub fn self_learning() -> Self {
        Self {
            freeze_every: Some(10),
            freeze_after_growth: 5,
            remember_decisions: true,
            ..Self::default()
        }
    }
}

/// Does the learning for `nemalite`'s shadow mode.
///
/// The network that answers live inputs trains a little with every batch. With `hidden = auto` it
/// also grows, see [`LiveGrowth`]. What gets frozen is trained separately, from all labels at once, so
/// it does not depend on timing.
///
/// Decisions that somebody has said something about need no teacher. Of the others, the teacher is
/// the judge.
#[derive(Clone, Debug)]
pub struct OnlineTuningService<T, M, E, P, S> {
    shared: Arc<Shared<T, M, E, P, S>>,
}

#[derive(Debug)]
struct Shared<T, M, E, P, S> {
    teacher: T,
    trainer: M,
    evaluator: E,
    prover: P,
    store: S,
    config: OnlineTuningConfig,
    /// Labels to freeze from, by function.
    history: Mutex<HashMap<SpecHash, History>>,
}

impl<T, M, E, P, S> OnlineTuningService<T, M, E, P, S> {
    pub fn new(
        teacher: T,
        trainer: M,
        evaluator: E,
        prover: P,
        store: S,
        config: OnlineTuningConfig,
    ) -> Self {
        Self {
            shared: Arc::new(Shared {
                teacher,
                trainer,
                evaluator,
                prover,
                store,
                config,
                history: Mutex::default(),
            }),
        }
    }
}

impl<T, M, E, P, S> Shared<T, M, E, P, S> {
    fn history(&self) -> MutexGuard<'_, HashMap<SpecHash, History>> {
        self.history.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<T, M: ModelTrainer, E: EvalRunner, P: LawProver, S: ArtifactStore> Shared<T, M, E, P, S> {
    fn builder(&self) -> Builder<'_, M, E, P> {
        Builder {
            trainer: &self.trainer,
            evaluator: &self.evaluator,
            prover: &self.prover,
            config: self.config.build,
        }
    }

    fn build(
        &self,
        known: Experience<'_>,
        task: &Task,
        labels: &LabelSet,
    ) -> Result<Built, FreezeError> {
        let built = self.builder().build_with(known, task, labels, &mut |_| {});
        built.map_err(|error| match error {
            BuildError::NotReady(shortcomings) => FreezeError::NotReady {
                failed_cases: shortcomings.report.failures.len(),
                cases: shortcomings.report.cases,
                unproven_laws: shortcomings.unproven_laws,
                unmet_goals: shortcomings.unmet_goals,
            },
            other => FreezeError::Failed(other.into()),
        })
    }

    /// Stores weights that were built from exactly these labels.
    fn keep(&self, task: &Task, built: &Built, labels: &LabelSet) -> Result<(), BoxError> {
        if self.config.record_labels {
            self.store.save_labels(&task.spec, labels)?;
        }
        let provenance = Provenance {
            labels: labels.len(),
            eval_cases: task.suite.cases().len(),
            laws: task.laws().len(),
        };
        self.store.save(&task.spec, &built.weights, provenance)?;
        self.store.note_goals(&task.spec, &built.goals)?;
        Ok(())
    }

    /// The weights frozen last, unless they fall short of the eval suite and laws of today.
    fn sound_weights(&self, task: &Task) -> Result<Option<WeightArtifact>, BoxError> {
        let spec = &task.spec;
        Ok(self.store.load(spec)?.filter(|weights| {
            let report = self.evaluator.evaluate(spec, weights, &task.suite);
            let mut laws = task.laws().iter();
            report.is_perfect()
                && laws.all(|(law, region)| {
                    self.prover.prove(spec, weights, law, region) == Verdict::Proven
                })
        }))
    }

    /// Share of `samples` these weights answer like the teacher, as corrected by the laws. Those of a
    /// metric count as much as they matter.
    fn agreement(
        &self,
        task: &Task,
        weights: &WeightArtifact,
        samples: &[RawSample],
    ) -> Result<f32, BoxError> {
        let (mut right, mut all) = (0.0, 0.0);
        for (sample, weight) in samples.iter().zip(base_weights(samples)) {
            let sample = task.overrule(sample);
            let case = RawCase {
                input: sample.input,
                expected: sample.target,
            };
            let suite = EvalSuite::new(&task.spec, [case])?;
            let report = self.evaluator.evaluate(&task.spec, weights, &suite);
            all += weight;
            right += if report.is_perfect() { weight } else { 0.0 };
        }
        Ok(right / all)
    }

    /// What the scores of all decisions say, one label for each, oldest first. Also those that no longer
    /// hold.
    fn settled(&self, task: &Task) -> Result<Vec<RawSample>, BoxError> {
        let scores = (self.history().get(&task.spec.hash)).map(History::scores);
        let settled = settle(&self.trainer, &task.spec, &scores.unwrap_or_default())?;
        Ok(settled.labels)
    }

    /// Looks for better habits. Facts that were heard more than once are asked about more than once, too.
    fn adapt(
        &self,
        task: &Task,
        labels: &LabelSet,
        facts: &[RawSample],
        attention: Option<Attention>,
        start: Option<Habits>,
    ) -> Result<Habits, BoxError> {
        let heard: LabelSet = facts.iter().cloned().collect();
        let is_other = |one: &&RawSample| !one.source.is_fact() || !heard.contains(&one.input);
        let all = labels.samples().filter(is_other).chain(facts);
        let raw: Vec<_> = all.map(|one| task.overrule(one)).collect();
        let encoded = raw.iter().map(|one| one.encode(&task.spec));
        let encoded = encoded.collect::<Result<Vec<_>, _>>()?;
        let weigher = Weigher::new(task, &raw, &encoded);
        let builder = self.builder();
        let start = start.unwrap_or(Habits::first(&task.spec));
        let seed = builder.seed(&task.spec)?;
        Ok(builder.adapt(task, &weigher, attention.as_ref(), start, seed)?)
    }

    /// The share of these labels that the weights get wrong, going by how much each of them matters.
    fn mistakes(
        &self,
        task: &Task,
        weights: &WeightArtifact,
        labels: &[RawSample],
    ) -> Result<f32, BoxError> {
        let raw: Vec<_> = labels.iter().map(|one| task.overrule(one)).collect();
        let is_choice = is_choice(&task.spec, &raw);
        let (mut wrong, mut all) = (0.0, 0.0);
        for (one, weight) in raw.iter().zip(base_weights(&raw)) {
            let encoded = one.encode(&task.spec)?;
            wrong += weight * fault(task, is_choice, weights, &encoded, one);
            all += weight;
        }
        Ok(wrong / all)
    }

    fn go_by(&self, task: &Task, current: Current) {
        if let Some(history) = self.history().get_mut(&task.spec.hash) {
            history.go_by(current);
        }
    }

    /// Everything that holds, scores included.
    fn labels(&self, task: &Task, settled: &[RawSample]) -> Option<LabelSet> {
        let history = self.history();
        let history = history.get(&task.spec.hash)?;
        let mut labels = history.labels();
        let count = history.current().scores.min(settled.len());
        for label in pool(settled[settled.len() - count..].to_vec()) {
            labels.insert(label);
        }
        Some(labels)
    }

    /// The least that a source has to be trusted so that networks aren't better off without it.
    fn opinions(&self, task: &Task, labels: &LabelSet, habits: Habits) -> Result<Source, BoxError> {
        let raw: Vec<_> = labels.samples().map(|one| task.overrule(one)).collect();
        let encoded = raw.iter().map(|one| one.encode(&task.spec));
        let encoded = encoded.collect::<Result<Vec<_>, _>>()?;
        let builder = self.builder();
        let seed = builder.seed(&task.spec)?;
        let weigher = Weigher::new(task, &raw, &encoded);
        let outdated = weigher.outdated(&self.config.build.growth, seed, &mut |lessons| {
            builder.try_out(task, lessons, habits, seed)
        })?;
        Ok(match outdated {
            None => Source::Unsaid,
            Some(outdated) => {
                let mut left = raw
                    .iter()
                    .zip(outdated)
                    .filter(|(_, is_outdated)| !is_outdated);
                match left.any(|(one, _)| one.source == Source::Judge) {
                    true => Source::Judge,
                    false => Source::Metric,
                }
            }
        })
    }
}

impl<T, M, E, P, S> TuningBackend for OnlineTuningService<T, M, E, P, S>
where
    T: TeacherProvider,
    M: ModelTrainer,
    E: EvalRunner,
    P: LawProver,
    S: ArtifactStore,
{
    /// Continues from frozen weights and recorded labels, if there are any.
    fn start(&self, task: TuningTask) -> Result<(Checkpoint, Box<dyn Learner>), BoxError> {
        let task = Task::new(task.spec, task.eval_suite, task.laws)?.with_goals(task.goals)?;
        let Shared {
            trainer,
            store,
            config,
            ..
        } = &*self.shared;
        let mut rng = Rng::seeded(config.build.seed ^ task.spec.hash.as_raw());
        let weights = match store.load(&task.spec)? {
            Some(weights) => weights,
            None => trainer.initialize(&task.spec, &mut rng),
        };
        let labels = store.load_labels(&task.spec)?;
        let mut replay = ReplayBuffer::new(config.replay_capacity);
        for sample in labels.samples() {
            replay.push(task.overrule(sample).encode(&task.spec)?, sample.source);
        }
        let mut known = labels.len();
        let mut history = History::new(labels, config.label_capacity);
        if config.remember_decisions {
            let mut told = Vec::new();
            for report in store.recall(&task.spec, config.label_capacity)? {
                if let Some(label) = label_of(&report) {
                    history.push(label.clone());
                    told.push(label);
                    known += 1;
                } else if matches!(report.verdict, Outcome::Score(_)) {
                    history.push_score(report);
                    known += 1;
                }
            }
            for (label, is_outranked) in told.iter().zip(history.outranked(&told)) {
                if !is_outranked {
                    replay.push(task.overrule(label).encode(&task.spec)?, label.source);
                }
            }
        }
        self.shared.history().insert(task.spec.hash, history);
        let frozen = match config.freeze_every {
            // They may be newer than the ones this binary was built with.
            Some(_) => self.shared.sound_weights(&task)?,
            None => None,
        };

        // What it was told before it was stopped may be enough for better weights.
        let since_attempt = if frozen.is_none() { known } else { 0 };
        let learner = OnlineLearner {
            shared: Arc::clone(&self.shared),
            growth: match task.spec.hidden {
                Hidden::Grown => Some((LiveGrowth::default(), Rng::seeded(rng.next_u64()))),
                Hidden::Neurons(_) => None,
            },
            habits: None,
            attention: None,
            looked: None,
            task,
            session: TrainingSession::new(weights, rng),
            replay,
            samples: 0,
            recent: VecDeque::new(),
            known,
            since_attempt,
            facts_since_attempt: since_attempt,
            scores_since_attempt: 0,
            in_use: frozen.clone(),
            unseen: since_attempt,
            surprise: Surprise::default(),
            told: Told::default(),
            judge: Judge::default(),
            remembered: 0,
            next_note: 0,
        };
        let checkpoint = Checkpoint {
            frozen,
            ..learner.checkpoint()
        };
        if config.record_progress {
            let progress = progress(&checkpoint, None);
            store.note_progress(&learner.task.spec, &progress, true)?;
        }
        Ok((checkpoint, Box::new(learner)))
    }

    fn freeze(&self, task: &TuningTask) -> Result<WeightArtifact, FreezeError> {
        let task = Task::new(task.spec, task.eval_suite.clone(), task.laws.clone())
            .and_then(|new| new.with_goals(task.goals.clone()))
            .map_err(|error| FreezeError::Failed(error.into()))?;
        let settled = self.shared.settled(&task).map_err(FreezeError::Failed)?;
        let labels = self.shared.labels(&task, &settled);
        let labels = labels.filter(|labels| !labels.is_empty());
        let labels = labels.ok_or(FreezeError::NotStarted)?;
        let built = self.shared.build(Experience::none(), &task, &labels)?;
        let kept = self.shared.keep(&task, &built, &labels);
        kept.map_err(FreezeError::Failed)?;
        Ok(built.weights)
    }
}

struct OnlineLearner<T, M, E, P, S> {
    shared: Arc<Shared<T, M, E, P, S>>,
    task: Task,
    session: TrainingSession,
    /// Lets the network change shape, and what decides how. `None` if its size is fixed.
    growth: Option<(LiveGrowth, Rng)>,
    /// How networks learn best here, and how many facts said so.
    habits: Option<(Habits, usize)>,
    /// How much facts count next to opinions.
    attention: Option<Attention>,
    /// How many facts there were when it last looked for the best way back, and what came of it.
    looked: Option<(usize, Memory)>,
    replay: ReplayBuffer,
    samples: u64,
    /// Whether the network got the latest inputs right before it learned from them.
    recent: VecDeque<bool>,
    /// Labels and scores that it can learn from.
    known: usize,
    /// Labels that came in since it last tried to freeze.
    since_attempt: usize,
    /// Those of them that are facts.
    facts_since_attempt: usize,
    /// Decisions with a score that came in since then.
    scores_since_attempt: usize,
    /// The weights that answer the plain function, if they were frozen while or before this ran.
    in_use: Option<WeightArtifact>,
    /// Facts that they haven't learned from.
    unseen: usize,
    surprise: Surprise,
    told: Told,
    judge: Judge,
    /// Decisions that were written down since old ones were last thrown away.
    remembered: usize,
    /// Number of samples at which to note progress again.
    next_note: u64,
}

/// Notices when the weights in use make more mistakes than they should.
#[derive(Debug, Default)]
struct Surprise {
    /// The share of new facts that they should get wrong, if anybody knows.
    expected: Option<f32>,
    facts: f32,
    wrong: f32,
    /// The same for the ones before: how many facts they were asked about, and how many they got wrong.
    before: (f32, f32),
}

impl Surprise {
    /// Facts that tell how good weights have been lately.
    const LATELY: f32 = 200.0;

    fn note(&mut self, facts: usize, wrong: f32) {
        self.facts += facts as f32;
        self.wrong += wrong;
    }

    fn is_big(&self) -> bool {
        self.facts >= FEWEST_SURPRISES
            && self.expected.is_some_and(|expected| {
                let expected = expected * self.facts;
                self.wrong > expected + SURPRISING * expected.max(1.0).sqrt() + 1.0
            })
    }

    /// Whether there are no more mistakes than usual.
    fn is_over(&self) -> bool {
        self.expected.is_some_and(|expected| {
            let expected = expected * self.facts;
            self.wrong <= expected + expected.max(1.0).sqrt()
        })
    }

    /// New weights start to count again. Networks that were trained for a short time say what to expect of
    /// them, which is too much, so what the ones before have really done counts, too.
    fn renew(&mut self, expected: Option<f32>) {
        let (facts, wrong) = (self.before.0 + self.facts, self.before.1 + self.wrong);
        let share = if facts > Self::LATELY { 0.5 } else { 1.0 };
        let lately = if facts > 0.0 { wrong / facts } else { 1.0 };
        *self = Self {
            expected: expected.map(|expected| expected.min(lately)),
            before: (share * facts, share * wrong),
            ..Self::default()
        };
    }

    /// New weights weren't any better, so that's how it is.
    fn accept(&mut self) {
        let expected = self
            .expected
            .map(|one| one.max(self.wrong / self.facts.max(1.0)));
        self.renew(None);
        self.expected = expected;
    }
}

/// Whether the program has said how each of the latest decisions went.
///
/// If it only talks about mistakes or about alarms, nobody can tell from that what else is still right, so
/// nothing must be forgotten. Somebody who talks about most decisions doesn't leave much out.
#[derive(Debug, Default)]
struct Told(VecDeque<bool>);

impl Told {
    const CAPACITY: usize = 200;

    fn note(&mut self, report: &Report) {
        if self.0.len() == Self::CAPACITY {
            self.0.pop_front();
        }
        self.0.push_back(report.verdict != Outcome::Unknown);
    }

    /// A decision that is kept for later is heard of twice, so half is all.
    fn is_most(&self) -> bool {
        let told = self.0.iter().filter(|told| **told).count();
        told > 0 && 2 * told >= self.0.len()
    }
}

/// What it was told, and what of that still holds.
#[derive(Debug)]
struct Recall {
    /// All facts, from the oldest to the newest.
    facts: Vec<RawSample>,
    /// What the scores say, in the same order.
    settled: Vec<RawSample>,
    memory: Memory,
    /// Whether that is from the last time, because nothing has changed.
    is_calm: bool,
    current: Current,
    /// What the weights in use go by.
    before: Current,
}

/// What is known about the teacher as a judge.
#[derive(Debug, Default)]
struct Judge {
    /// Whether it has passed, once it has been examined.
    is_good: Option<bool>,
    /// Decisions that people have said something about, now and when it was examined.
    told: usize,
    told_then: usize,
}

impl Judge {
    /// Whether it's time for its first exam, or for another one with many more questions.
    fn is_due(&self) -> bool {
        self.is_good.is_none() || self.told > 2 * self.told_then + 10
    }
}

fn progress(checkpoint: &Checkpoint, event: Option<String>) -> Progress {
    Progress {
        samples: checkpoint.samples,
        agreement: checkpoint.agreement,
        eval_loss: checkpoint.eval_loss,
        pass_rate: checkpoint.pass_rate,
        event,
    }
}

impl<T, M, E: EvalRunner, P, S> OnlineLearner<T, M, E, P, S> {
    fn checkpoint(&self) -> Checkpoint {
        let weights = self.session.weights.clone();
        let evaluator = &self.shared.evaluator;
        let report = evaluator.evaluate(&self.task.spec, &weights, &self.task.suite);
        Checkpoint {
            weights,
            eval_loss: report.loss,
            pass_rate: report.pass_rate(),
            agreement: (!self.recent.is_empty()).then(|| {
                let right = self.recent.iter().filter(|&&right| right).count();
                right as f32 / self.recent.len() as f32
            }),
            samples: self.samples,
            frozen: None,
        }
    }
}

impl<T, M: ModelTrainer, E: EvalRunner, P: LawProver, S: ArtifactStore>
    OnlineLearner<T, M, E, P, S>
{
    /// Freezes if that is an improvement. Also says what came of it.
    fn try_to_freeze(&mut self) -> Result<(Option<WeightArtifact>, String), BoxError> {
        let was_told = self.facts_since_attempt + self.scores_since_attempt > 0;
        let recall = if was_told {
            Some(self.look_back()?)
        } else {
            None
        };
        let outcome = match &recall {
            // Whether goals are met is for labels to decide that nobody has learned from.
            Some(recall) if self.facts_since_attempt > 0 && self.task.goals().is_empty() => {
                self.learn_from_all(recall)
            }
            _ => self.learn_from_older(),
        };
        if let Some(recall) = &recall
            && !matches!(outcome, Ok((Some(_), _)))
        {
            // The weights in use still go by what they went by before.
            self.shared.go_by(&self.task, recall.before);
        }
        outcome
    }

    /// Decides what still holds of what it was told.
    fn look_back(&mut self) -> Result<Recall, BoxError> {
        let shared = Arc::clone(&self.shared);
        let task = &self.task;
        let (facts, before) = {
            let history = shared.history();
            let history = &history[&task.spec.hash];
            (history.facts(), history.current())
        };
        // Looking back takes longer than learning. As long as everything goes as expected, once in a while is
        // enough.
        let looked = self.looked.filter(|(then, memory)| {
            memory.error.is_some() && 10 * facts.len() < 13 * then && self.surprise.is_over()
        });
        if let Some((_, memory)) = looked {
            return Ok(Recall {
                facts,
                settled: shared.settled(task)?,
                memory,
                is_calm: true,
                current: before,
                before,
            });
        }
        let habits = self
            .habits
            .map_or(Habits::first(&task.spec), |(habits, _)| habits);
        let builder = shared.builder();
        let seed = builder.seed(&task.spec)?;
        let mut train = |lessons: &[_]| builder.try_out(task, lessons, habits, seed);
        // Labels in a repository are somebody's work. They stay, and everybody gets the same weights from them.
        let may_forget = self.told.is_most() && !shared.config.record_labels;
        let suspects = (self.surprise.is_big()).then_some(self.surprise.facts as usize);
        let memory = remember(task, &facts, before.facts, suspects, may_forget, &mut train)?;
        let settled = shared.settled(task)?;
        let scored = remember(task, &settled, before.scores, None, may_forget, &mut train)?;
        let some_of = |newest, all| {
            if newest < all { newest } else { usize::MAX }
        };
        let mut current = Current {
            facts: some_of(memory.newest, facts.len()),
            scores: some_of(scored.newest, settled.len()),
            opinions: Source::Unsaid,
        };
        shared.go_by(task, current);
        if may_forget && let Some(labels) = shared.labels(task, &settled) {
            current.opinions = shared.opinions(task, &labels, habits)?;
            shared.go_by(task, current);
        }
        self.looked = Some((facts.len(), memory));
        Ok(Recall {
            facts,
            settled,
            memory,
            is_calm: false,
            current,
            before,
        })
    }

    /// Freezes weights that have learned from everything that still holds.
    ///
    /// Feedback is rare, so none is set aside, and that more of it is better needs no proof. Only if they go
    /// by less than before, others like them that haven't seen the newest facts have to get at least as many
    /// of those right as the weights in use.
    fn learn_from_all(
        &mut self,
        recall: &Recall,
    ) -> Result<(Option<WeightArtifact>, String), BoxError> {
        let shared = Arc::clone(&self.shared);
        let task = &self.task;
        let facts = &recall.facts;
        let count = |current: Current| current.facts.min(facts.len());
        // From labels in a repository, everybody has to arrive at the same weights.
        let mut known = Experience::none();
        if !shared.config.record_labels {
            known.attention = self.attention.filter(|_| recall.is_calm);
            known.adapts = false;
            known.asks_masters = false;
            // With half as much more to go by, other habits may be better, and also after the world has
            // changed.
            let known_facts = count(recall.current);
            let is_settled = |then: usize| (then / 2 + 1..then * 3 / 2).contains(&known_facts);
            if !self.habits.is_some_and(|(_, then)| is_settled(then)) {
                let start = self.habits.map(|(habits, _)| habits);
                let recent = &facts[facts.len() - known_facts..];
                let labels = shared.labels(task, &recall.settled).unwrap_or_default();
                let habits = shared.adapt(task, &labels, recent, self.attention, start)?;
                self.habits = Some((habits, known_facts));
            }
            known.habits = self.habits.map(|(habits, _)| habits);
            // After a change, what the last network knows is only in the way.
            let forgets = count(recall.current) < count(recall.before);
            known.network = self.in_use.as_ref().filter(|_| !forgets);
        }
        // What was left out may be all that is known about an eval case or a law.
        let all_opinions = Current {
            opinions: Source::Unsaid,
            ..recall.current
        };
        let mut choices = vec![recall.current, all_opinions, Current::ALL];
        choices.dedup();
        let mut refusal = String::new();
        let mut found = None;
        for current in choices {
            shared.go_by(task, current);
            let labels = shared.labels(task, &recall.settled).unwrap_or_default();
            match shared.build(known, task, &labels) {
                Ok(built) => {
                    found = Some((built, labels, current));
                    break;
                }
                Err(refused @ FreezeError::NotReady { .. }) => {
                    if refusal.is_empty() {
                        refusal = refused.to_string().replacen("not ready", "not frozen", 1);
                    }
                }
                Err(error) => return Err(error.into()),
            }
        }
        let Some((built, labels, current)) = found else {
            return Ok((None, refusal));
        };
        if !shared.config.record_labels {
            // It may have had to be wider for the laws and the eval cases.
            self.habits = (built.habits.zip(self.habits)).map(|(habits, (_, then))| (habits, then));
            self.attention = built.attention;
        }

        let percent = |wrong: f32| format!("{:.1}%", (1.0 - wrong) * 100.0);
        let (wrong, exam) = match (built.attention, recall.memory.error) {
            (Some(attention), _) => (Some(attention.after), format!("{} facts", attention.facts)),
            (None, wrong) => (wrong, format!("the newest {}", recall.memory.exam)),
        };
        let unseen = &facts[facts.len() - self.unseen.min(facts.len()).min(MAX_HELD_OUT)..];
        let before = match shared.sound_weights(task)? {
            Some(old) if !unseen.is_empty() => Some(shared.mistakes(task, &old, unseen)?),
            _ => None,
        };
        let forgets_more = count(current) < count(recall.before);
        if let (true, Some(before), Some(wrong)) = (forgets_more, before, wrong)
            && before < wrong
        {
            let event = format!(
                "kept the frozen weights: {} right on the newest {}, new ones {}",
                percent(before),
                unseen.len(),
                percent(wrong)
            );
            return Ok((None, event));
        }
        shared.keep(task, &built, &labels)?;

        let mut event = match wrong {
            Some(wrong) => format!("froze new weights: {} right on {exam}", percent(wrong)),
            None => format!("froze new weights that have heard of {} facts", facts.len()),
        };
        if let Some(before) = before {
            let _ = write!(event, ", before {}", percent(before));
        }
        if current.facts < facts.len() {
            let _ = write!(
                event,
                ", without the oldest {} facts",
                facts.len() - current.facts
            );
        }
        if current.opinions > Source::Unsaid {
            event.push_str(", without what the teacher said");
        }
        self.surprise.renew(wrong);
        self.unseen = 0;
        // Of what was heard more than once, there is only one label.
        let opinions = labels.samples().filter(|one| !one.source.is_fact());
        self.known = count(current) + opinions.count();
        if forgets_more || current.opinions > recall.before.opinions {
            // The network that learns all the time has to let go of it, too.
            self.replay = ReplayBuffer::new(shared.config.replay_capacity);
            for sample in labels.samples() {
                let encoded = self.task.overrule(sample).encode(&self.task.spec)?;
                self.replay.push(encoded, sample.source);
            }
        }
        Ok((Some(built.weights), event))
    }

    /// Freezes weights that have learned from all but the newest labels, if they get more of those right than
    /// the ones in use.
    fn learn_from_older(&self) -> Result<(Option<WeightArtifact>, String), BoxError> {
        let (shared, task) = (&*self.shared, &self.task);
        let (newest, mut labels) = {
            let history = shared.history();
            let history = &history[&task.spec.hash];
            // Not more than came in since the last attempt: the weights in use know older ones. Feedback is
            // rare, so half of it is to be learned from right away.
            let since = match self.facts_since_attempt {
                0 => self.since_attempt,
                _ => self.since_attempt.div_ceil(2),
            };
            let count = (history.live() / 5).min(since).min(MAX_HELD_OUT);
            history.hold_out(count.max(1))
        };
        // The same with what scores say. A single one is mostly noise, so goals don't look at them.
        let mut settled = shared.settled(task)?;
        let current = shared.history()[&task.spec.hash].current();
        settled.drain(..settled.len().saturating_sub(current.scores));
        let count = (settled.len() / 5)
            .min(self.scores_since_attempt.div_ceil(2))
            .min(MAX_HELD_OUT);
        let newest_scores = settled.split_off(settled.len() - count);
        for label in pool(settled) {
            if !newest_scores.iter().any(|one| one.input == label.input) {
                labels.insert(label);
            }
        }
        let all_newest = [&newest[..], &newest_scores].concat();
        if labels.is_empty() || all_newest.is_empty() {
            let event = "not frozen: too few new inputs to compare weights on";
            return Ok((None, event.into()));
        }
        let known = Experience {
            // Only what others have to be able to repeat is worth that much time while a program runs.
            asks_masters: shared.config.record_labels,
            ..Experience::none()
        };
        let built = match shared.build(known, task, &labels) {
            Ok(built) => built,
            Err(refused @ FreezeError::NotReady { .. }) => {
                let event = refused.to_string().replacen("not ready", "not frozen", 1);
                return Ok((None, event));
            }
            Err(error) => return Err(error.into()),
        };
        let new = shared.agreement(task, &built.weights, &all_newest)?;
        let has_new_facts = self.facts_since_attempt > 0;
        let mut is_better = true;
        let old = match shared.sound_weights(task)? {
            Some(old) => {
                let agreement = shared.agreement(task, &old, &all_newest)?;
                // Goals come first. Without any, both stand the same.
                let [ours, theirs] =
                    [&built.weights, &old].map(|weights| standing(task, weights, &newest));
                // If the newest labels can't tell them apart, the one that knows more facts wins. Opinions
                // are no reason to change anything.
                let is_enough = new > agreement || (new == agreement && has_new_facts);
                is_better = ours < theirs || (ours == theirs && is_enough);
                Some(agreement)
            }
            None => None,
        };
        let count = all_newest.len();
        let percent = |share: f32| format!("{:.1}%", share * 100.0);
        let new_score = percent(new);
        if let Some(old) = old
            && !is_better
        {
            let event = format!(
                "kept the frozen weights: {} right on the newest {count}, new ones {new_score}",
                percent(old)
            );
            return Ok((None, event));
        }
        shared.keep(task, &built, &labels)?;
        let before = match old {
            Some(old) if old == new => ", as before, but it has heard of more feedback".to_owned(),
            Some(old) => format!(", before {}", percent(old)),
            None => String::new(),
        };
        let event = format!("froze new weights: {new_score} right on the newest {count}{before}");
        Ok((Some(built.weights), event))
    }
}

impl<T, M, E, P, S> Learner for OnlineLearner<T, M, E, P, S>
where
    T: TeacherProvider,
    M: ModelTrainer,
    E: EvalRunner,
    P: LawProver,
    S: ArtifactStore,
{
    fn learn(&mut self, inputs: &[Vec<f32>]) -> Result<Checkpoint, BoxError> {
        let dataset = block_on(self.shared.teacher.label(&self.task.spec, inputs))?;
        dataset.encode(&self.task.spec)?;
        self.absorb(dataset.samples, 0, None)
    }

    fn hear(&mut self, reports: &[Report]) -> Result<Checkpoint, BoxError> {
        let mut labels: Vec<_> = reports.iter().filter_map(label_of).collect();
        (labels.iter()).try_for_each(|one| one.encode(&self.task.spec).map(|_| ()))?;
        if self.shared.config.remember_decisions {
            let (store, spec) = (&self.shared.store, &self.task.spec);
            for report in reports.iter().filter(|one| one.verdict != Outcome::Unknown) {
                store.remember(spec, report)?;
                self.remembered += 1;
            }
            let capacity = self.shared.config.label_capacity;
            if self.remembered > capacity {
                // The store throws old ones away when it's asked for the newest.
                store.recall(spec, capacity)?;
                self.remembered = 0;
            }
        }
        reports.iter().for_each(|report| self.told.note(report));
        self.judge.told += (labels.iter().filter(|one| one.source >= Source::Feedback)).count();

        let is_score = |report: &&Report| matches!(report.verdict, Outcome::Score(_));
        let mut scores = 0;
        if let Some(history) = self.shared.history().get_mut(&self.task.spec.hash) {
            for report in reports.iter().filter(is_score) {
                history.push_score(report.clone());
                scores += 1;
            }
        }
        let is_open = |report: &&Report| report.verdict == Outcome::Unknown;
        let open = reports.iter().filter(is_open);
        let open: Vec<_> = open.map(|report| report.input.clone()).collect();
        let (judged, event) = self.ask_judge(&open)?;
        labels.extend(judged);
        self.absorb(labels, scores, event)
    }
}

impl<T: TeacherProvider, M: ModelTrainer, E: EvalRunner, P: LawProver, S: ArtifactStore>
    OnlineLearner<T, M, E, P, S>
{
    /// Has the teacher judge decisions that nobody has said anything about, if it's any good at that.
    /// Also says how an exam went, if there was one.
    fn ask_judge(
        &mut self,
        inputs: &[Vec<f32>],
    ) -> Result<(Vec<RawSample>, Option<String>), BoxError> {
        let shared = Arc::clone(&self.shared);
        let (spec, pass) = (self.task.spec, shared.config.judge_passes_at);
        if inputs.is_empty() || pass > 100 {
            return Ok((Vec::new(), None));
        }
        let mut event = None;
        if self.judge.is_due() {
            let labels = (shared.history().get(&spec.hash)).map(History::labels);
            let labels = labels.unwrap_or_default();
            let exam = block_on(examine(&shared.teacher, &self.task, &labels))?;
            let is_good = exam.questions > 0 && exam.grade() * 100.0 >= pass as f32;
            self.judge.is_good = Some(is_good);
            self.judge.told_then = self.judge.told;
            event = (exam.questions > 0).then(|| {
                let right = exam.questions - exam.wrong.len();
                let verdict = if is_good { "passed" } else { "failed" };
                format!("the judge {verdict}: {right} of {} right", exam.questions)
            });
        }
        if self.judge.is_good != Some(true) {
            return Ok((Vec::new(), event));
        }
        let dataset = block_on(shared.teacher.label(&spec, inputs))?;
        dataset.encode(&spec)?;
        let judged = dataset.samples.into_iter().map(|one| one.by(Source::Judge));
        Ok((judged.collect(), event))
    }

    /// Learns from new labels, and freezes if it's time for that.
    fn absorb(
        &mut self,
        labels: Vec<RawSample>,
        scores: usize,
        mut event: Option<String>,
    ) -> Result<Checkpoint, BoxError> {
        let shared = Arc::clone(&self.shared);
        let spec = self.task.spec;
        self.samples += (labels.len() + scores) as u64;
        self.known = (self.known + labels.len() + scores).min(shared.config.label_capacity);
        self.since_attempt += labels.len();
        let facts: Vec<_> = (labels.iter().filter(|one| one.source.is_fact()).cloned()).collect();
        self.facts_since_attempt += facts.len();
        self.unseen += facts.len();
        if let Some(weights) = (self.in_use.as_ref()).filter(|_| !facts.is_empty()) {
            let wrong = shared.mistakes(&self.task, weights, &facts)?;
            self.surprise.note(facts.len(), wrong * facts.len() as f32);
        }
        self.scores_since_attempt += scores;
        for sample in &labels {
            let sample = std::slice::from_ref(sample);
            let agreement = shared.agreement(&self.task, &self.session.weights, sample)?;
            if self.recent.len() == RECENT {
                self.recent.pop_front();
            }
            self.recent.push_back(agreement == 1.0);
        }
        let outranked = {
            let mut history = shared.history();
            let history = history.get_mut(&spec.hash);
            let outranked = history.map(|history| {
                let outranked = history.outranked(&labels);
                labels.iter().for_each(|label| history.push(label.clone()));
                outranked
            });
            outranked.unwrap_or_else(|| vec![false; labels.len()])
        };
        let lessons = labels.iter().zip(outranked).filter(|(_, is)| !is);
        let (mut new, mut sources) = (Vec::new(), Vec::new());
        for (label, _) in lessons {
            new.push(self.task.overrule(label).encode(&spec)?);
            sources.push(label.source);
        }
        if let Some((growth, _)) = &mut self.growth {
            growth.test(&self.session, &new);
        }
        let mut note = |what: String| {
            event = Some(match event.take() {
                Some(before) => format!("{before}; {what}"),
                None => what,
            });
        };
        for (sample, source) in new.into_iter().zip(sources) {
            self.replay.push(sample, source);
        }
        // Even if there was nothing new to learn, there is something to practise.
        if !labels.is_empty() {
            shared
                .trainer
                .step(&mut self.session, self.replay.samples())?;
            if let Some((growth, rng)) = &mut self.growth {
                let config = &shared.config.build.growth;
                let known = self.replay.samples();
                let takeover =
                    growth.advance(&mut self.session, known, &shared.trainer, config, rng);
                if let Some(takeover) = takeover {
                    note(takeover.to_string());
                }
            }
        }

        let mut checkpoint = self.checkpoint();
        let since_attempt = self.since_attempt + self.scores_since_attempt;
        let enough = (shared.config.freeze_every).map(|every| {
            every
                .max(self.known * shared.config.freeze_after_growth / 100)
                .max(1)
        });
        // If it got everything right that it was told about, there is little to learn from it.
        let was_right = self.in_use.is_some()
            && self.surprise.wrong == 0.0
            && self.surprise.facts == since_attempt as f32;
        let patience = if was_right { PATIENCE } else { 1 };
        if enough.is_some_and(|enough| since_attempt >= patience * enough || self.surprise.is_big())
        {
            let outcome = self.try_to_freeze();
            if !matches!(outcome, Ok((Some(_), _))) {
                self.surprise.accept();
            }
            // Also after an error, or every single step would run into it.
            (self.since_attempt, self.scores_since_attempt) = (0, 0);
            self.facts_since_attempt = 0;
            let (frozen, what) = outcome?;
            if frozen.is_some() {
                self.in_use.clone_from(&frozen);
            }
            checkpoint.frozen = frozen;
            note(what);
        }
        if shared.config.record_progress && (event.is_some() || self.samples >= self.next_note) {
            // Less and less often, so that the file stays small.
            self.next_note = self.samples + (self.samples / 200).clamp(1, 500);
            shared
                .store
                .note_progress(&spec, &progress(&checkpoint, event), false)?;
        }
        Ok(checkpoint)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{
        BoundProver, FsArtifactStore, LocalEvalRunner, MockTeacher, SimpleMlpTrainer,
    };
    use crate::domain::SAMPLE_SPEC;
    use nemalite::domain::RawCase;
    use nemalite::law::{Law, is};

    type Service = OnlineTuningService<
        MockTeacher,
        SimpleMlpTrainer,
        LocalEvalRunner,
        BoundProver,
        FsArtifactStore,
    >;

    fn service(teacher: MockTeacher, root: &std::path::Path, record_labels: bool) -> Service {
        OnlineTuningService::new(
            teacher,
            SimpleMlpTrainer::default(),
            LocalEvalRunner::default(),
            BoundProver::default(),
            FsArtifactStore::rooted_at(root),
            OnlineTuningConfig {
                record_labels,
                ..OnlineTuningConfig::default()
            },
        )
    }

    fn teacher() -> MockTeacher {
        MockTeacher::new(1).with_rule("overloaded", |row| {
            row.number("load") > 5.0 && !row.flag("idle")
        })
    }

    fn task() -> TuningTask {
        let case = |load: f32, idle: f32, expected: f32| RawCase {
            input: vec![load, idle],
            expected: vec![expected],
        };
        TuningTask {
            spec: SAMPLE_SPEC,
            eval_suite: vec![
                case(9.0, 0.0, 1.0),
                case(6.5, 0.0, 1.0),
                case(3.5, 0.0, 0.0),
                case(9.0, 1.0, 0.0),
                case(1.0, 1.0, 0.0),
            ],
            laws: vec![Law::when(is("idle")).returns(false).into()],
            goals: vec![],
        }
    }

    fn live_inputs(count: usize) -> Vec<Vec<f32>> {
        let mut rng = Rng::seeded(3);
        (0..count)
            .map(|_| vec![rng.between(0.0, 10.0), f32::from(rng.unit() < 0.5)])
            .collect()
    }

    #[test]
    fn improves_with_live_inputs_and_resumes_from_what_was_frozen() {
        let dir = tempfile::tempdir().unwrap();
        let running = service(teacher(), dir.path(), true);
        let (initial, mut learner) = running.start(task()).unwrap();
        assert_eq!(initial.samples, 0);
        let mut latest = initial.clone();
        for input in live_inputs(200) {
            latest = learner.learn(&[input]).unwrap();
        }
        assert_eq!(latest.samples, 200);
        assert_eq!(latest.pass_rate, 1.0);
        assert!(latest.eval_loss < initial.eval_loss / 5.0);

        let frozen = running.freeze(&task()).unwrap();
        let restarted = service(teacher(), dir.path(), true);
        let (resumed, _learner) = restarted.start(task()).unwrap();
        assert_eq!(resumed.weights, frozen);
        // The recorded labels alone are enough to arrive at the same weights again.
        assert_eq!(restarted.freeze(&task()).unwrap(), frozen);
    }

    #[test]
    fn frozen_weights_do_not_depend_on_pace_or_order() {
        let freeze = |inputs: Vec<Vec<f32>>, batch: usize| {
            let dir = tempfile::tempdir().unwrap();
            let service = service(teacher(), dir.path(), false);
            let (_, mut learner) = service.start(task()).unwrap();
            for inputs in inputs.chunks(batch) {
                learner.learn(inputs).unwrap();
            }
            assert!(!dir.path().join(".nemalite/labels").exists());
            service.freeze(&task()).unwrap()
        };
        let mut backwards = live_inputs(150);
        backwards.reverse();
        assert_eq!(freeze(live_inputs(150), 1), freeze(backwards, 32));
    }

    fn watchful(teacher: MockTeacher, root: &std::path::Path, label_capacity: usize) -> Service {
        OnlineTuningService::new(
            teacher,
            SimpleMlpTrainer::default(),
            LocalEvalRunner::default(),
            BoundProver::default(),
            FsArtifactStore::rooted_at(root),
            OnlineTuningConfig {
                record_labels: true,
                label_capacity,
                freeze_every: Some(100),
                record_progress: true,
                ..OnlineTuningConfig::default()
            },
        )
    }

    #[test]
    fn agreement_is_measured_before_learning_and_shows_a_change() {
        let dir = tempfile::tempdir().unwrap();
        let (initial, mut learner) = service(teacher(), dir.path(), false).start(task()).unwrap();
        assert_eq!(initial.agreement, None);
        let mut learn = |inputs: &[Vec<f32>]| learner.learn(inputs).unwrap();
        for input in live_inputs(700) {
            learn(&[input]);
        }
        let settled = learn(&[vec![9.0, 0.0]]);
        assert!(settled.agreement.unwrap() > 0.95, "{settled:?}");

        // Another service with a teacher that thinks the opposite, starting from good weights.
        let service = service(teacher(), dir.path(), false);
        let (_, mut learner) = service.start(task()).unwrap();
        for input in live_inputs(300) {
            learner.learn(&[input]).unwrap();
        }
        service.freeze(&task()).unwrap();
        let contrary = MockTeacher::new(1).with_rule("overloaded", |row| row.number("load") <= 5.0);
        let contrary = super::tests::service(contrary, dir.path(), false);
        let (_, mut learner) = contrary.start(task()).unwrap();
        // All of these are answered by the network it started from, so learning can't help yet.
        let busy = |load: f32| vec![load, 0.0];
        let first = learner.learn(&[busy(1.0), busy(2.0), busy(8.0), busy(9.0)]);
        assert_eq!(first.unwrap().agreement, Some(0.0));
    }

    #[test]
    fn freezes_on_its_own_only_if_that_is_better() {
        let dir = tempfile::tempdir().unwrap();
        let running = watchful(teacher(), dir.path(), 5_000);
        let (initial, mut learner) = running.start(task()).unwrap();
        assert_eq!(initial.frozen, None);
        let store = FsArtifactStore::rooted_at(dir.path());
        let mut in_use = None;
        for (index, input) in live_inputs(1_000).into_iter().enumerate() {
            let checkpoint = learner.learn(&[input]).unwrap();
            if checkpoint.frozen.is_some() {
                assert_eq!((index + 1) % 100, 0);
                in_use = checkpoint.frozen;
            }
            assert_eq!(store.load(&SAMPLE_SPEC).unwrap(), in_use);
        }
        let in_use = in_use.expect("1000 labels are plenty");

        let progress = store.load_progress(&SAMPLE_SPEC).unwrap();
        assert_eq!(progress[0].samples, 0);
        let events: Vec<_> = progress.iter().filter_map(|p| p.event.as_ref()).collect();
        assert_eq!(events.len(), 10);
        let count = |start: &str| events.iter().filter(|e| e.starts_with(start)).count();
        assert!(count("froze new weights") >= 1, "{events:?}");
        assert!(count("kept the frozen weights") >= 1, "{events:?}");

        // Whatever is in use follows from the labels that were recorded with it.
        let restarted = watchful(teacher(), dir.path(), 5_000);
        let (resumed, _learner) = restarted.start(task()).unwrap();
        assert_eq!(resumed.frozen.as_ref(), Some(&in_use));
        assert_eq!(restarted.freeze(&task()).unwrap(), in_use);
    }

    #[test]
    fn a_teacher_that_contradicts_the_cases_never_gets_its_weights_frozen() {
        let dir = tempfile::tempdir().unwrap();
        let contrary = MockTeacher::new(1).with_rule("overloaded", |row| row.number("load") <= 5.0);
        let (_, mut learner) = watchful(contrary, dir.path(), 5_000).start(task()).unwrap();
        for input in live_inputs(200) {
            assert_eq!(learner.learn(&[input]).unwrap().frozen, None);
        }
        assert!(!dir.path().join("nemalite.lock").exists());
        let progress = FsArtifactStore::rooted_at(dir.path()).load_progress(&SAMPLE_SPEC);
        let last = progress.unwrap().pop().unwrap().event.unwrap();
        assert!(last.starts_with("not frozen: "), "{last}");
    }

    #[test]
    fn old_labels_are_forgotten_beyond_the_limit() {
        let dir = tempfile::tempdir().unwrap();
        let service = watchful(teacher(), dir.path(), 60);
        let (_, mut learner) = service.start(task()).unwrap();
        for input in live_inputs(90) {
            learner.learn(&[input]).unwrap();
        }
        let labels = service.shared.history()[&SAMPLE_SPEC.hash].labels();
        assert_eq!(labels.len(), 60);
        assert!(!labels.contains(&live_inputs(90)[29]));
        assert!(labels.contains(&live_inputs(90)[30]));
    }

    #[test]
    fn too_few_labels_are_not_enough_to_freeze() {
        let dir = tempfile::tempdir().unwrap();
        let service = service(teacher(), dir.path(), true);
        let (_, mut learner) = service.start(task()).unwrap();
        let error = service.freeze(&task()).unwrap_err();
        assert!(matches!(error, FreezeError::NotStarted), "{error}");

        learner.learn(&[vec![1.0, 0.0]]).unwrap();
        let error = service.freeze(&task()).unwrap_err();
        assert!(matches!(error, FreezeError::NotReady { .. }), "{error}");
        assert!(!dir.path().join("nemalite.lock").exists());
    }

    #[test]
    fn a_failing_teacher_teaches_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let service = service(MockTeacher::new(1), dir.path(), true);
        let (_, mut learner) = service.start(task()).unwrap();
        let error = learner.learn(&[vec![1.0, 0.0]]).err().unwrap();
        assert!(error.to_string().contains("no rule for `overloaded`"));
    }

    #[test]
    fn nonsensical_tasks_are_refused_at_the_start() {
        let dir = tempfile::tempdir().unwrap();
        let service = service(teacher(), dir.path(), true);
        let mut empty = task();
        empty.eval_suite.clear();
        assert!(service.start(empty).is_err());
        let mut typo = task();
        typo.laws = vec![Law::when(is("idel")).returns(false).into()];
        let error = service.start(typo).err().unwrap().to_string();
        assert!(error.contains("no input called `idel`"), "{error}");
    }

    fn report(input: Vec<f32>, answer: bool, chance: f32, verdict: Outcome) -> Report {
        Report {
            input,
            answer: vec![f32::from(u8::from(answer))],
            chance,
            verdict,
        }
    }

    fn flag(yes: bool) -> Vec<f32> {
        vec![f32::from(u8::from(yes))]
    }

    /// Share of machines that aren't idle for which the answer changes at another load.
    fn wrong(weights: &WeightArtifact, limit: f32) -> f32 {
        let wrong = (0..1000).filter(|step| {
            let load = *step as f32 / 100.0;
            let suite = [RawCase {
                input: vec![load, 0.0],
                expected: flag(load > limit),
            }];
            let suite = EvalSuite::new(&SAMPLE_SPEC, suite).unwrap();
            let runner = LocalEvalRunner::default();
            !runner.evaluate(&SAMPLE_SPEC, weights, &suite).is_perfect()
        });
        wrong.count() as f32 / 1000.0
    }

    /// Weights and labels by a teacher who thinks that machines are overloaded above 5.
    fn taught(root: &std::path::Path) -> WeightArtifact {
        let service = service(teacher(), root, true);
        let (_, mut learner) = service.start(task()).unwrap();
        for inputs in live_inputs(800).chunks(20) {
            learner.learn(inputs).unwrap();
        }
        service.freeze(&task()).unwrap()
    }

    /// In truth it's above 4.
    const TRUTH: f32 = 4.0;

    #[test]
    fn feedback_changes_what_is_frozen() {
        let dir = tempfile::tempdir().unwrap();
        assert!(wrong(&taught(dir.path()), TRUTH) > 0.08);
        let (_, mut learner) = watchful(teacher(), dir.path(), 5_000)
            .start(task())
            .unwrap();
        let mut frozen = None;
        for input in live_inputs(1_000).split_off(800) {
            let right = Outcome::Right(flag(input[0] > TRUTH && input[1] == 0.0));
            let checkpoint = learner.hear(&[report(input, true, 1.0, right)]).unwrap();
            frozen = checkpoint.frozen.or(frozen);
        }
        let frozen = frozen.expect("it's better on the newest feedback");
        assert!(wrong(&frozen, TRUTH) < 0.04, "{}", wrong(&frozen, TRUTH));
        // The labels tell who said what, so that anybody can train the same weights again.
        let store = FsArtifactStore::rooted_at(dir.path());
        let sources = store.load_labels(&SAMPLE_SPEC).unwrap().sources();
        assert_eq!(sources[0].0, Source::Feedback);
        assert_eq!(sources[1], (Source::Unsaid, 800));
    }

    fn says(weights: &WeightArtifact, input: &[f32]) -> bool {
        let sample = RawSample::new(input, [0.0]).encode(&SAMPLE_SPEC).unwrap();
        super::super::balancing::logits(weights, &sample)[0] > 0.0
    }

    #[test]
    fn a_teacher_cannot_talk_the_network_out_of_what_somebody_knows() {
        let input = vec![7.0, 0.0];
        let correction =
            |input: &Vec<f32>| report(input.clone(), true, 1.0, Outcome::Right(flag(false)));
        let dir = tempfile::tempdir().unwrap();
        let service = service(teacher(), dir.path(), false);
        let (_, mut learner) = service.start(task()).unwrap();
        // The teacher is wrong about this one and says so again and again, before and after.
        for _ in 0..50 {
            learner.learn(std::slice::from_ref(&input)).unwrap();
        }
        let mut latest = learner.hear(&[correction(&input)]).unwrap();
        for _ in 0..300 {
            latest = learner.learn(std::slice::from_ref(&input)).unwrap();
        }
        assert!(!says(&latest.weights, &input));
        // What it says about others still counts.
        for input in live_inputs(300) {
            latest = learner.learn(&[input]).unwrap();
        }
        assert!(says(&latest.weights, &[9.0, 0.0]));
    }

    #[test]
    fn what_a_person_recorded_counts_from_the_start() {
        let dir = tempfile::tempdir().unwrap();
        let input = vec![7.0, 0.0];
        let person = RawSample::new(input.clone(), [0.0]).by(Source::Person);
        let store = FsArtifactStore::rooted_at(dir.path());
        store
            .save_labels(&SAMPLE_SPEC, &LabelSet::from_iter([person]))
            .unwrap();
        let service = service(teacher(), dir.path(), false);
        let (_, mut learner) = service.start(task()).unwrap();
        let mut latest = None;
        for _ in 0..300 {
            latest = Some(learner.learn(std::slice::from_ref(&input)).unwrap());
        }
        assert!(!says(&latest.unwrap().weights, &input));
    }

    #[test]
    fn who_knows_better_than_a_recorded_label_can_change_what_is_frozen() {
        let dir = tempfile::tempdir().unwrap();
        let before = wrong(&taught(dir.path()), TRUTH);
        let judge = MockTeacher::new(1).with_rule("overloaded", |row| {
            row.number("load") > TRUTH && !row.flag("idle")
        });
        let (_, mut learner) = watchful(judge, dir.path(), 5_000).start(task()).unwrap();
        // The very inputs that the teacher has labelled.
        let mut frozen = None;
        for input in live_inputs(800) {
            let open = report(input, true, 1.0, Outcome::Unknown);
            frozen = learner.hear(&[open]).unwrap().frozen.or(frozen);
        }
        let after = wrong(&frozen.expect("the judge knows better"), TRUTH);
        assert!(after < before / 2.0, "{after}, before {before}");
    }

    #[test]
    fn what_it_remembers_does_not_grow_while_it_runs() {
        let dir = tempfile::tempdir().unwrap();
        let config = OnlineTuningConfig {
            label_capacity: 20,
            ..OnlineTuningConfig::self_learning()
        };
        let service = OnlineTuningService {
            shared: Arc::new(Shared {
                config,
                ..Arc::into_inner(service(teacher(), dir.path(), false).shared).unwrap()
            }),
        };
        let (_, mut learner) = service.start(task()).unwrap();
        for input in live_inputs(300) {
            let right = Outcome::Right(flag(input[0] > 5.0 && input[1] == 0.0));
            learner.hear(&[report(input, true, 1.0, right)]).unwrap();
        }
        let logs = std::fs::read_dir(dir.path().join(".nemalite/decisions")).unwrap();
        let mut logs = logs.map(|file| file.unwrap().path());
        let log = logs.find(|path| path.extension().is_some()).unwrap();
        let lines = std::fs::read_to_string(log).unwrap().lines().count();
        assert!((21..=61).contains(&lines), "{lines}");
        let newest = FsArtifactStore::rooted_at(dir.path()).recall(&SAMPLE_SPEC, 20);
        assert_eq!(newest.unwrap()[19].input, live_inputs(300)[299]);
    }

    #[test]
    fn scores_change_what_is_frozen() {
        let dir = tempfile::tempdir().unwrap();
        let before = taught(dir.path());
        let config = OnlineTuningConfig {
            freeze_every: Some(1_000),
            ..OnlineTuningConfig::default()
        };
        let service = OnlineTuningService {
            shared: Arc::new(Shared {
                config,
                ..Arc::into_inner(service(teacher(), dir.path(), false).shared).unwrap()
            }),
        };
        let (_, mut learner) = service.start(task()).unwrap();
        let mut rng = Rng::seeded(5);
        let mut frozen = None;
        for _ in 0..50 {
            let reports: Vec<_> = (0..20)
                .map(|_| {
                    let load = rng.between(0.0, 10.0);
                    let tries = rng.unit() < 0.1;
                    let answer = (load > 5.0) != tries;
                    let score = if answer == (load > TRUTH) { 1.0 } else { 0.0 };
                    let chance = if tries { 0.1 } else { 0.9 };
                    report(vec![load, 0.0], answer, chance, Outcome::Score(score))
                })
                .collect();
            frozen = learner.hear(&reports).unwrap().frozen.or(frozen);
        }
        let (before, after) = (wrong(&before, TRUTH), wrong(&frozen.unwrap(), TRUTH));
        assert!(after < before / 2.0, "{after}, before {before}");
    }

    #[test]
    fn a_judge_has_to_pass_an_exam_first() {
        for (limit, passes) in [(5.0, true), (9.5, false)] {
            let dir = tempfile::tempdir().unwrap();
            let judge = MockTeacher::new(1).with_rule("overloaded", move |row| {
                row.number("load") > limit && !row.flag("idle")
            });
            let service = watchful(judge, dir.path(), 5_000);
            let (_, mut learner) = service.start(task()).unwrap();
            for input in live_inputs(50) {
                let open = report(input, true, 1.0, Outcome::Unknown);
                learner.hear(&[open]).unwrap();
            }
            let labels = service.shared.history()[&SAMPLE_SPEC.hash].labels();
            let expected = [(Source::Judge, 50)];
            assert_eq!(labels.sources(), if passes { &expected[..] } else { &[] });
            let store = FsArtifactStore::rooted_at(dir.path());
            let progress = store.load_progress(&SAMPLE_SPEC).unwrap();
            let said = progress.iter().find_map(|one| one.event.clone()).unwrap();
            let verdict = if passes {
                "passed: 5 of 5"
            } else {
                "failed: 3 of 5"
            };
            assert!(said.contains(verdict), "{said}");
        }
    }

    fn self_taught(
        root: &std::path::Path,
    ) -> OnlineTuningService<
        crate::adapters::NoTeacher,
        SimpleMlpTrainer,
        LocalEvalRunner,
        BoundProver,
        FsArtifactStore,
    > {
        OnlineTuningService::new(
            crate::adapters::NoTeacher,
            SimpleMlpTrainer::default(),
            LocalEvalRunner::default(),
            BoundProver::default(),
            FsArtifactStore::rooted_at(root),
            OnlineTuningConfig::self_learning(),
        )
    }

    #[test]
    fn a_program_remembers_what_it_was_told() {
        let dir = tempfile::tempdir().unwrap();
        let told = |input: Vec<f32>| {
            let right = Outcome::Right(flag(input[0] > 5.0 && input[1] == 0.0));
            report(input, false, 1.0, right)
        };
        // Every run is stopped after 25 decisions, in the middle of whatever it was doing.
        let mut frozen = Vec::new();
        for inputs in live_inputs(200).chunks(25) {
            let (before, mut learner) = self_taught(dir.path()).start(task()).unwrap();
            assert_eq!(before.frozen, frozen.last().cloned());
            for input in inputs {
                let checkpoint = learner.hear(&[told(input.clone())]).unwrap();
                frozen.extend(checkpoint.frozen);
            }
        }
        // Once it gets everything right, there is little to learn from 25 more.
        assert!(frozen.len() > 1, "{}", frozen.len());
        assert!(wrong(frozen.last().unwrap(), 5.0) < 0.03);
        let store = FsArtifactStore::rooted_at(dir.path());
        assert_eq!(store.recall(&SAMPLE_SPEC, 1_000).unwrap().len(), 200);

        // Killed while it was writing the last line.
        let logs = std::fs::read_dir(dir.path().join(".nemalite/decisions")).unwrap();
        let log = logs.map(|file| file.unwrap().path());
        let log = log
            .into_iter()
            .find(|path| path.extension().is_some())
            .unwrap();
        let text = std::fs::read_to_string(&log).unwrap();
        std::fs::write(&log, &text[..text.len() - 4]).unwrap();
        assert_eq!(store.recall(&SAMPLE_SPEC, 1_000).unwrap().len(), 199);
        store.remember(&SAMPLE_SPEC, &told(vec![1.0, 0.0])).unwrap();
        assert_eq!(store.recall(&SAMPLE_SPEC, 1_000).unwrap().len(), 200);

        // Old ones are forgotten, and the file doesn't grow forever.
        let newest = store.recall(&SAMPLE_SPEC, 50).unwrap();
        assert_eq!((newest.len(), newest[49].input[0]), (50, 1.0));
        assert_eq!(std::fs::read_to_string(&log).unwrap().lines().count(), 51);
    }

    /// Lets a program decide about `inputs` and tells it afterwards what `limit` would have been right, if
    /// it `tells`, given whether the answer was right. Returns the share of wrong answers.
    fn live_with(
        learner: &mut dyn Learner,
        in_use: &mut WeightArtifact,
        inputs: &[Vec<f32>],
        limit: f32,
        tells: fn(bool) -> bool,
    ) -> f32 {
        let mut mistakes = 0;
        for input in inputs {
            let sample = RawSample::new(input.clone(), [0.0])
                .encode(&SAMPLE_SPEC)
                .unwrap();
            let answer = super::super::balancing::logits(in_use, &sample)[0] > 0.0;
            let right = input[0] > limit && input[1] == 0.0;
            mistakes += usize::from(answer != right);
            let verdict = match tells(answer == right) {
                true => Outcome::Right(flag(right)),
                false => Outcome::Unknown,
            };
            let checkpoint = learner.hear(&[report(input.clone(), answer, 1.0, verdict)]);
            if let Some(frozen) = checkpoint.unwrap().frozen {
                *in_use = frozen;
            }
        }
        mistakes as f32 / inputs.len() as f32
    }

    #[test]
    fn a_program_lets_go_of_what_no_longer_holds() {
        let dir = tempfile::tempdir().unwrap();
        let service = self_taught(dir.path());
        let (before, mut learner) = service.start(task()).unwrap();
        let mut in_use = before.weights;
        let inputs = live_inputs(900);
        live_with(&mut *learner, &mut in_use, &inputs[..500], 6.0, |_| true);
        assert!(wrong(&in_use, 6.0) < 0.03);
        // The eval cases say no more than that it has to be between 3.5 and 6.5.
        let late = live_with(&mut *learner, &mut in_use, &inputs[500..], 4.0, |_| true);
        assert!(late < 0.05, "{late}");
        assert!(wrong(&in_use, 4.0) < 0.03, "{}", wrong(&in_use, 4.0));
        // Freezing by hand goes by the same.
        let by_hand = service.freeze(&task()).unwrap();
        assert!(wrong(&by_hand, 4.0) < 0.03);
        // Everything is still there.
        assert_eq!(
            service.shared.history()[&SAMPLE_SPEC.hash].facts().len(),
            900
        );
    }

    #[test]
    fn a_program_that_only_hears_of_mistakes_forgets_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let mut in_use = taught(dir.path());
        let service = self_taught(dir.path());
        let (_, mut learner) = service.start(task()).unwrap();
        let inputs = live_inputs(2_000);
        live_with(&mut *learner, &mut in_use, &inputs, TRUTH, |is_right| {
            !is_right
        });
        assert!(wrong(&in_use, TRUTH) < 0.05, "{}", wrong(&in_use, TRUTH));
        let history = service.shared.history();
        assert_eq!(history[&SAMPLE_SPEC.hash].current(), Current::ALL);
    }

    #[test]
    fn a_teacher_who_is_out_of_date_is_not_listened_to() {
        let dir = tempfile::tempdir().unwrap();
        let mut in_use = taught(dir.path());
        let service = self_taught(dir.path());
        let (_, mut learner) = service.start(task()).unwrap();
        let inputs = live_inputs(1_200).split_off(800);
        live_with(&mut *learner, &mut in_use, &inputs, TRUTH, |_| true);
        assert!(wrong(&in_use, TRUTH) < 0.02, "{}", wrong(&in_use, TRUTH));
        // The labels of the teacher are still in the repository.
        let store = FsArtifactStore::rooted_at(dir.path());
        assert_eq!(store.load_labels(&SAMPLE_SPEC).unwrap().len(), 800);
    }

    #[test]
    fn a_run_of_mistakes_is_a_surprise_but_bad_luck_is_not() {
        let mut surprise = Surprise::default();
        surprise.renew(Some(0.02));
        surprise.note(10, 2.0);
        assert!(!surprise.is_big());
        surprise.note(0, 3.0);
        assert!(surprise.is_big());
        // It didn't help, so that's how it is.
        surprise.accept();
        assert_eq!(surprise.expected, Some(0.5));
        surprise.note(10, 5.0);
        assert!(!surprise.is_big());
        surprise.renew(None);
        surprise.note(10, 10.0);
        assert!(!surprise.is_big());
        // Weights that were good so far are expected to stay that way, whatever quick networks say.
        let mut surprise = Surprise::default();
        surprise.note(100, 0.0);
        surprise.renew(Some(0.1));
        assert_eq!(surprise.expected, Some(0.0));
    }

    #[test]
    fn without_a_teacher_only_feedback_counts() {
        let dir = tempfile::tempdir().unwrap();
        let service = OnlineTuningService::new(
            crate::adapters::NoTeacher,
            SimpleMlpTrainer::default(),
            LocalEvalRunner::default(),
            BoundProver::default(),
            FsArtifactStore::rooted_at(dir.path()),
            OnlineTuningConfig::default(),
        );
        let (initial, mut learner) = service.start(task()).unwrap();
        let open = |input| report(input, false, 1.0, Outcome::Unknown);
        assert_eq!(learner.learn(&live_inputs(3)).unwrap(), initial);
        assert_eq!(learner.hear(&[open(vec![1.0, 0.0])]).unwrap(), initial);
        assert!(service.freeze(&task()).is_err());
        for input in live_inputs(200) {
            let right = Outcome::Right(flag(input[0] > 5.0 && input[1] == 0.0));
            learner.hear(&[report(input, false, 1.0, right)]).unwrap();
        }
        assert!(wrong(&service.freeze(&task()).unwrap(), 5.0) < 0.05);
    }

    /// Two rings, far too much for a single neuron.
    fn in_ring(load: f32, wear: f32) -> bool {
        let (x, y) = (load / 5.0 - 1.0, wear / 5.0 - 1.0);
        (0.35..0.7).contains(&(x * x + y * y).sqrt())
    }

    fn ring_task() -> TuningTask {
        use nemalite::domain::{Feature, FunctionSpec};

        const INPUTS: &[Feature] = &[
            Feature::range("load", 0.0, 10.0),
            Feature::range("wear", 0.0, 10.0),
        ];
        TuningTask {
            spec: FunctionSpec {
                inputs: INPUTS,
                hidden: Hidden::Grown,
                ..SAMPLE_SPEC
            },
            eval_suite: vec![RawCase {
                input: vec![5.0, 5.0],
                expected: vec![0.0],
            }],
            laws: vec![],
            goals: vec![],
        }
    }

    #[test]
    fn a_network_grows_while_it_is_in_use() {
        let dir = tempfile::tempdir().unwrap();
        let teacher = MockTeacher::new(1).with_rule("overloaded", |row| {
            in_ring(row.number("load"), row.number("wear"))
        });
        let service = OnlineTuningService {
            shared: Arc::new(Shared {
                config: OnlineTuningConfig {
                    record_progress: true,
                    ..OnlineTuningConfig::default()
                },
                ..Arc::into_inner(service(teacher, dir.path(), false).shared).unwrap()
            }),
        };
        let (initial, mut learner) = service.start(ring_task()).unwrap();
        assert_eq!(initial.weights.shape.hidden_layers(), [1]);

        let mut rng = Rng::seeded(3);
        let mut latest = initial;
        let mut shapes = vec![latest.weights.shape];
        for _ in 0..200 {
            let inputs: Vec<_> = (0..10)
                .map(|_| vec![rng.between(0.0, 10.0), rng.between(0.0, 10.0)])
                .collect();
            latest = learner.learn(&inputs).unwrap();
            assert!(latest.weights.belongs_to(&ring_task().spec));
            if latest.weights.shape != *shapes.last().unwrap() {
                shapes.push(latest.weights.shape);
            }
        }
        assert!(shapes.len() > 3, "{shapes:?}");
        assert!(latest.weights.shape.hidden > 5, "{shapes:?}");
        assert!(latest.agreement.unwrap() > 0.93, "{latest:?}");

        // Anybody can read up on how it went.
        let progress = std::fs::read_dir(dir.path().join(".nemalite/live")).unwrap();
        let progress = progress.map(|file| std::fs::read_to_string(file.unwrap().path()).unwrap());
        assert!(
            progress
                .collect::<String>()
                .contains("from 2 → 1 → 1 to 2 → ")
        );
    }
}
