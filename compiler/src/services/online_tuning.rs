use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nemalite::domain::{Hidden, RawCase};
use nemalite::feedback::{Report, Verdict as Outcome};
use nemalite::tuning::{BoxError, Checkpoint, FreezeError, Learner, TuningBackend, TuningTask};
use nemalite::{SpecHash, WeightArtifact};
use pollster::block_on;

use super::balancing::standing;
use super::building::{BuildConfig, BuildError, Builder, Built};
use super::examining::examine;
use super::live_growth::LiveGrowth;
use super::settling::{pool, settle};
use super::weighing::base_weights;
use crate::domain::{
    EvalSuite, History, LabelSet, Progress, RawSample, ReplayBuffer, Rng, Source, Task,
    TrainingSession, label_of,
};
use crate::ports::{
    ArtifactStore, EvalRunner, LawProver, ModelTrainer, Provenance, TeacherProvider, Verdict,
};

/// Live inputs that count for the agreement with the teacher.
const RECENT: usize = 500;
/// Most live inputs two sets of weights are compared on.
const MAX_HELD_OUT: usize = 500;

/// How much shadow mode remembers, what it writes down, and when it freezes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnlineTuningConfig {
    /// Labelled live inputs the network keeps training on between freezes.
    pub replay_capacity: usize,
    /// Write live inputs and their labels to `.seams/labels/` when freezing, so that anyone can
    /// review them and reproduce the weights.
    ///
    /// Off by default: live inputs may contain things that do not belong into a repository.
    pub record_labels: bool,
    /// Live labels to remember for freezing. The oldest ones are forgotten first. Labels from
    /// `.seams/labels/` don't count and are never forgotten.
    ///
    /// More labels take more memory and make freezing slower.
    pub label_capacity: usize,
    /// Try to freeze whenever this many new labels have come in, starting with the first ones.
    ///
    /// New weights replace the old ones only if they pass every eval case, keep every law and agree
    /// with the teacher more often on the newest labels, which they were not trained on. If they have
    /// learned from new feedback, agreeing as often is enough. From then on they answer calls of the
    /// plain function.
    pub freeze_every: Option<usize>,
    /// Wait until so many percent of all labels are new, if that is more than `freeze_every`. A function
    /// that knows little learns fast that way, and one that knows a lot doesn't keep the machine busy.
    pub freeze_after_growth: usize,
    /// Write down what becomes of decisions, and go on from there after a restart. As many as
    /// `label_capacity` are kept, in `.seams/decisions/`, which Git ignores. They contain live inputs.
    pub remember_decisions: bool,
    /// Percent of the questions that the teacher has to answer like people do before anybody listens to
    /// it as a judge of decisions that nobody else has said anything about. 101 for no judge at all.
    ///
    /// The questions are the eval cases, and later also what the program was told about decisions.
    pub judge_passes_at: usize,
    /// Write scores to `.seams/live/` for `cargo nemalite watch`. They don't contain any inputs.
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
            freeze_after_growth: 10,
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
    fn build(&self, task: &Task, labels: &LabelSet) -> Result<Built, FreezeError> {
        let builder = Builder {
            trainer: &self.trainer,
            evaluator: &self.evaluator,
            prover: &self.prover,
            config: self.config.build,
        };
        (builder.build_watched(task, labels, &mut |_| {})).map_err(|error| match error {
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

    /// What the scores of all decisions say, one label for each.
    fn settled(&self, task: &Task) -> Result<Vec<RawSample>, BoxError> {
        let scores = (self.history().get(&task.spec.hash)).map(History::scores);
        let settled = settle(&self.trainer, &task.spec, &scores.unwrap_or_default())?;
        Ok(settled.labels)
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
            replay.push(task.overrule(sample).encode(&task.spec)?);
        }
        let mut known = labels.len();
        let mut history = History::new(labels, config.label_capacity);
        if config.remember_decisions {
            for report in store.recall(&task.spec, config.label_capacity)? {
                if let Some(label) = label_of(&report) {
                    replay.push(task.overrule(&label).encode(&task.spec)?);
                    history.push(label);
                    known += 1;
                } else if matches!(report.verdict, Outcome::Score(_)) {
                    history.push_score(report);
                    known += 1;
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
            task,
            session: TrainingSession::new(weights, rng),
            replay,
            samples: 0,
            recent: VecDeque::new(),
            known,
            since_attempt,
            facts_since_attempt: since_attempt,
            scores_since_attempt: 0,
            judge: Judge::default(),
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
        let labels = (self.shared.history().get(&task.spec.hash)).map(History::labels);
        let mut labels = labels.ok_or(FreezeError::NotStarted)?;
        for label in pool((self.shared.settled(&task)).map_err(FreezeError::Failed)?) {
            labels.insert(label);
        }
        if labels.is_empty() {
            return Err(FreezeError::NotStarted);
        }
        let built = self.shared.build(&task, &labels)?;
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
    judge: Judge,
    /// Number of samples at which to note progress again.
    next_note: u64,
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
    ///
    /// Whatever comes out was trained on older labels only, so that the newest ones can tell whether
    /// it is better than the weights in use.
    fn try_to_freeze(&self) -> Result<(Option<WeightArtifact>, String), BoxError> {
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
        let built = match shared.build(task, &labels) {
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
            for report in reports.iter().filter(|one| one.verdict != Outcome::Unknown) {
                self.shared.store.remember(&self.task.spec, report)?;
            }
        }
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
        self.facts_since_attempt += labels.iter().filter(|one| one.source.is_fact()).count();
        self.scores_since_attempt += scores;
        for sample in &labels {
            let sample = std::slice::from_ref(sample);
            let agreement = shared.agreement(&self.task, &self.session.weights, sample)?;
            if self.recent.len() == RECENT {
                self.recent.pop_front();
            }
            self.recent.push_back(agreement == 1.0);
        }
        let new = (labels.iter())
            .map(|sample| self.task.overrule(sample).encode(&spec))
            .collect::<Result<Vec<_>, _>>()?;
        if let Some((growth, _)) = &mut self.growth {
            growth.test(&self.session, &new);
        }
        let mut note = |what: String| {
            event = Some(match event.take() {
                Some(before) => format!("{before}; {what}"),
                None => what,
            });
        };
        if !new.is_empty() {
            for sample in new {
                self.replay.push(sample);
            }
            if let Some(history) = shared.history().get_mut(&spec.hash) {
                for sample in labels {
                    history.push(sample);
                }
            }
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
        let enough = (shared.config.freeze_every)
            .map(|every| every.max(self.known * shared.config.freeze_after_growth / 100));
        if enough.is_some_and(|enough| since_attempt >= enough.max(1)) {
            let outcome = self.try_to_freeze();
            // Also after an error, or every single step would run into it.
            (self.since_attempt, self.scores_since_attempt) = (0, 0);
            self.facts_since_attempt = 0;
            let (frozen, what) = outcome?;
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
            assert!(!dir.path().join(".seams/labels").exists());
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
        assert!(frozen.len() > 5, "{}", frozen.len());
        assert!(wrong(frozen.last().unwrap(), 5.0) < 0.03);
        let store = FsArtifactStore::rooted_at(dir.path());
        assert_eq!(store.recall(&SAMPLE_SPEC, 1_000).unwrap().len(), 200);

        // Killed while it was writing the last line.
        let logs = std::fs::read_dir(dir.path().join(".seams/decisions")).unwrap();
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
        let progress = std::fs::read_dir(dir.path().join(".seams/live")).unwrap();
        let progress = progress.map(|file| std::fs::read_to_string(file.unwrap().path()).unwrap());
        assert!(
            progress
                .collect::<String>()
                .contains("from 2 → 1 → 1 to 2 → ")
        );
    }
}
