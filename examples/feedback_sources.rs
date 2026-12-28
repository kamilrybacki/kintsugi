//! What each kind of feedback is worth to a function whose description has become wrong.
//!
//! ```sh
//! cargo run --release --example feedback_sources --features online-tuning
//! ```
//!
//! The numbers in the documentation are means of ten runs: add `-- 10`.

use std::error::Error;

use compiler::adapters::{BoundProver, LocalEvalRunner, SimpleMlpTrainer};
use compiler::domain::{InputSampler, LabelSet, RawSample, Rng, Source, Task, label_of};
use compiler::services::{Attention, BuildConfig, BuildError, Builder, Built, pool, settle};
use nemalite::feedback::{Report, Verdict};
use nemalite::law::{Law, is};
use nemalite::tuning::TuningTask;
use nemalite::{EvalCase, Feature, FeatureEncode, FunctionSpec, WeightArtifact, nematic_fn};

/// Labels that a teacher has made from the description.
const LABELS: usize = 1_000;
const FRESH: usize = 50_000;

struct Ticket([f32; 4]);

impl FeatureEncode for Ticket {
    const FEATURES: &'static [Feature] = &[
        Feature::range("error_rate", 0.0, 100.0),
        Feature::range("affected_users", 0.0, 10_000.0),
        Feature::flag("mentions_outage"),
        Feature::flag("is_billing"),
    ];

    fn write(&self, out: &mut [f32]) {
        out.copy_from_slice(&self.0);
    }
}

#[nematic_fn(
    behavior = "Billing tickets are never urgent. Any other ticket is urgent if more than 40% of \
                requests fail, or if it mentions an outage and affects more than 2500 users.",
    eval_suite = [clear_cases],
    always = [never_for_billing]
)]
fn is_urgent(ticket: Ticket) -> bool;

fn never_for_billing() -> Law<bool> {
    Law::when(is("is_billing")).returns(false)
}

fn clear_cases() -> Vec<EvalCase<Ticket, bool>> {
    vec![
        EvalCase::new(Ticket([95.0, 9000.0, 1.0, 0.0]), true),
        EvalCase::new(Ticket([1.0, 50.0, 0.0, 0.0]), false),
    ]
}

fn rule(ticket: &[f32], error_rate: f32, affected_users: f32) -> bool {
    let is_outage = ticket[2] > 0.5 && ticket[1] > affected_users;
    ticket[3] < 0.5 && (ticket[0] > error_rate || is_outage)
}

fn as_described(ticket: &[f32]) -> bool {
    rule(ticket, 40.0, 2_500.0)
}

/// What really makes a ticket urgent by now.
fn in_truth(ticket: &[f32]) -> bool {
    rule(ticket, 30.0, 4_000.0)
}

fn flag(yes: bool) -> Vec<f32> {
    vec![f32::from(yes)]
}

/// Five minutes for somebody who is woken up in vain, an hour of downtime for nobody being woken up.
fn minutes_lost(ticket: &[f32], answer: bool) -> f32 {
    match (answer, in_truth(ticket)) {
        (true, false) => 5.0,
        (false, true) => 60.0,
        _ => 0.0,
    }
}

/// One team with a function that has learned from the description.
struct Team {
    task: Task,
    sampler: InputSampler,
    labels: LabelSet,
    weights: WeightArtifact,
    dice: Rng,
}

impl Team {
    fn new(task: Task, seed: u64) -> Result<Self, Box<dyn Error>> {
        let sampler = InputSampler::seeded(seed);
        let mut labels = LabelSet::default();
        for input in sampler.random(&task.spec, LABELS) {
            let urgent = flag(as_described(&input));
            labels.insert(RawSample::new(input, urgent));
        }
        Ok(Self {
            weights: build(&task, &labels)?.weights,
            task,
            sampler,
            labels,
            dice: Rng::seeded(seed),
        })
    }

    fn spec(&self) -> &FunctionSpec {
        &self.task.spec
    }

    /// Real tickets for somebody to look at. Half of them are those the function is least sure of.
    fn reviewed(&self, count: usize) -> Vec<Vec<f32>> {
        let mut unsure = self.sampler.random(self.spec(), 10 * count);
        let doubt =
            |ticket: &Vec<f32>| (chance_of_yes(self.spec(), &self.weights, ticket) - 0.5).abs();
        unsure.sort_by(|a, b| doubt(a).total_cmp(&doubt(b)));
        unsure.truncate(count / 2);
        unsure.extend(self.sampler.random(self.spec(), count - count / 2));
        unsure
    }

    fn people(&self, count: usize, source: Source) -> Vec<RawSample> {
        (self.reviewed(count).into_iter())
            .map(|input| {
                let urgent = flag(in_truth(&input));
                RawSample::new(input, urgent).by(source)
            })
            .collect()
    }

    /// A language model that knows what is urgent by now, but gets one of twenty tickets wrong.
    fn judge(&mut self, count: usize) -> Vec<RawSample> {
        (self.reviewed(count).into_iter())
            .map(|input| {
                let urgent = flag(in_truth(&input) != (self.dice.unit() < 0.05));
                RawSample::new(input, urgent).by(Source::Judge)
            })
            .collect()
    }

    /// Decisions as they come, of which it's known later what each answer would have cost.
    fn costs(&self, count: usize) -> Vec<RawSample> {
        let reports = self
            .sampler
            .random(self.spec(), count)
            .into_iter()
            .map(|input| {
                let [no, yes] = [false, true].map(|answer| minutes_lost(&input, answer));
                self.report(input, 1.0, |_| Verdict::Costs { no, yes })
            });
        reports.filter_map(|report| label_of(&report)).collect()
    }

    /// Decisions of which one in ten tries the other answer. All that is known later is how long
    /// everything took, which mostly depends on other things.
    fn scores(&mut self, count: usize) -> Result<Vec<RawSample>, Box<dyn Error>> {
        const SHARE: f32 = 0.1;
        let mut reports = Vec::new();
        for input in self.sampler.random(self.spec(), count) {
            let is_open = input[3] < 0.5;
            let tries = is_open && self.dice.unit() < SHARE;
            let chance = match (is_open, tries) {
                (false, _) => 1.0,
                (true, true) => SHARE,
                (true, false) => 1.0 - SHARE,
            };
            let usual = input[1] / 200.0 + self.dice.between(0.0, 20.0);
            let sign = if tries { -1.0 } else { 1.0 };
            reports.push(self.report(input.clone(), sign * chance, |answer| {
                Verdict::Score(-usual - minutes_lost(&input, answer))
            }));
        }
        let settled = settle(&SimpleMlpTrainer::default(), self.spec(), &reports)?;
        Ok(pool(settled.labels))
    }

    /// What the function said, or the opposite if the chance is negative.
    fn report(&self, input: Vec<f32>, chance: f32, verdict: impl Fn(bool) -> Verdict) -> Report {
        let says = chance_of_yes(self.spec(), &self.weights, &input) > 0.5;
        let answer = says == (chance > 0.0);
        Report {
            answer: flag(answer),
            chance: chance.abs(),
            verdict: verdict(answer),
            input,
        }
    }

    /// Learns from all labels it had and from these. If that isn't enough for the eval cases or the law,
    /// the function stays as it is.
    fn learn(&self, new: Vec<RawSample>) -> Result<(Measured, Option<Attention>), Box<dyn Error>> {
        let mut labels = self.labels.clone();
        for label in new {
            labels.insert(label);
        }
        match build(&self.task, &labels) {
            Ok(built) => Ok((self.measure(&built.weights), built.attention)),
            Err(BuildError::NotReady(_)) => Ok((self.measure(&self.weights), None)),
            Err(error) => Err(error.into()),
        }
    }

    fn measure(&self, weights: &WeightArtifact) -> Measured {
        let (mut wrong, mut lost) = (0.0, 0.0);
        for ticket in InputSampler::seeded(99).random(self.spec(), FRESH) {
            let answer = chance_of_yes(self.spec(), weights, &ticket) > 0.5;
            wrong += f64::from(answer != in_truth(&ticket)) / FRESH as f64;
            lost += f64::from(minutes_lost(&ticket, answer)) / FRESH as f64;
        }
        Measured { wrong, lost }
    }
}

#[derive(Clone, Copy, Default)]
struct Measured {
    wrong: f64,
    lost: f64,
}

fn build(task: &Task, labels: &LabelSet) -> Result<Built, BuildError> {
    let builder = Builder {
        trainer: &SimpleMlpTrainer::default(),
        evaluator: &LocalEvalRunner::default(),
        prover: &BoundProver::default(),
        config: BuildConfig::default(),
    };
    builder.build_watched(task, labels, &mut |_| {})
}

fn chance_of_yes(spec: &FunctionSpec, weights: &WeightArtifact, ticket: &[f32]) -> f32 {
    let values = spec.inputs.iter().zip(ticket);
    let seen: Vec<_> = values.map(|(one, &value)| one.normalize(value)).collect();
    let (mut hidden, mut answer) = (vec![0.0; weights.shape.hidden], [0.0]);
    weights.network().forward(&seen, &mut hidden, &mut answer);
    answer[0]
}

type Lesson = fn(&mut Team) -> Result<Vec<RawSample>, Box<dyn Error>>;

const LESSONS: [(&str, Lesson); 14] = [
    ("nothing new", |_| Ok(Vec::new())),
    ("100 reviewed, like any label", |t| {
        Ok(t.people(100, Source::Unsaid))
    }),
    ("400 reviewed, like any label", |t| {
        Ok(t.people(400, Source::Unsaid))
    }),
    ("50 reviewed", |t| Ok(t.people(50, Source::Person))),
    ("100 reviewed", |t| Ok(t.people(100, Source::Person))),
    ("200 reviewed", |t| Ok(t.people(200, Source::Person))),
    ("400 reviewed", |t| Ok(t.people(400, Source::Person))),
    ("100 with costs", |t| Ok(t.costs(100))),
    ("400 with costs", |t| Ok(t.costs(400))),
    ("1000 with a score", |t| t.scores(1_000)),
    ("4000 with a score", |t| t.scores(4_000)),
    ("400 by a judge", |t| Ok(t.judge(400))),
    ("50 reviewed, 400 by a judge", |t| {
        Ok([t.people(50, Source::Person), t.judge(400)].concat())
    }),
    ("100 reviewed, 400 by a judge", |t| {
        Ok([t.people(100, Source::Person), t.judge(400)].concat())
    }),
];

fn main() -> Result<(), Box<dyn Error>> {
    let teams = std::env::args()
        .nth(1)
        .map_or(Ok(1), |count| count.parse())?;
    let TuningTask {
        spec,
        eval_suite,
        laws,
        ..
    } = is_urgent::unfreeze().task();
    let task = Task::new(spec, eval_suite, laws)?;
    let mut sums = LESSONS.map(|_| (Measured::default(), Vec::new()));
    for seed in 1..=teams {
        let mut team = Team::new(task.clone(), seed)?;
        for ((_, lesson), (sum, factors)) in LESSONS.iter().zip(&mut sums) {
            let new = lesson(&mut team)?;
            let (measured, attention) = team.learn(new)?;
            sum.wrong += measured.wrong / teams as f64;
            sum.lost += measured.lost / teams as f64;
            let factor = attention.map(|one| (one.factor, one.trusted > 0));
            factors.extend(factor);
        }
    }
    println!(
        "{:<30} {:>6}  {:>12}  facts count",
        "what was learned from", "wrong", "minutes lost"
    );
    for ((name, _), (Measured { wrong, lost }, factors)) in LESSONS.iter().zip(sums) {
        let factors: Vec<_> = (factors.iter())
            .map(|(factor, judge)| format!("{factor}{}", if *judge { "+judge" } else { "" }))
            .collect();
        println!(
            "{name:<30} {:>5.2}%  {lost:>12.2}  {}",
            100.0 * wrong,
            factors.join(" ")
        );
    }
    Ok(())
}
