//! One set of labels, several goals, and what becomes of each.
//!
//! ```sh
//! cargo run --release --example goals --features online-tuning
//! ```

use std::error::Error;

use compiler::adapters::{BoundProver, LocalEvalRunner, SimpleMlpTrainer};
use compiler::domain::{FeatureRow, InputSampler, LabelSet, Measured, RawSample, Rng, Task};
use compiler::services::{BuildConfig, Builder};
use nemalite::domain::RawGoal;
use nemalite::goal::{Goal, false_alarms, mean, misses, mistakes};
use nemalite::law::{Law, is};
use nemalite::{EvalCase, Feature, FeatureEncode, WeightArtifact, encoding, nematic_fn};

const LABELS: usize = 3_000;
const FRESH: usize = 100_000;

#[derive(Clone, Copy, Debug)]
struct Ticket {
    /// In percent.
    error_rate: f32,
    affected_users: f32,
    mentions_outage: bool,
    is_billing: bool,
}

impl FeatureEncode for Ticket {
    const FEATURES: &'static [Feature] = &[
        Feature::range("error_rate", 0.0, 100.0),
        Feature::range("affected_users", 0.0, 10_000.0),
        Feature::flag("mentions_outage"),
        Feature::flag("is_billing"),
    ];

    fn write(&self, out: &mut [f32]) {
        let [outage, billing] = [self.mentions_outage, self.is_billing].map(f32::from);
        out.copy_from_slice(&[self.error_rate, self.affected_users, outage, billing]);
    }
}

// docs:declare
#[nematic_fn(
    behavior = "Is this ticket an urgent outage?",
    eval_suite = [clear_cases],
    always = [never_for_billing],
    goals = [few_overlooked, little_trouble]
)]
fn is_urgent(ticket: Ticket) -> bool;

/// Of all people hit by an urgent outage, we overlook at most one in a hundred.
fn few_overlooked() -> Goal<bool> {
    misses().weighted_by("affected_users").at_most(0.01)
}

/// Apart from that, we wake up as few people for nothing as possible.
fn little_trouble() -> Goal<bool> {
    mean(minutes_lost).minimize()
}

fn minutes_lost(ticket: FeatureRow<'_>, urgent: bool, answer: bool) -> f32 {
    match (urgent, answer) {
        // It takes longer to find out if the ticket says that there is an outage.
        (false, true) if ticket.flag("mentions_outage") => 30.0,
        (false, true) => 10.0,
        _ => 0.0,
    }
}
// docs:end

fn never_for_billing() -> Law<bool> {
    Law::when(is("is_billing")).returns(false)
}

fn clear_cases() -> Vec<EvalCase<Ticket, bool>> {
    [
        (95.0, 9000.0, true, false, true),
        (1.0, 50.0, false, false, false),
        (90.0, 9000.0, true, true, false),
    ]
    .map(
        |(error_rate, affected_users, mentions_outage, is_billing, urgent)| {
            let ticket = Ticket {
                error_rate,
                affected_users,
                mentions_outage,
                is_billing,
            };
            EvalCase::new(ticket, urgent)
        },
    )
    .into()
}

/// Tickets and what operators made of them. They agree on clear ones. Close to the line, which is at
/// 40% failed requests or at 2,500 users, it depends on who was asked.
fn asked_operators(count: usize, seed: u64) -> LabelSet {
    let spec = is_urgent::unfreeze().spec();
    let mut mood = Rng::seeded(seed);
    let mut labels = LabelSet::default();
    for input in InputSampler::seeded(seed).random(spec, count) {
        let line = 1.0 + mood.between(-0.25, 0.25) + mood.between(-0.25, 0.25);
        let ticket = FeatureRow::new(spec.inputs, &input);
        let urgent = ticket.number("error_rate") > 40.0 * line
            || ticket.flag("mentions_outage") && ticket.number("affected_users") > 2_500.0 * line;
        let urgent = urgent && !ticket.flag("is_billing");
        labels.insert(RawSample::new(input, encoding::natural(&urgent)));
    }
    labels
}

/// What the network says to tickets that nobody has shown it.
fn measure(task: &Task, weights: &WeightArtifact, goals: &[RawGoal]) -> Vec<Measured> {
    let spec = &task.spec;
    let fresh = asked_operators(FRESH, 2);
    let answered: Vec<_> = (fresh.samples())
        .map(|sample| {
            let input = sample.encode(spec).expect("a ticket").input;
            let (mut hidden, mut answer) = (vec![0.0; weights.shape.hidden], vec![0.0]);
            weights.network().forward(&input, &mut hidden, &mut answer);
            (sample, answer)
        })
        .collect();
    let measure = |goal| {
        let pairs = answered
            .iter()
            .map(|(sample, answer)| (*sample, &answer[..]));
        Measured::of(goal, spec, 0, pairs)
    };
    goals.iter().map(measure).collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    let declared = is_urgent::unfreeze().task();
    let labels = asked_operators(LABELS, 1);
    let builder = Builder {
        trainer: &SimpleMlpTrainer::default(),
        evaluator: &LocalEvalRunner::default(),
        prover: &BoundProver::default(),
        config: BuildConfig::default(),
    };
    let columns = [
        misses().weighted_by("affected_users").minimize().named(""),
        misses().minimize().named(""),
        false_alarms().minimize().named(""),
        mean(minutes_lost).minimize().named(""),
        mistakes::<bool>().minimize().named(""),
    ];

    let few_misses = || misses().at_most(0.01).named("few_misses");
    let priced = || {
        (misses() * 10.0 + false_alarms())
            .minimize()
            .named("priced")
    };
    let rows = [
        ("none", vec![]),
        ("misses at most 1%", vec![few_misses()]),
        ("10 * misses + false alarms", vec![priced()]),
        ("the two of `is_urgent`", declared.goals.clone()),
    ];
    println!("{LABELS} labels, then {FRESH} new tickets\n");
    println!("goals                        people  tickets  false   minutes  wrong");
    println!("                             missed  missed   alarms  lost     answers");
    for (name, goals) in rows {
        let task = Task::new(
            declared.spec,
            declared.eval_suite.clone(),
            declared.laws.clone(),
        )?
        .with_goals(goals)?;
        let built = builder.build_watched(&task, &labels, &mut |_| {})?;
        let [people, tickets, alarms, minutes, wrong] = measure(&task, &built.weights, &columns)
            .try_into()
            .expect("one per column");
        println!(
            "{name:<26}   {:>5.2}%  {:>5.2}%   {:>5.2}%  {:>5.2}    {:>5.2}%",
            100.0 * people.value,
            100.0 * tickets.value,
            100.0 * alarms.value,
            minutes.value,
            100.0 * wrong.value,
        );
        for goal in built.goals {
            println!("    {goal}");
        }
        if let Some(mistakes) = built.mistakes {
            let percent = |count| 100.0 * count as f64 / mistakes.labels as f64;
            let (now, before) = (mistakes.count, mistakes.without_goals);
            println!(
                "    wrong: {:.1}%, before {:.1}%",
                percent(now),
                percent(before)
            );
        }
    }
    Ok(())
}
