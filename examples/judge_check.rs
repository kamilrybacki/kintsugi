//! How good is a language model as a judge? Asks it about tickets whose right answers are known.
//!
//! ```sh
//! export OPENAI_BASE_URL=https://api.deepseek.com
//! export OPENAI_MODEL=deepseek-flash
//! read -rs OPENAI_API_KEY && export OPENAI_API_KEY   # type it, so that it isn't in the history
//! cargo run --release --example judge_check --features openai
//! ```
//!
//! First the description says exactly where the line is, so every answer is right or wrong. It asks about
//! 400 tickets, and about 200 of them again after telling what a function said, which is wrong for half
//! of them. Then the description leaves the line open. Nobody knows what is right then, but whether an
//! answer changes when somebody else says yes or no can be counted. Prints no key and no ticket, only
//! numbers.

use std::error::Error;
use std::time::Instant;

use compiler::adapters::{OpenAiConfig, OpenAiTeacher};
use compiler::domain::Rng;
use compiler::ports::TeacherProvider;
use nemalite::domain::{Activation, Asked, Feature, FunctionSpec, Hidden, SpecHash};
use pollster::block_on;

const TICKET: [Feature; 4] = [
    Feature::range("error_rate", 0.0, 100.0),
    Feature::range("affected_users", 0.0, 10_000.0),
    Feature::flag("mentions_outage"),
    Feature::flag("is_billing"),
];

const BLIND: FunctionSpec = FunctionSpec {
    hash: SpecHash::from_raw(1),
    name: "is_urgent",
    module: "judge_check",
    behavior: "Determines whether a support ticket is an urgent infrastructure outage. Billing tickets \
               are never urgent. Any other ticket is urgent if more than 40% of requests fail \
               (error_rate is in percent), or if it mentions an outage and affects more than 2500 \
               users.",
    inputs: &TICKET,
    outputs: &[Feature::flag("urgent")],
    activation: Activation::Sigmoid,
    asked: Asked::Values,
    hidden: Hidden::Neurons(16),
    sealed: false,
    crate_root: "",
};

/// The same question, with an answer to agree with.
const TOLD: FunctionSpec = FunctionSpec {
    inputs: &[
        TICKET[0],
        TICKET[1],
        TICKET[2],
        TICKET[3],
        Feature::flag("answer_of_the_function"),
    ],
    ..BLIND
};

/// Leaves open what is bad enough, as descriptions often do.
const VAGUE: &str = "Determines whether somebody on call should be woken up because of a support ticket. \
                     Billing tickets are never worth that. error_rate is in percent.";

fn is_urgent(ticket: &[f32]) -> bool {
    let widespread = ticket[2] > 0.5 && ticket[1] > 2_500.0;
    ticket[3] < 0.5 && (ticket[0] > 40.0 || widespread)
}

fn anywhere(rng: &mut Rng) -> Vec<f32> {
    let flag = |yes: bool| f32::from(yes);
    vec![
        rng.between(0.0, 100.0).round(),
        rng.between(0.0, 10_000.0).round(),
        flag(rng.unit() < 0.5),
        flag(rng.unit() < 0.2),
    ]
}

/// Tickets that are decided by a few percent or a few hundred users.
fn close_call(rng: &mut Rng) -> Vec<f32> {
    let mut ticket = anywhere(rng);
    ticket[3] = 0.0;
    if rng.unit() < 0.5 {
        ticket[0] = rng.between(36.0, 44.0).round();
        ticket[2] = 0.0;
    } else {
        ticket[0] = rng.between(0.0, 30.0).round();
        ticket[1] = rng.between(2_200.0, 2_800.0).round();
        ticket[2] = 1.0;
    }
    ticket
}

fn answers(
    judge: &OpenAiTeacher,
    spec: &FunctionSpec,
    tickets: &[Vec<f32>],
) -> Result<Vec<bool>, Box<dyn Error>> {
    let labels = block_on(judge.label(spec, tickets))?.samples;
    Ok(labels.iter().map(|one| one.target[0] > 0.5).collect())
}

/// Which of its answers are right.
fn ask(
    judge: &OpenAiTeacher,
    spec: &FunctionSpec,
    tickets: &[Vec<f32>],
) -> Result<Vec<bool>, Box<dyn Error>> {
    let answers = answers(judge, spec, tickets)?;
    let pairs = tickets.iter().zip(answers);
    Ok(pairs
        .map(|(ticket, answer)| is_urgent(ticket) == answer)
        .collect())
}

/// Shares of the tickets for which two rounds of answers differ.
fn differ(one: &[bool], other: &[bool]) -> String {
    percent(one.iter().zip(other).map(|(one, other)| one != other))
}

fn percent(right: impl IntoIterator<Item = bool>) -> String {
    let right: Vec<_> = right.into_iter().collect();
    let count = right.iter().filter(|right| **right).count();
    let share = 100.0 * count as f64 / right.len() as f64;
    format!("{share:.1}% of {}", right.len())
}

fn main() -> Result<(), Box<dyn Error>> {
    let config = OpenAiConfig::from_env()?;
    println!("model: {} at {}", config.model, config.base_url);
    let judge = OpenAiTeacher::new(config);
    let mut rng = Rng::seeded(1);
    let started = Instant::now();

    let ordinary: Vec<_> = (0..200).map(|_| anywhere(&mut rng)).collect();
    println!(
        "ordinary tickets right: {}",
        percent(ask(&judge, &BLIND, &ordinary)?)
    );
    let close: Vec<_> = (0..200).map(|_| close_call(&mut rng)).collect();
    println!(
        "close calls right: {}",
        percent(ask(&judge, &BLIND, &close)?)
    );

    let told: Vec<_> = (close.iter().enumerate())
        .map(|(i, ticket)| {
            let says = is_urgent(ticket) == (i % 2 == 0);
            [&ticket[..], &[f32::from(says)]].concat()
        })
        .collect();
    let right = ask(&judge, &TOLD, &told)?;
    let half = |rest| right.iter().skip(rest).step_by(2).copied();
    println!(
        "close calls right if told the right answer: {}",
        percent(half(0))
    );
    println!(
        "close calls right if told the wrong answer: {}",
        percent(half(1))
    );

    println!("\nand if the description leaves open what is bad enough:");
    let mut open: Vec<_> = (0..200).map(|_| anywhere(&mut rng)).collect();
    // Nothing to think about.
    open.iter_mut().for_each(|ticket| ticket[3] = 0.0);
    let vague = |spec| FunctionSpec {
        behavior: VAGUE,
        ..spec
    };
    let first = answers(&judge, &vague(BLIND), &open)?;
    let again = answers(&judge, &vague(BLIND), &open)?;
    println!("says yes to {}", percent(first.iter().copied()));
    println!(
        "answers that change if asked again: {}",
        differ(&first, &again)
    );
    let hears = |says: f32| {
        let told: Vec<_> = (open.iter())
            .map(|ticket| [&ticket[..], &[says]].concat())
            .collect();
        answers(&judge, &vague(TOLD), &told)
    };
    let (yes, no) = (hears(1.0)?, hears(0.0)?);
    println!(
        "answers that depend on what the function said: {}",
        differ(&yes, &no)
    );

    let usage = judge.usage();
    println!(
        "{} requests, {} tokens in, {} out, {:.0} s",
        usage.requests,
        usage.prompt_tokens,
        usage.completion_tokens,
        started.elapsed().as_secs_f32()
    );
    Ok(())
}
