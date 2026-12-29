//! A program that starts out knowing nothing, learns from what it's told, and remembers it.
//!
//! ```sh
//! cargo run --release --example self_learning --features online-tuning
//! cargo run --release --example self_learning --features online-tuning   # goes on where it was
//! ```

use std::error::Error;
use std::path::PathBuf;

use compiler::domain::Rng;
// docs:program
use nemalite::law::{Law, is};
use nemalite::{EvalCase, Features, nematic_fn};

#[derive(Clone, Copy, Debug, Features)]
struct Job {
    #[range(0.0..=500.0)]
    megabytes: f32,
    #[range(0..=10)]
    attempts: u8,
    network: Network,
    is_payment: bool,
}

#[derive(Clone, Copy, Debug, Features)]
enum Network {
    Good,
    Slow,
    Down,
}

/// What to do with a job that has failed.
#[derive(Clone, Copy, Debug, Features, PartialEq)]
enum Next {
    Retry,
    Wait,
    GiveUp,
}

#[nematic_fn(
    behavior = "What to do with a job that has failed.",
    eval_suite = [obvious],
    always = [payments_are_never_repeated]
)]
fn next(job: Job) -> Next;

fn payments_are_never_repeated() -> Law<Next> {
    Law::when(is("is_payment")).returns(Next::GiveUp)
}
// docs:end

fn obvious() -> Vec<EvalCase<Job, Next>> {
    let job = |megabytes, attempts, network| Job {
        megabytes,
        attempts,
        network,
        is_payment: false,
    };
    vec![
        EvalCase::new(job(1.0, 0, Network::Good), Next::Retry),
        EvalCase::new(job(1.0, 0, Network::Down), Next::Wait),
        EvalCase::new(job(400.0, 10, Network::Slow), Next::GiveUp),
    ]
}

/// Nobody has ever written this down. It only shows in what works out.
fn what_works(job: &Job) -> Next {
    let patience = match job.network {
        Network::Good => 6,
        Network::Slow if job.megabytes > 200.0 => 1,
        Network::Slow | Network::Down => 4,
    };
    match job.network {
        _ if job.is_payment || job.attempts > patience => Next::GiveUp,
        Network::Down => Next::Wait,
        Network::Slow if job.megabytes > 50.0 => Next::Wait,
        Network::Good | Network::Slow => Next::Retry,
    }
}

fn failed_job(rng: &mut Rng) -> Job {
    Job {
        megabytes: rng.between(0.0, 500.0),
        attempts: rng.below(11) as u8,
        network: [Network::Good, Network::Slow, Network::Down][rng.below(3)],
        is_payment: rng.unit() < 0.1,
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let folder = std::env::args().nth(1).map(PathBuf::from);
    let folder = folder.unwrap_or_else(|| std::env::temp_dir().join("nemalite-self-learning"));
    let runs = folder.join("runs");
    let run = std::fs::read_to_string(&runs).map_or(1, |text| text.len() as u64 + 1);
    println!(
        "Run {run}. Everything it learns is in {}.\n",
        folder.display()
    );

    // docs:learn
    compiler::learn_in(&folder)?;
    // docs:end

    println!("decisions  wrong in the last 200");
    let mut rng = Rng::seeded(run);
    let mut wrong = 0;
    for count in 1..=1_000_u64 {
        let job = failed_job(&mut rng);
        let best = what_works(&job);
        // docs:decide
        let decision = next::decide(job);
        let right = decision.answer == best;
        decision.should_have_been(best);
        // docs:end
        wrong += u32::from(!right);
        assert!(right || !job.is_payment, "a law was broken");
        while next::unfreeze().stats().is_none_or(|s| s.samples < count) {
            std::thread::yield_now();
        }
        if count % 200 == 0 {
            println!("{count:>9}  {:>20.1}%", f64::from(wrong) / 2.0);
            wrong = 0;
        }
    }
    std::fs::write(runs, ".".repeat(run as usize))?;
    Ok(())
}
