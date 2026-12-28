//! Usage: spam <file with one `ham<TAB>text` or `spam<TAB>text` per line>

use std::time::Instant;

// docs:fingerprint
use nemalite::{EvalCase, nematic_fn};

const BUCKETS: usize = 512;
type Fingerprint = [f32; BUCKETS];

/// Marks which words occur. Every word gets one of 512 slots by its hash.
fn fingerprint(text: &str) -> Fingerprint {
    let mut slots = [0.0; BUCKETS];
    for word in text.to_lowercase().split(|c: char| !c.is_alphanumeric()) {
        // Phone numbers and prizes: how long they are says enough.
        let word = match word.contains(|c: char| c.is_ascii_digit()) {
            true => format!("#{}", word.len()),
            false => word.to_owned(),
        };
        let hash = word.bytes().fold(0x811c_9dc5_u32, |hash, byte| {
            (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
        });
        slots[hash as usize % BUCKETS] = 1.0;
    }
    // Long messages shouldn't count for more than short ones.
    let words = slots.iter().sum::<f32>();
    slots.map(|slot| slot / words.sqrt() * 4.0)
}

#[nematic_fn(
    behavior = "Determines whether a text message is spam.",
    eval_suite = [obvious_spam, everyday_messages],
    hidden = 8
)]
fn is_spam(message: Fingerprint) -> bool;
// docs:end

#[allow(dead_code)]
fn inbox(messages: Vec<String>) -> Vec<String> {
    // docs:spam_call
    messages
        .into_iter()
        .filter(|text| !is_spam(fingerprint(text)))
        .collect()
    // docs:end
}

fn cases(texts: &[&str], spam: bool) -> Vec<EvalCase<Fingerprint, bool>> {
    (texts.iter())
        .map(|text| EvalCase::new(fingerprint(text), spam))
        .collect()
}

fn obvious_spam() -> Vec<EvalCase<Fingerprint, bool>> {
    cases(
        &[
            "WINNER!! You have won a £1000 cash prize. Call 09061701461 now",
            "FREE ringtone! Text TONE to 80086 to claim. 150p per msg",
        ],
        true,
    )
}

fn everyday_messages() -> Vec<EvalCase<Fingerprint, bool>> {
    cases(
        &[
            "Running ten minutes late, sorry. Order without me",
            "Can you pick up some milk on the way home?",
        ],
        false,
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("which file?")?;
    // docs:spam
    use compiler::{adapters::*, domain::*, ports::*, services::*};

    let file = std::fs::read_to_string(path)?;
    let mut messages: Vec<RawSample> = (file.lines())
        .filter_map(|line| line.split_once('\t'))
        .map(|(kind, text)| {
            RawSample::new(fingerprint(text), [f32::from(kind == "spam")])
        })
        .collect();
    Rng::seeded(1).shuffle(&mut messages);
    let (unseen, known) = messages.split_at(messages.len() / 5);

    let mut labels = LabelSet::default();
    labels.extend(Dataset::new(known.to_vec()));

    let declared = is_spam::unfreeze().task();
    let task = Task::new(declared.spec, declared.eval_suite, declared.laws)?;
    let builder = Builder {
        trainer: &SimpleMlpTrainer::default(),
        evaluator: &LocalEvalRunner::default(),
        prover: &BoundProver::default(),
        config: BuildConfig::default(),
    };
    let weights = builder.build(&task, &labels)?;

    let provenance = Provenance {
        labels: labels.len(),
        eval_cases: task.suite.cases().len(),
        laws: 0,
    };
    FsArtifactStore::new().save(&task.spec, &weights, provenance)?;
    // docs:end
    let started = Instant::now();
    builder.build(&task, &labels)?;
    println!("trained on {} in {:?}", labels.len(), started.elapsed());

    let judge = |samples: &[RawSample]| {
        let cases = samples.iter().map(|sample| nemalite::domain::RawCase {
            input: sample.input.clone(),
            expected: sample.target.clone(),
        });
        let suite = EvalSuite::new(&task.spec, cases).unwrap();
        let report =
            LocalEvalRunner::default().evaluate(&task.spec, &weights, &suite);
        let blocked = report.failures.iter().filter(|f| f.expected[0] == 0.0);
        let blocked = blocked.count();
        (report.failures.len() - blocked, blocked)
    };
    let spam = unseen.iter().filter(|m| m.target[0] == 1.0).count();
    let (missed, blocked) = judge(unseen);
    println!(
        "{} unseen: {spam} spam, {missed} missed; {} normal, {blocked} blocked; {:.1}% right",
        unseen.len(),
        unseen.len() - spam,
        100.0 - (missed + blocked) as f32 / unseen.len() as f32 * 100.0
    );
    println!("{} bytes", weights.to_bytes().len());
    Ok(())
}
