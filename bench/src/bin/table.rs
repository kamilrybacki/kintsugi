//! Lets Nemalite learn from one table and answer the rows of others.
//!
//! ```sh
//! cargo run --release -p bench --bin table -- <learn.csv> <ask.csv> [<ask.csv> ..] > answers.csv
//! ```
//!
//! It does what `cargo nemalite freeze` does, with the same settings. Each line of the output has the probability
//! of every class. The last line on the other channel says how long it took and how big it got. More can be asked
//! for:
//!
//! | Variable | Meaning |
//! |---|---|
//! | `HIDDEN=auto` | the network finds its own size |
//! | `SOURCE=metric` | where the labels come from, as in a label file |
//! | `MISSES=0.05` | a goal: at most this share of misses. `ON_AVERAGE=1` makes it less strict |
//! | `LAW="x3>=0.5,x7<=12,yes"` | a law, for tables with two classes |
//! | `SAVE=weights.bin` | keeps the weights |
//!
//! If the first column is called `from`, it has the origins of the rows.

use std::time::Instant;

use bench::{Failure, Table, WithoutCases, hidden, one_hot};
use compiler::adapters::{BoundProver, SimpleMlpTrainer};
use compiler::domain::{LabelSet, RawSample, Source, Task};
use compiler::services::{BuildConfig, Builder};
use nemalite::domain::{Feature, FeatureRow, RawCase, RawGoal, RawLaw};
use nemalite::goal::misses;
use nemalite::inference;
use nemalite::law::{Condition, Law, at_least, at_most};

fn law(text: &str) -> Result<RawLaw, Failure> {
    let mut parts: Vec<_> = text.split(',').collect();
    let answer = parts.pop() == Some("yes");
    let condition = |part: &str| -> Result<Condition, Failure> {
        let name = |name: &str| -> &'static str { name.to_owned().leak() };
        if let Some((input, value)) = part.split_once(">=") {
            Ok(at_least(name(input), value.parse()?))
        } else if let Some((input, value)) = part.split_once("<=") {
            Ok(at_most(name(input), value.parse()?))
        } else if let Some(input) = part.strip_prefix('!') {
            Ok(nemalite::law::is_not(name(input)))
        } else {
            Ok(nemalite::law::is(name(part)))
        }
    };
    let mut conditions = parts.into_iter().map(condition);
    let first = Law::when(conditions.next().ok_or("a law without a condition")??);
    let law = conditions.try_fold(first, |law, one| one.map(|one| law.and(one)))?;
    Ok(law.returns(answer).into())
}

/// The two cases that a task needs must not contradict the law.
fn agree(cases: &mut [RawCase], law: &RawLaw, inputs: &'static [Feature]) {
    for case in cases {
        let row = FeatureRow::new(inputs, &case.input);
        if law.conditions.iter().all(|condition| row.meets(condition)) {
            case.expected.clone_from(&law.expected);
        }
    }
}

fn goals() -> Result<Vec<RawGoal>, Failure> {
    let Ok(limit) = std::env::var("MISSES") else {
        return Ok(Vec::new());
    };
    let goal = misses().at_most(limit.parse()?);
    let goal = match std::env::var("ON_AVERAGE") {
        Ok(_) => goal.on_average(),
        Err(_) => goal,
    };
    Ok(vec![goal.named("few_misses")])
}

fn main() -> Result<(), Failure> {
    let mut paths = std::env::args().skip(1);
    let table = Table::read(&paths.next().ok_or("which table?")?)?;
    let spec = table.spec(hidden()?);
    let law = std::env::var("LAW").ok().map(|text| law(&text));
    let (law, mut cases) = (law.transpose()?, table.cases());
    if let Some(law) = &law {
        agree(&mut cases, law, spec.inputs);
    }
    let task = Task::new(spec, cases, law)?.with_goals(goals()?)?;
    let source = match std::env::var("SOURCE") {
        Ok(name) => Source::from_name(&name).ok_or("no such source")?,
        Err(_) => Source::Unsaid,
    };
    let mut labels = LabelSet::default();
    for (i, row) in table.rows.iter().enumerate() {
        let input = &row[..table.inputs.len()];
        let right = one_hot(table.class_of(row), spec.outputs.len());
        let label = RawSample::new(input, right).by(source);
        labels.observe(match table.origins.get(i) {
            Some(origin) => label.of(origin),
            None => label,
        });
    }

    let builder = Builder {
        trainer: &SimpleMlpTrainer::default(),
        evaluator: &WithoutCases,
        prover: &BoundProver::default(),
        config: BuildConfig::default(),
    };
    let start = Instant::now();
    let built = builder.build_watched(&task, &labels, &mut |_| {})?;
    let seconds = start.elapsed().as_secs_f64();
    let weights = built.weights;
    if let Ok(path) = std::env::var("SAVE") {
        std::fs::write(path, weights.to_bytes())?;
    }

    let network = weights.network();
    let (mut hidden, mut answer) = (
        vec![0.0; weights.shape.hidden],
        vec![0.0; spec.outputs.len()],
    );
    for path in paths {
        for row in Table::read(&path)?.rows {
            let input: Vec<_> = (spec.inputs.iter().zip(&row))
                .map(|(feature, &value)| feature.normalize(value))
                .collect();
            network.forward(&input, &mut hidden, &mut answer);
            let all = match answer[..] {
                [yes] => vec![1.0 - yes, yes],
                _ => answer.clone(),
            };
            let all: Vec<_> = all.iter().map(|one| format!("{one:.7}")).collect();
            println!("{}", all.join(","));
        }
    }
    let bytes = inference::HEADER_LEN + 4 * weights.params.len();
    let goals: Vec<_> = built.goals.iter().map(ToString::to_string).collect();
    eprintln!(
        "{seconds:.4},{bytes},{},{}",
        weights.shape,
        goals.join("; ")
    );
    Ok(())
}
