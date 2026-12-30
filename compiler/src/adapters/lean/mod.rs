//! Lean as a second opinion on [`BoundProver`].
//!
//! `Nemalite.lean` defines what a network computes, a checker for its laws, and a proof that the
//! checker is right. [`LeanProver::export`] appends one network and one theorem per law. The result
//! is a single file without dependencies that anyone can check with `lean file.lean`.

mod certificate;
mod syntax;

use std::fmt::Write as _;
use std::io::{self, Write as _};
use std::path::PathBuf;
use std::process::{Command, Stdio};

use nemalite::domain::{RawLaw, Shape};
use nemalite::{FunctionSpec, WeightArtifact};

use super::BoundProver;
use crate::domain::{Region, Task};
use crate::ports::{LawProver, Verdict};
use certificate::{Certificate, Tolerance};

const LIBRARY: &str = include_str!("Nemalite.lean");

/// Why there is no proof that Lean accepts.
#[derive(Debug, thiserror::Error)]
pub enum LeanError {
    #[error("cannot run `{}`: {source}", command.display())]
    Unavailable { command: PathBuf, source: io::Error },
    #[error("Lean does not accept the proof:\n{output}")]
    Rejected { output: String },
    #[error("found no proof that is simple enough for `{law}`")]
    NoProof { law: String },
    #[error(
        "Lean's part only knows networks with one hidden layer right behind the inputs, and this one is {shape}. \
         The laws are proven without Lean all the same. For a proof in Lean, give `hidden` a number"
    )]
    TooDeep { shape: Shape },
}

/// Proves laws twice: first like [`BoundProver`], then with Lean, which has to accept the proof too.
///
/// Lean works with exact fractions and only trusts its own small kernel. The theorem says that a law
/// holds for every input, even if every neuron is a little off. How far off the 32-bit code can be
/// is worked out by `Tolerance` and stated in the file; that number is not checked by Lean.
#[derive(Clone, Debug)]
pub struct LeanProver {
    command: PathBuf,
}

impl Default for LeanProver {
    /// Runs whichever `lean` is on the `PATH`.
    fn default() -> Self {
        Self::with_command("lean")
    }
}

impl LeanProver {
    pub fn with_command(command: impl Into<PathBuf>) -> Self {
        Self {
            command: command.into(),
        }
    }

    /// The network and a theorem for each law, as a Lean file that needs nothing else.
    pub fn export(task: &Task, weights: &WeightArtifact) -> Result<String, LeanError> {
        export(&task.spec, weights, task.laws())
    }

    /// Has Lean check a file made by [`export`](Self::export).
    pub fn check(&self, file: &str) -> Result<(), LeanError> {
        let unavailable = |source| LeanError::Unavailable {
            command: self.command.clone(),
            source,
        };
        let mut lean = Command::new(&self.command)
            .arg("--stdin")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(unavailable)?;
        // Lean reads everything before it prints, so writing first cannot block forever.
        let written = (lean.stdin.take().expect("stdin is piped")).write_all(file.as_bytes());
        let output = lean.wait_with_output().map_err(unavailable)?;
        if output.status.success() && written.is_ok() {
            return Ok(());
        }
        let text = [output.stdout, output.stderr].concat();
        Err(LeanError::Rejected {
            output: String::from_utf8_lossy(&text).trim().to_owned(),
        })
    }
}

impl LawProver for LeanProver {
    fn prove(
        &self,
        spec: &FunctionSpec,
        weights: &WeightArtifact,
        law: &RawLaw,
        region: &Region,
    ) -> Verdict {
        let verdict = BoundProver::default().prove(spec, weights, law, region);
        if verdict != Verdict::Proven {
            return verdict;
        }
        let laws = [(law.clone(), region.clone())];
        match export(spec, weights, &laws).and_then(|file| self.check(&file)) {
            Ok(()) => Verdict::Proven,
            Err(error) => Verdict::Rejected {
                reason: error.to_string(),
            },
        }
    }
}

fn export(
    spec: &FunctionSpec,
    weights: &WeightArtifact,
    laws: &[(RawLaw, Region)],
) -> Result<String, LeanError> {
    if weights.shape.hidden_layers().len() > 1 || weights.shape.pieces > 0 {
        let shape = weights.shape;
        return Err(LeanError::TooDeep { shape });
    }
    let tolerance = Tolerance::of(spec, weights, laws.iter().map(|(_, region)| region));
    let name = syntax::identifier(spec.name);
    let behavior = syntax::comment(spec.behavior);

    let mut file = String::from(LIBRARY);
    // Writing to a string cannot fail.
    let _ = write!(
        file,
        "\n/-! # `{path}` -/\n\nnamespace {name}\n\nopen Nemalite\n\n/-- {behavior} -/\n{network}",
        path = spec.path(),
        network = syntax::network(spec, weights, &tolerance),
    );
    for (index, (law, _)) in laws.iter().enumerate() {
        let certificates = (0..weights.shape.outputs)
            .map(|output| {
                let expected = law.expected[output] > 0.5;
                Certificate::find(spec, weights, output, expected, law, &tolerance)
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| LeanError::NoProof {
                law: law.to_string(),
            })?;
        file.push('\n');
        file.push_str(&syntax::theorem(spec, law, index + 1, &certificates));
    }
    let _ = write!(file, "\nend {name}\n");
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{LocalEvalRunner, MockTeacher, SimpleMlpTrainer};
    use crate::domain::{LabelSet, SAMPLE_SPEC as SPEC};
    use crate::ports::TeacherProvider;
    use crate::services::{BuildConfig, Builder};
    use nemalite::domain::RawCase;
    use nemalite::law::{Law, at_least, is, is_not};
    use pollster::block_on;

    fn built(laws: Vec<RawLaw>) -> (Task, WeightArtifact) {
        let case = RawCase {
            input: vec![9.0, 0.0],
            expected: vec![1.0],
        };
        let task = Task::new(SPEC, [case], laws).unwrap();
        let teacher = MockTeacher::new(1).with_rule("overloaded", |machine| {
            machine.number("load") > 6.0 && !machine.flag("idle")
        });
        let mut labels = LabelSet::default();
        labels.extend(block_on(teacher.synthesize_dataset(&SPEC, 300)).unwrap());
        let builder = Builder {
            trainer: &SimpleMlpTrainer::default(),
            evaluator: &LocalEvalRunner::default(),
            prover: &BoundProver::default(),
            config: BuildConfig::default(),
        };
        let weights = builder.build(&task, &labels).unwrap();
        (task, weights)
    }

    fn laws() -> Vec<RawLaw> {
        vec![
            Law::when(is("idle")).returns(false).into(),
            Law::when(at_least("load", 8.3))
                .and(is_not("idle"))
                .returns(true)
                .into(),
        ]
    }

    #[test]
    fn every_law_becomes_a_theorem() {
        let (task, weights) = built(laws());
        let file = LeanProver::export(&task, &weights).unwrap();
        assert!(file.contains(
            "theorem law_1 (load idle : Rat)\n    (h₁ : 1 / 2 < idle) :\n    \
             network.Answers [load, idle] [false] :="
        ));
        assert!(file.contains("\n    (h₁ : 8703181 / 1048576 ≤ load)\n    (h₂ : idle ≤ 1 / 2) :"));
    }

    /// Needs Lean: `cargo test -p compiler -- --ignored lean`.
    #[test]
    #[ignore = "needs `lean` on the PATH"]
    fn lean_accepts_true_laws_and_nothing_else() {
        let (task, weights) = built(laws());
        let lean = LeanProver::default();
        let file = LeanProver::export(&task, &weights).unwrap();
        lean.check(&file).unwrap();

        // The same proof does not fit once the network changes its mind.
        let mut other = weights.clone();
        let bias = other.params.last_mut().unwrap();
        *bias += 40.0;
        let network = |weights| {
            let tolerance = Tolerance::of(&SPEC, &weights, task.laws().iter().map(|(_, r)| r));
            syntax::network(&SPEC, &weights, &tolerance)
        };
        let forged = file.replace(&network(weights), &network(other));
        assert_ne!(file, forged);
        assert!(matches!(
            lean.check(&forged),
            Err(LeanError::Rejected { .. })
        ));
    }

    #[test]
    fn a_missing_lean_is_reported_instead_of_ignored() {
        let (task, weights) = built(laws());
        let (law, region) = &task.laws()[0];
        let verdict =
            LeanProver::with_command("/nonexistent/lean").prove(&SPEC, &weights, law, region);
        assert!(matches!(verdict, Verdict::Rejected { reason } if reason.contains("cannot run")));
    }
}
