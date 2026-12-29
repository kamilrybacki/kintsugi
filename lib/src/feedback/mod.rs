//! What became of a decision, so that a function can learn from it.
//!
//! `f::decide(input)` answers like the function itself, but the answer comes as a [`Decision`] that can
//! be told later how it went:
//!
//! ```ignore
//! let decision = is_urgent::decide(ticket);
//! if decision.answer {
//!     page_someone();
//! }
//! // Somebody looked at the ticket and knows better.
//! decision.should_have_been(true);
//! // Or: it's known by now what a no and a yes would have cost.
//! decision.cost(|answer| if answer { 5.0 } else { minutes_down * 20.0 });
//! ```
//!
//! A decision that nobody says anything about is reported as well, as soon as it's dropped. A person or
//! a language model can judge it later.
//!
//! Reports go to the [`Listener`] of this process, for example a [`FileLog`] that
//! `cargo nemalite learn` reads. If the program learns while it runs, they go to the learner, too.
//!
//! Works in every build with the `feedback` feature, also in those that can't train.

mod decider;
mod decision;
mod file_log;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::{error, fmt};

pub use decider::Decider;
pub use decision::{Decision, RecallError};
pub use file_log::{FileLog, log_header, log_row};

pub(crate) use decision::Origin;

use crate::domain::FunctionSpec;

/// Whatever went wrong in a listener or a backend.
pub type BoxError = Box<dyn error::Error + Send + Sync>;

/// What somebody said about a decision.
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    /// Nobody has said anything so far.
    Unknown,
    /// What the right answer would have been, in natural units.
    Right(Vec<f32>),
    /// What each answer would have cost, also the one that wasn't given.
    Costs {
        /// Cost of a no.
        no: f32,
        /// Cost of a yes.
        yes: f32,
    },
    /// How well it went with the answer that was given. The more the better. Nobody knows how it would
    /// have gone with the other one.
    Score(f32),
}

/// A decision and what became of it, with its types erased.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    /// The input in natural units.
    pub input: Vec<f32>,
    /// The answer that was given, in natural units.
    pub answer: Vec<f32>,
    /// How likely it was to give this answer. Below 1 only if both were possible, see
    /// `f::explore`.
    pub chance: f32,
    /// What somebody said about it.
    pub verdict: Verdict,
}

/// Hears about every decision of this process.
pub trait Listener: Send + Sync + 'static {
    /// Takes note of a decision. Called on the thread that made it, so it should be quick.
    ///
    /// Errors don't reach the caller, only [`last_error`].
    fn hear(&self, spec: &FunctionSpec, report: &Report) -> Result<(), BoxError>;
}

static LISTENER: OnceLock<Box<dyn Listener>> = OnceLock::new();
static ERRORS: AtomicU64 = AtomicU64::new(0);
static LAST_ERROR: Mutex<Option<String>> = Mutex::new(None);

/// Has all decisions of this process reported to `listener`. Call it once at startup.
pub fn install(listener: impl Listener) -> Result<(), AlreadyInstalled> {
    (LISTENER.set(Box::new(listener))).map_err(|_| AlreadyInstalled)
}

/// Decisions that the listener could not take note of.
pub fn errors() -> u64 {
    ERRORS.load(Ordering::Relaxed)
}

/// Why it could not take note of the last one of them.
pub fn last_error() -> Option<String> {
    (LAST_ERROR.lock().unwrap_or_else(PoisonError::into_inner)).clone()
}

/// A decision must never fail because of what is said about it afterwards.
fn publish(spec: &FunctionSpec, report: &Report) {
    let Some(listener) = LISTENER.get() else {
        return;
    };
    if let Err(error) = listener.hear(spec, report) {
        ERRORS.fetch_add(1, Ordering::Relaxed);
        let mut last = LAST_ERROR.lock().unwrap_or_else(PoisonError::into_inner);
        *last = Some(error.to_string());
    }
}

/// A process has one listener, and this one has it already.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlreadyInstalled;

impl fmt::Display for AlreadyInstalled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a listener for feedback is already installed")
    }
}

impl error::Error for AlreadyInstalled {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::law::{Law, at_least};
    use crate::domain::{Activation, Asked, Feature, Hidden, SpecHash};

    /// By the name of the function, because all tests share the listener.
    static HEARD: Mutex<Vec<(&str, Report)>> = Mutex::new(Vec::new());

    struct Notebook;

    impl Listener for Notebook {
        fn hear(&self, spec: &FunctionSpec, report: &Report) -> Result<(), BoxError> {
            if spec.name == "unlucky" {
                return Err("the disk is full".into());
            }
            HEARD.lock().unwrap().push((spec.name, report.clone()));
            Ok(())
        }
    }

    const fn spec(name: &'static str) -> FunctionSpec {
        const OUTPUTS: &[Feature] = &[Feature::flag("result")];
        FunctionSpec {
            hash: SpecHash::from_raw(9),
            name,
            module: "tests",
            behavior: "",
            inputs: <Load as crate::FeatureEncode>::FEATURES,
            outputs: OUTPUTS,
            activation: Activation::Sigmoid,
            asked: Asked::Values,
            hidden: Hidden::Neurons(1),
            sealed: false,
            crate_root: "",
        }
    }

    struct Load(f32);

    impl crate::FeatureEncode for Load {
        const FEATURES: &'static [Feature] = &[Feature::range("result", 0.0, 10.0)];

        fn write(&self, out: &mut [f32]) {
            out[0] = self.0;
        }
    }

    fn high(load: Load) -> bool {
        load.0 > 5.0
    }

    fn always_at_the_top() -> Law<bool> {
        Law::when(at_least("result", 9.0)).returns(true)
    }

    fn heard(name: &str) -> Vec<Report> {
        let heard = HEARD.lock().unwrap();
        let mine = heard.iter().filter(|(by, _)| *by == name);
        mine.map(|(_, report)| report.clone()).collect()
    }

    #[test]
    fn every_decision_is_reported_once() {
        static F: Decider<Load, bool> = Decider::new(spec("once"), &[], high);
        let _ = install(Notebook);
        F.decide(Load(6.0)).right();
        F.decide(Load(6.0)).wrong();
        F.decide(Load(2.0)).should_have_been(true);
        F.decide(Load(2.0))
            .cost(|answer| if answer { 5.0 } else { 80.0 });
        F.decide(Load(2.0)).cost(|_| f32::NAN);
        F.decide(Load(2.0)).scored(0.5);
        assert!(F.decide(Load(6.0)).answer);
        let verdicts: Vec<_> = heard("once").into_iter().map(|one| one.verdict).collect();
        assert_eq!(
            verdicts,
            [
                Verdict::Right(vec![1.0]),
                Verdict::Right(vec![0.0]),
                Verdict::Right(vec![1.0]),
                Verdict::Costs { no: 80.0, yes: 5.0 },
                Verdict::Unknown,
                Verdict::Score(0.5),
                Verdict::Unknown,
            ]
        );
    }

    #[test]
    fn a_decision_can_be_kept_as_text() {
        static F: Decider<Load, bool> = Decider::new(spec("kept"), &[], high);
        let _ = install(Notebook);
        let text = F.explore(Load(0.1), 0.25).keep();
        assert_eq!(heard("kept"), []);
        let recalled = F.recall(&text).unwrap();
        let (answer, chance) = (recalled.answer, if recalled.answer { 0.25 } else { 0.75 });
        recalled.scored(3.0);
        let report = Report {
            input: vec![0.1],
            answer: vec![f32::from(answer)],
            chance,
            verdict: Verdict::Score(3.0),
        };
        assert_eq!(heard("kept"), [report]);

        let refused = |text: &str| F.recall(text).unwrap_err();
        assert_eq!(refused(&text.replace("9:", "8:")), RecallError::Outdated);
        for text in ["", "9:1:0", "9:1,2:0:1", "9:1:0:0", "9:x:0:1", "z:1:0:1"] {
            assert_eq!(refused(text), RecallError::Malformed, "{text}");
        }
    }

    #[test]
    fn exploring_tries_the_other_answer_but_never_against_a_law() {
        static F: Decider<Load, bool> = Decider::new(spec("bold"), &[always_at_the_top], high);
        let tried = (0..4000).filter(|_| !F.explore(Load(6.0), 0.1).answer);
        let tried = tried.count();
        assert!((280..520).contains(&tried), "{tried}");
        assert!((0..4000).all(|_| F.explore(Load(9.5), 0.5).answer));
        assert!((0..100).all(|_| F.explore(Load(6.0), f32::NAN).answer));
    }

    #[test]
    fn a_listener_in_trouble_does_not_disturb_anybody() {
        static F: Decider<Load, bool> = Decider::new(spec("unlucky"), &[], high);
        let _ = install(Notebook);
        F.decide(Load(6.0)).right();
        assert_eq!(
            (errors(), last_error().unwrap().as_str()),
            (1, "the disk is full")
        );
    }

    #[test]
    fn logs_are_tables() {
        let folder = std::env::temp_dir().join(format!("nemalite-log-{}", std::process::id()));
        let log = FileLog::in_folder(folder.join("decisions"));
        let report = |verdict| Report {
            input: vec![2.5],
            answer: vec![1.0],
            chance: 1.0,
            verdict,
        };
        let spec = spec("logged");
        for verdict in [
            Verdict::Unknown,
            Verdict::Right(vec![0.0]),
            Verdict::Costs { no: 1.0, yes: 7.5 },
        ] {
            log.hear(&spec, &report(verdict)).unwrap();
        }
        // Another process goes on with the same file.
        let again = FileLog::in_folder(folder.join("decisions"));
        again.hear(&spec, &report(Verdict::Score(-2.0))).unwrap();
        let text = std::fs::read_to_string(log.path(&spec)).unwrap();
        assert_eq!(
            text,
            "result,given result,=result,cost of no,cost of yes,score,chance\n\
             2.5,1,,,,,1\n2.5,1,0,,,,1\n2.5,1,,1,7.5,,1\n2.5,1,,,,-2,1\n"
        );
        std::fs::remove_dir_all(folder).unwrap();
    }
}
