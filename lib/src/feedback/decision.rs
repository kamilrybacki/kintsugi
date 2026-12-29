use std::fmt;
use std::hash::{BuildHasher, RandomState};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{Report, Verdict, publish};
use crate::domain::{FunctionSpec, RawLaw, SpecHash};
use crate::encoding::{FeatureDecode, natural};

/// The function that made a decision.
pub(crate) trait Origin: Sync {
    fn spec(&self) -> &FunctionSpec;

    /// Learns from a report right away, if this process does that.
    fn learn(&self, _report: Report) {}
}

/// An answer that can be told how it went. Get one with `f::decide(input)`.
///
/// Say it once, with one of the methods. If it's dropped before that, it is reported with
/// [`Verdict::Unknown`].
pub struct Decision<O: 'static> {
    /// What the function says.
    pub answer: O,
    origin: &'static dyn Origin,
    /// `None` once it has been told.
    report: Option<Report>,
}

impl<O: FeatureDecode> Decision<O> {
    pub(crate) fn new(origin: &'static dyn Origin, input: Vec<f32>, answer: O) -> Self {
        let report = Report {
            input,
            answer: natural(&answer),
            chance: 1.0,
            verdict: Verdict::Unknown,
        };
        Self {
            answer,
            origin,
            report: Some(report),
        }
    }

    /// The answer was right. Worth saying, too: a function that only hears of its mistakes takes them
    /// for the rule.
    pub fn right(self) {
        let verdict = self.report.as_ref().map(|report| report.answer.clone());
        self.tell(Verdict::Right(verdict.unwrap_or_default()));
    }

    /// What the right answer would have been, whether or not it's the one that was given.
    pub fn should_have_been(self, right: O) {
        self.tell(Verdict::Right(natural(&right)));
    }

    /// The decision as a short text, for when it takes hours until somebody knows how it went. Store it
    /// next to whatever the decision was about, and give it to `f::recall(text)` later, in this
    /// process or in another one.
    ///
    /// It contains the input and isn't signed, so keep it where only your program can change it. Nothing
    /// is reported until the recalled decision is.
    #[must_use = "without the text nobody can say anything about the decision anymore"]
    pub fn keep(mut self) -> String {
        let report = self.report.take().expect("nobody has told it anything");
        let list = |values: &[f32]| {
            let values: Vec<_> = values.iter().map(f32::to_string).collect();
            values.join(",")
        };
        format!(
            "{}:{}:{}:{}",
            self.origin.spec().hash,
            list(&report.input),
            list(&report.answer),
            report.chance
        )
    }

    pub(crate) fn recall(origin: &'static dyn Origin, text: &str) -> Result<Self, RecallError> {
        let spec = origin.spec();
        let list = |text: &str| -> Result<Vec<f32>, _> {
            let values = text.split(',').map(str::parse);
            values
                .collect::<Result<_, _>>()
                .map_err(|_| RecallError::Malformed)
        };
        let parts: Vec<_> = text.trim().split(':').collect();
        let [hash, input, answer, chance] = parts.as_slice() else {
            return Err(RecallError::Malformed);
        };
        let hash = u64::from_str_radix(hash, 16).map_err(|_| RecallError::Malformed)?;
        if SpecHash::from_raw(hash) != spec.hash {
            return Err(RecallError::Outdated);
        }
        let (input, answer) = (list(input)?, list(answer)?);
        let chance: f32 = chance.parse().map_err(|_| RecallError::Malformed)?;
        let fits = input.len() == spec.inputs.len() && answer.len() == spec.outputs.len();
        if !fits || !(chance > 0.0 && chance <= 1.0) {
            return Err(RecallError::Malformed);
        }
        Ok(Self {
            answer: O::read(&answer),
            origin,
            report: Some(Report {
                input,
                answer,
                chance,
                verdict: Verdict::Unknown,
            }),
        })
    }
}

impl Decision<bool> {
    /// The other answer would have been right.
    pub fn wrong(self) {
        let right = !self.answer;
        self.should_have_been(right);
    }

    /// What a yes and what a no would have cost, by now that it's known. The function learns to give
    /// the cheaper answer, and the bigger the difference, the more it matters.
    ///
    /// Any unit will do, minutes or euros, as long as it's always the same one. Something that isn't a
    /// finite number says nothing.
    pub fn cost(self, of: impl Fn(bool) -> f32) {
        let (no, yes) = (of(false), of(true));
        let is_known = no.is_finite() && yes.is_finite();
        self.tell(if is_known {
            Verdict::Costs { no, yes }
        } else {
            Verdict::Unknown
        });
    }

    /// How well it went, if nobody can tell how it would have gone with the other answer. The more the
    /// better.
    ///
    /// Only counts for decisions of `f::explore`, which sometimes tries the other answer: without that
    /// there is nothing to compare with. If you can, use [`cost`](Self::cost), which needs far fewer
    /// decisions.
    pub fn scored(self, score: f32) {
        self.tell(if score.is_finite() {
            Verdict::Score(score)
        } else {
            Verdict::Unknown
        });
    }

    /// Tries the other answer with this chance, unless a law says what the answer is.
    pub(crate) fn exploring(mut self, laws: &[RawLaw], share: f32) -> Self {
        let share = if share > 0.0 { share.min(0.5) } else { 0.0 };
        let inputs = self.origin.spec().inputs;
        let report = self.report.as_mut().expect("nobody has told it anything");
        if share == 0.0 || laws.iter().any(|law| law.covers(inputs, &report.input)) {
            return self;
        }
        let is_other = throw_dice() < share;
        report.chance = if is_other { share } else { 1.0 - share };
        if is_other {
            self.answer = !self.answer;
            report.answer = natural(&self.answer);
        }
        self
    }
}

impl<O> Decision<O> {
    fn tell(mut self, verdict: Verdict) {
        self.settle(verdict);
    }

    fn settle(&mut self, verdict: Verdict) {
        let Some(mut report) = self.report.take() else {
            return;
        };
        report.verdict = verdict;
        publish(self.origin.spec(), &report);
        self.origin.learn(report);
    }
}

impl<O> Drop for Decision<O> {
    fn drop(&mut self) {
        self.settle(Verdict::Unknown);
    }
}

impl<O: fmt::Debug> fmt::Debug for Decision<O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decision")
            .field("function", &self.origin.spec().name)
            .field("answer", &self.answer)
            .field("report", &self.report)
            .finish()
    }
}

/// Why a text can't be turned back into a decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecallError {
    /// It isn't what [`Decision::keep`] has written.
    Malformed,
    /// The function was declared differently at that time, so what it said then says nothing about
    /// today.
    Outdated,
}

impl fmt::Display for RecallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Malformed => "this isn't a decision that was kept",
            Self::Outdated => "the function was declared differently when it made this decision",
        })
    }
}

impl std::error::Error for RecallError {}

/// Between 0 and 1, and not to be predicted. It only decides what is tried, never what is learned, so
/// training stays reproducible.
fn throw_dice() -> f32 {
    static KEY: OnceLock<RandomState> = OnceLock::new();
    static THROWS: AtomicU64 = AtomicU64::new(0);
    let throw = THROWS.fetch_add(1, Ordering::Relaxed);
    let bits = KEY.get_or_init(RandomState::new).hash_one(throw);
    (bits >> 40) as f32 / (1_u32 << 24) as f32
}
