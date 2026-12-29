use std::fmt;
use std::sync::OnceLock;

use super::{Decision, Origin, RecallError};
use crate::domain::{FunctionSpec, LawFn, RawLaw};
use crate::encoding::{FeatureDecode, FeatureEncode, natural};

/// Makes the decisions of a function in builds that only run it. `#[nematic_fn]` generates one per
/// function.
///
/// The spec that a [`Listener`](super::Listener) gets has no `behavior` there and no `crate_root`, so
/// that neither of them ends up in a finished program.
pub struct Decider<I: 'static, O: 'static> {
    spec: FunctionSpec,
    laws: &'static [LawFn<O>],
    /// `laws`, stated on first use.
    stated: OnceLock<Vec<RawLaw>>,
    function: fn(I) -> O,
}

impl<I: FeatureEncode, O: FeatureDecode> Decider<I, O> {
    #[doc(hidden)]
    pub const fn new(spec: FunctionSpec, laws: &'static [LawFn<O>], function: fn(I) -> O) -> Self {
        Self {
            spec,
            laws,
            stated: OnceLock::new(),
            function,
        }
    }

    /// Answers like the function, and waits for what becomes of it.
    pub fn decide(&'static self, input: I) -> Decision<O> {
        let values = natural(&input);
        Decision::new(self, values, (self.function)(input))
    }

    /// The decision that [`Decision::keep`] turned into this text.
    pub fn recall(&'static self, text: &str) -> Result<Decision<O>, RecallError> {
        Decision::recall(self, text)
    }
}

impl<I: FeatureEncode> Decider<I, bool> {
    /// Like [`decide`](Self::decide), but gives the other answer with this chance, so that
    /// [scores](Decision::scored) have something to be compared with. Never where a law decides.
    ///
    /// More than 0.5 counts as 0.5.
    pub fn explore(&'static self, input: I, share: f32) -> Decision<bool> {
        let laws = || self.laws.iter().map(|law| law().into()).collect();
        self.decide(input)
            .exploring(self.stated.get_or_init(laws), share)
    }
}

impl<I, O> Origin for Decider<I, O> {
    fn spec(&self) -> &FunctionSpec {
        &self.spec
    }
}

impl<I, O> fmt::Debug for Decider<I, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (f.debug_struct("Decider").field("spec", &self.spec)).finish_non_exhaustive()
    }
}
