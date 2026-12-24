/// One expectation from an eval suite: for `input`, the function should return `expected`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvalCase<I, O> {
    pub input: I,
    pub expected: O,
}

impl<I, O> EvalCase<I, O> {
    pub const fn new(input: I, expected: O) -> Self {
        Self { input, expected }
    }
}

/// An eval suite: a plain function that lists cases, so ordinary unit tests can use it as well.
pub type EvalSuiteFn<I, O> = fn() -> Vec<EvalCase<I, O>>;

/// An [`EvalCase`] with its types erased: feature values in natural units and schema order.
#[derive(Clone, Debug, PartialEq)]
pub struct RawCase {
    pub input: Vec<f32>,
    pub expected: Vec<f32>,
}
