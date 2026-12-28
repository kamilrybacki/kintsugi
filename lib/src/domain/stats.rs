use super::Shape;

/// How the network currently being tuned is doing. Always describes the weights it came with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainingStats {
    /// Layer widths. With `hidden = auto` they change while the network learns.
    pub shape: Shape,
    /// Mean loss over the eval suite, which is never trained on.
    pub eval_loss: f32,
    /// Share of eval cases answered correctly, in `0.0..=1.0`.
    pub pass_rate: f32,
    /// Share of the last 500 live inputs that the network answered like the teacher, before it
    /// learned from them. `None` until the first one is labelled.
    ///
    /// The eval suite never changes. This does, so it shows when live inputs do.
    pub agreement: Option<f32>,
    /// Live inputs that were labelled and learned from.
    pub samples: u64,
    /// Live inputs that were never learned from because the queue was full or the worker is gone.
    pub dropped: u64,
    /// Learning steps that failed, for example because the teacher was unreachable.
    pub errors: u64,
}
