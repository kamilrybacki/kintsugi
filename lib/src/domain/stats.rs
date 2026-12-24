use std::time::Duration;

/// How the network currently being tuned is doing. Always describes the weights it came with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainingStats {
    /// Mean loss over the eval suite, which is never trained on.
    pub eval_loss: f32,
    /// Share of eval cases answered correctly, in `0.0..=1.0`.
    pub pass_rate: f32,
    /// Median duration of a single forward pass.
    pub latency: Duration,
    /// Live inputs that were labelled and learned from.
    pub samples: u64,
    /// Live inputs that were never learned from because the queue was full or the worker is gone.
    pub dropped: u64,
    /// Learning steps that failed, for example because the teacher was unreachable.
    pub errors: u64,
}
