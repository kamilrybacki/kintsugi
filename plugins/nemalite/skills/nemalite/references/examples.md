<!-- Generated from docs/source/content.md, see https://kamilrybacki.github.io/nemalite/#examples -->

# Examples

All of these compile and run against the current version.

![Three examples in 54 seconds, with English narration and captions](https://kamilrybacki.github.io/nemalite/live.mp4)

The film shows [a pole on a cart](https://kamilrybacki.github.io/nemalite/md/balance.md), [handwritten digits](https://kamilrybacki.github.io/nemalite/md/notebook.md) and [learning while the program runs](https://kamilrybacki.github.io/nemalite/md/shadow-mode.md#let-it-freeze-by-itself). Everything in it was recorded from the examples.

## Return a number

Outputs can have a range too. This function returns seconds.

```rust
use nemalite::{
    EvalCase, Feature, FeatureDecode, FeatureEncode, domain::Activation,
    nematic_fn,
};

pub struct Backpressure {
    pub queue_depth: f32,
    pub failures: f32,
}

impl FeatureEncode for Backpressure {
    const FEATURES: &'static [Feature] = &[
        Feature::range("queue_depth", 0.0, 1_000.0),
        Feature::range("consecutive_failures", 0.0, 10.0),
    ];

    fn write(&self, out: &mut [f32]) {
        out[0] = self.queue_depth;
        out[1] = self.failures;
    }
}

#[derive(Debug, PartialEq)]
pub struct Seconds(pub f32);

impl FeatureEncode for Seconds {
    const FEATURES: &'static [Feature] =
        &[Feature::range("seconds", 0.0, 60.0)];

    fn write(&self, out: &mut [f32]) {
        out[0] = self.0;
    }
}

impl FeatureDecode for Seconds {
    const ACTIVATION: Activation = Activation::Identity;

    fn read(out: &[f32]) -> Self {
        Self(out[0])
    }
}

#[nematic_fn(
    behavior = "Seconds to wait before retrying. Start at 1 second, add 4 seconds \
                per consecutive failure and 1 second per 50 queued jobs, and never \
                exceed 60 seconds.",
    eval_suite = [calm, storm]
)]
fn retry_delay(signal: Backpressure) -> Seconds;
```

A number counts as correct if it's off by at most 2.5% of the range, which is 1.5 seconds here. You can change that with `LocalEvalRunner::tolerance`.

## Pick one of several

One flag per option, and the highest wins. Laws work here as well.

```rust
use nemalite::law::{Law, is};
use nemalite::{
    Feature, FeatureDecode, FeatureEncode, domain::Activation, nematic_fn,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Queue {
    Billing,
    Infrastructure,
    Support,
}

const QUEUES: [Queue; 3] =
    [Queue::Billing, Queue::Infrastructure, Queue::Support];

impl FeatureEncode for Queue {
    const FEATURES: &'static [Feature] = &[
        Feature::flag("billing"),
        Feature::flag("infrastructure"),
        Feature::flag("support"),
    ];

    fn write(&self, out: &mut [f32]) {
        for (slot, queue) in out.iter_mut().zip(QUEUES) {
            *slot = f32::from(*self == queue);
        }
    }
}

impl FeatureDecode for Queue {
    const ACTIVATION: Activation = Activation::Sigmoid;

    /// Picks the most likely queue.
    fn read(out: &[f32]) -> Self {
        let best =
            (0..QUEUES.len()).max_by(|&a, &b| out[a].total_cmp(&out[b]));
        QUEUES[best.unwrap()]
    }
}

#[nematic_fn(
    behavior = "Picks the queue for a ticket. Billing tickets go to billing. \
                Tickets that mention an outage or have more than 20% failed \
                requests go to infrastructure. Everything else goes to support.",
    eval_suite = [routing],
    always = [billing_stays_in_billing]
)]
fn route(ticket: Ticket) -> Queue;

fn billing_stays_in_billing() -> Law<Queue> {
    Law::when(is("is_billing")).returns(Queue::Billing)
}
```

## Compile ahead of time

No traffic to learn from yet? `CompilationService` does it all in one go: it gets labels from the teacher, trains, proves and scores. If cases fail, it asks for more labels close to them and starts over, five rounds at most.

The service is async. This example waits for it with a small crate: `cargo add pollster`.

```rust
use compiler::adapters::*;
use compiler::domain::Task;
use compiler::services::{CompilationConfig, CompilationService};
use triage::is_urgent;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let declared = is_urgent::unfreeze().task();
    let task = Task::new(declared.spec, declared.eval_suite, declared.laws)?;

    let service = CompilationService {
        teacher: OpenAiTeacher::new(OpenAiConfig::from_env()?),
        trainer: SimpleMlpTrainer::default(),
        evaluator: LocalEvalRunner::default(),
        prover: BoundProver::default(),
        store: FsArtifactStore::new(),
        config: CompilationConfig {
            initial_samples: 500,
            ..CompilationConfig::default()
        },
    };
    let outcome = pollster::block_on(service.compile(&task))?;

    println!("ready with {} labels", outcome.labels);
    Ok(())
}
```

The labels end up in `.seams/labels/`. Run it again and it uses those instead of asking the teacher.

## More in the repository

The [advanced examples](advanced.md) are a bit longer.

- [shadow_tuning.rs](https://github.com/kamilrybacki/nemalite/blob/main/examples/shadow_tuning.rs): the full cycle with progress output
- [production.rs](https://github.com/kamilrybacki/nemalite/blob/main/examples/production.rs): the frozen build, with timing
- [live_learning.rs](https://github.com/kamilrybacki/nemalite/blob/main/examples/live_learning.rs): learns nonstop and swaps in better weights by itself, see [shadow mode](https://kamilrybacki.github.io/nemalite/md/shadow-mode.md#watch-it-learn)
- [llm_teacher.rs](https://github.com/kamilrybacki/nemalite/blob/main/examples/llm_teacher.rs): a language model as teacher, listing the cases it disagrees on
