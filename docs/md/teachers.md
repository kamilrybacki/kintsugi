# Teachers

The teacher supplies the right answers. Two come with Nemalite, and you can write your own.

## A language model

`OpenAiTeacher` talks to any server that offers `/v1/chat/completions`: OpenAI, Ollama, llama.cpp, vLLM, LM Studio, OpenRouter, LiteLLM.

```sh
export OPENAI_BASE_URL=http://localhost:11434/v1   # leave out for OpenAI itself
export OPENAI_API_KEY=...                          # if the server wants one
export OPENAI_MODEL=qwen3:8b
```

```rust
compiler::install(OpenAiTeacher::new(OpenAiConfig::from_env()?))?;
```

The model only labels. Inputs are drawn locally, evenly across the ranges you declared, and sent 25 at a time. Labelling 500 inputs takes 20 requests and about 27,000 input tokens for a function with four features.

> The adapter has been run against a real llama.cpp server. With a description that says where the line is, `deepseek-flash` got [400 of 400 tickets right](feedback.md#a-language-model-as-judge). Other models and vaguer descriptions can do worse, so look at the cases it gets wrong before you trust the result.

### Settings

```rust
use compiler::adapters::{
    ApiKey, OpenAiConfig, OpenAiTeacher, ReplyFormat,
};

let mut config =
    OpenAiConfig::new("http://localhost:11434/v1", "qwen3:8b");
config.batch_size = 10; // smaller batches suit smaller models
config.reply_format = ReplyFormat::JsonObject; // if the server rejects JSON schemas
config.extra_body.insert("temperature".into(), 0.into());
config.api_key = Some(ApiKey::new(secret)); // only if the server wants one

compiler::install(OpenAiTeacher::new(config))?;
```

Nothing like `temperature` is sent unless you add it, because some models reject it. `OPENAI_EXTRA_BODY` adds fields without code, such as `{"temperature": 0}`.

If a server doesn't know JSON schemas, the teacher notices and asks for plain JSON.

Rate limits, server errors and malformed replies are retried, and `Retry-After` is respected. A wrong key or an empty account is reported right away.

## A rule you write

`MockTeacher` answers from a closure. Use it in tests, or to try things out as in the [quickstart](quickstart.md).

## Your own

Anything that knows the answer can teach: a slow rule engine, an old service, a table of decisions people made. Implement `TeacherProvider`:

```rust
use compiler::domain::{
    Dataset, EvalFailure, FeatureRow, InputSampler, RawSample,
};
use compiler::ports::{TeacherError, TeacherProvider};
use nemalite::FunctionSpec;

/// Learns from a rule engine that is correct but too slow for the hot path.
struct LegacyRules {
    sampler: InputSampler,
}

impl LegacyRules {
    fn answer(&self, spec: &FunctionSpec, inputs: Vec<Vec<f32>>) -> Dataset {
        let label = |input: Vec<f32>| {
            let row = FeatureRow::new(spec.inputs, &input);
            let urgent = legacy_is_urgent(
                row.number("error_rate"),
                row.flag("is_billing"),
            );
            RawSample::new(input, [f32::from(urgent)])
        };
        Dataset::new(inputs.into_iter().map(label).collect())
    }
}

impl TeacherProvider for LegacyRules {
    async fn synthesize_dataset(
        &self,
        spec: &FunctionSpec,
        count: usize,
    ) -> Result<Dataset, TeacherError> {
        Ok(self.answer(spec, self.sampler.random(spec, count)))
    }

    async fn refine_on_failures(
        &self,
        spec: &FunctionSpec,
        failures: &[EvalFailure],
        count: usize,
    ) -> Result<Dataset, TeacherError> {
        Ok(self.answer(spec, self.sampler.near(spec, failures, count)))
    }

    async fn label(
        &self,
        spec: &FunctionSpec,
        inputs: &[Vec<f32>],
    ) -> Result<Dataset, TeacherError> {
        Ok(self.answer(spec, inputs.to_vec()))
    }
}
```

`InputSampler` draws the inputs, so you only add the label. If a teacher returns something that doesn't fit the declared features, it's rejected before training.
