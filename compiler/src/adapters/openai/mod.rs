mod client;
mod config;
mod labelling;

use std::panic::resume_unwind;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use nemalite::FunctionSpec;
use serde_json::Value;

use self::client::{ChatClient, ChatError, Retry};
pub use self::config::{ApiKey, ConfigError, OpenAiConfig, ReplyFormat};
use crate::domain::{Dataset, EvalFailure, InputSampler, RawSample, Rng};
use crate::ports::{TeacherError, TeacherProvider};

/// A language model as teacher, reached through the OpenAI chat completions protocol.
///
/// OpenAI's own API speaks it, and so do Ollama, llama.cpp, vLLM, LM Studio, OpenRouter, LiteLLM
/// and many others; [`OpenAiConfig::base_url`] selects the server.
///
/// ```no_run
/// use compiler::adapters::{OpenAiConfig, OpenAiTeacher};
///
/// let teacher = OpenAiTeacher::new(OpenAiConfig::new("http://localhost:11434/v1", "qwen3:8b"));
/// ```
///
/// The model only labels. Inputs are drawn locally from the declared range of each feature: that
/// covers the input space evenly, which models are bad at, and a label takes far fewer tokens than
/// a complete example.
///
/// If the server doesn't know a [`ReplyFormat`], the next simpler one is used from then on. Temporary
/// failures and malformed replies are retried. Everything else, such as a wrong key or an
/// exhausted budget, is reported right away.
///
/// The futures do not depend on a particular async runtime and do not block it.
#[derive(Debug)]
pub struct OpenAiTeacher {
    shared: Arc<Shared>,
    sampler: InputSampler,
}

#[derive(Debug)]
struct Shared {
    config: OpenAiConfig,
    /// The one from the config, until the server turns out not to know it.
    format: Mutex<ReplyFormat>,
    client: ChatClient,
    requests: AtomicU64,
    prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
}

/// What a teacher has consumed so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    /// Requests sent, including repetitions.
    pub requests: u64,
    /// As reported by the server; zero if it does not report any.
    pub prompt_tokens: u64,
    /// As reported by the server; zero if it does not report any.
    pub completion_tokens: u64,
}

impl OpenAiTeacher {
    /// # Panics
    /// If `batch_size`, `parallel_requests` or `max_attempts` is zero.
    pub fn new(config: OpenAiConfig) -> Self {
        assert!(config.batch_size > 0, "`batch_size` must not be zero");
        assert!(
            config.parallel_requests > 0,
            "`parallel_requests` must not be zero"
        );
        assert!(config.max_attempts > 0, "`max_attempts` must not be zero");
        Self {
            sampler: InputSampler::seeded(config.seed),
            shared: Arc::new(Shared {
                client: ChatClient::new(&config),
                format: Mutex::new(config.reply_format),
                config,
                requests: AtomicU64::new(0),
                prompt_tokens: AtomicU64::new(0),
                completion_tokens: AtomicU64::new(0),
            }),
        }
    }

    pub fn usage(&self) -> Usage {
        Usage {
            requests: self.shared.requests.load(Ordering::Relaxed),
            prompt_tokens: self.shared.prompt_tokens.load(Ordering::Relaxed),
            completion_tokens: self.shared.completion_tokens.load(Ordering::Relaxed),
        }
    }

    async fn label_all(
        &self,
        spec: &FunctionSpec,
        inputs: Vec<Vec<f32>>,
    ) -> Result<Dataset, TeacherError> {
        let (shared, spec) = (Arc::clone(&self.shared), *spec);
        blocking::unblock(move || shared.label_all(&spec, &inputs))
            .await
            .map_err(TeacherError::new)
    }
}

impl TeacherProvider for OpenAiTeacher {
    async fn synthesize_dataset(
        &self,
        spec: &FunctionSpec,
        count: usize,
    ) -> Result<Dataset, TeacherError> {
        self.label_all(spec, self.sampler.random(spec, count)).await
    }

    async fn refine_on_failures(
        &self,
        spec: &FunctionSpec,
        failures: &[EvalFailure],
        count: usize,
    ) -> Result<Dataset, TeacherError> {
        self.label_all(spec, self.sampler.near(spec, failures, count))
            .await
    }

    async fn label(
        &self,
        spec: &FunctionSpec,
        inputs: &[Vec<f32>],
    ) -> Result<Dataset, TeacherError> {
        self.label_all(spec, inputs.to_vec()).await
    }
}

impl Shared {
    /// Labels everything, several batches at a time. Once one batch has failed for good, no
    /// further requests are sent.
    fn label_all(&self, spec: &FunctionSpec, inputs: &[Vec<f32>]) -> Result<Dataset, ChatError> {
        let batches: Vec<_> = inputs.chunks(self.config.batch_size).collect();
        let next = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);

        let work = || {
            let mut labelled = Vec::new();
            while !failed.load(Ordering::Relaxed) {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(batch) = batches.get(index) else {
                    break;
                };
                let samples = self.label_batch(spec, batch, &failed).inspect_err(|_| {
                    failed.store(true, Ordering::Relaxed);
                })?;
                labelled.push((index, samples));
            }
            Ok(labelled)
        };
        let results: Vec<_> = thread::scope(|scope| {
            let workers: Vec<_> = (0..self.config.parallel_requests.min(batches.len()))
                .map(|_| scope.spawn(work))
                .collect();
            workers
                .into_iter()
                .map(|worker| worker.join().unwrap_or_else(|panic| resume_unwind(panic)))
                .collect()
        });

        let mut labelled = Vec::new();
        for result in results {
            labelled.extend(result?);
        }
        labelled.sort_unstable_by_key(|(index, _)| *index);
        let samples = labelled.into_iter().flat_map(|(_, samples)| samples);
        Ok(Dataset::new(samples.collect()))
    }

    /// Repeats a request until it succeeds, cannot succeed or is no longer needed.
    fn label_batch(
        &self,
        spec: &FunctionSpec,
        inputs: &[Vec<f32>],
        cancelled: &AtomicBool,
    ) -> Result<Vec<RawSample>, ChatError> {
        let format = || *self.format.lock().unwrap_or_else(PoisonError::into_inner);
        let mut used = format();
        let mut body = labelling::request(&self.config, used, spec, inputs);
        let mut delay = self.config.retry_delay;
        let mut attempt = 1;
        loop {
            let error = match self.attempt(spec, inputs, &body) {
                Ok(samples) => return Ok(samples),
                Err(error) => error,
            };
            if error.is_about_format()
                && let Some(simpler) = used.simpler()
            {
                let mut format = self.format.lock().unwrap_or_else(PoisonError::into_inner);
                // Another batch may have found out already.
                if *format == used {
                    *format = simpler;
                }
                used = *format;
                body = labelling::request(&self.config, used, spec, inputs);
                continue;
            }
            let Retry::After(requested) = error.retry() else {
                return Err(error);
            };
            let pause = requested.unwrap_or_else(|| with_jitter(delay));
            if attempt >= self.config.max_attempts || pause > self.config.max_retry_delay {
                return Err(error);
            }
            thread::sleep(pause);
            if cancelled.load(Ordering::Relaxed) {
                return Err(error);
            }
            delay = (delay * 2).min(self.config.max_retry_delay);
            attempt += 1;
        }
    }

    fn attempt(
        &self,
        spec: &FunctionSpec,
        inputs: &[Vec<f32>],
        body: &Value,
    ) -> Result<Vec<RawSample>, ChatError> {
        self.requests.fetch_add(1, Ordering::Relaxed);
        let reply = self.client.complete(body)?;
        self.prompt_tokens
            .fetch_add(reply.prompt_tokens, Ordering::Relaxed);
        self.completion_tokens
            .fetch_add(reply.completion_tokens, Ordering::Relaxed);

        let targets =
            labelling::read_reply(spec, inputs.len(), &reply.text).map_err(ChatError::Unusable)?;
        let samples = inputs.iter().cloned().zip(targets);
        Ok(samples
            .map(|(input, target)| RawSample::new(input, target))
            .collect())
    }
}

/// Between half and all of `delay`, so that parallel requests do not come back in lockstep.
fn with_jitter(delay: Duration) -> Duration {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let seed = now.map_or(0, |now| now.as_nanos() as u64);
    delay.mul_f32(Rng::seeded(seed).between(0.5, 1.0))
}
