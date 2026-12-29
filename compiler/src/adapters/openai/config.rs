use std::env;
use std::fmt;
use std::time::Duration;

use serde_json::{Map, Value};

const OPENAI: &str = "https://api.openai.com/v1";

/// Where and how [`OpenAiTeacher`](super::OpenAiTeacher) asks for labels.
#[derive(Clone, Debug, PartialEq)]
pub struct OpenAiConfig {
    /// Everything in front of `/chat/completions`, usually ending in `/v1`.
    pub base_url: String,
    pub model: String,
    /// Sent as a bearer token. Most local servers do not need one.
    pub api_key: Option<ApiKey>,
    pub reply_format: ReplyFormat,
    /// Additional top-level request fields, such as `reasoning_effort` or `temperature`. They win
    /// over the ones set by the adapter.
    ///
    /// Nothing of the kind is sent by default, because models differ in what they reject.
    pub extra_body: Map<String, Value>,
    /// Inputs labelled per request. More is cheaper, fewer is more reliable with small models.
    pub batch_size: usize,
    /// Requests in flight at the same time.
    pub parallel_requests: usize,
    /// How often a request is sent before giving up, including the first time.
    pub max_attempts: u32,
    /// Pause before the first repetition; doubles with each further one. A `Retry-After` from the
    /// server takes precedence.
    pub retry_delay: Duration,
    /// Longest pause to accept. If a server asks for more, the request fails instead.
    pub max_retry_delay: Duration,
    /// Limit for a single request. Generous, since reasoning models on local hardware are slow.
    pub timeout: Duration,
    /// Selects which inputs are drawn. Does not make the model itself deterministic.
    pub seed: u64,
}

impl OpenAiConfig {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            model: model.into(),
            api_key: None,
            reply_format: ReplyFormat::JsonSchema,
            extra_body: Map::new(),
            batch_size: 25,
            parallel_requests: 4,
            max_attempts: 5,
            retry_delay: Duration::from_millis(500),
            max_retry_delay: Duration::from_secs(60),
            timeout: Duration::from_secs(300),
            seed: 0,
        }
    }

    /// Reads `OPENAI_MODEL`, `OPENAI_BASE_URL` (default: OpenAI itself) and `OPENAI_API_KEY`
    /// (required for OpenAI itself). `OPENAI_EXTRA_BODY` is a JSON object with fields for
    /// [`extra_body`](Self::extra_body).
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_variables(|name| env::var(name).ok())
    }

    fn from_variables(variable: impl Fn(&str) -> Option<String>) -> Result<Self, ConfigError> {
        let variable = |name| variable(name).filter(|value| !value.trim().is_empty());
        let model = variable("OPENAI_MODEL").ok_or(ConfigError::MissingModel)?;
        let base_url = variable("OPENAI_BASE_URL").unwrap_or_else(|| OPENAI.into());
        let api_key = variable("OPENAI_API_KEY").map(ApiKey::new);
        if api_key.is_none() && base_url.starts_with(OPENAI) {
            return Err(ConfigError::MissingApiKey);
        }
        let extra_body = match variable("OPENAI_EXTRA_BODY").map(|text| serde_json::from_str(&text))
        {
            None => Map::new(),
            Some(Ok(Value::Object(fields))) => fields,
            Some(_) => return Err(ConfigError::MalformedExtraBody),
        };
        Ok(Self {
            api_key,
            extra_body,
            ..Self::new(base_url, model)
        })
    }
}

/// How the model is made to answer in JSON. Which one works depends on the server and the model. If the
/// server doesn't know one, the next is tried.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReplyFormat {
    /// `response_format: json_schema`. The server guarantees one well-typed answer per input.
    #[default]
    JsonSchema,
    /// `response_format: json_object`. The server guarantees JSON, but not a complete one.
    JsonObject,
    /// No `response_format`, the prompt alone has to do. Works everywhere.
    Text,
}

impl ReplyFormat {
    /// What to try if a server doesn't know this one.
    pub(super) fn simpler(self) -> Option<Self> {
        match self {
            Self::JsonSchema => Some(Self::JsonObject),
            Self::JsonObject => Some(Self::Text),
            Self::Text => None,
        }
    }
}

/// A secret that does not show up in debug output.
#[derive(Clone, PartialEq, Eq)]
pub struct ApiKey(String);

impl ApiKey {
    pub fn new(key: impl Into<String>) -> Self {
        Self(key.into().trim().to_owned())
    }

    pub(super) fn reveal(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey(..)")
    }
}

/// What is missing in the environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    #[error("set OPENAI_MODEL to the model that should act as teacher")]
    MissingModel,
    #[error("set OPENAI_API_KEY, or OPENAI_BASE_URL to use a server other than OpenAI's")]
    MissingApiKey,
    #[error("OPENAI_EXTRA_BODY has to be a JSON object, such as {{\"temperature\": 0}}")]
    MalformedExtraBody,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn from(variables: &[(&str, &str)]) -> Result<OpenAiConfig, ConfigError> {
        OpenAiConfig::from_variables(|name| {
            let (_, value) = variables.iter().find(|(key, _)| *key == name)?;
            Some((*value).to_owned())
        })
    }

    #[test]
    fn openai_needs_a_key() {
        let model = ("OPENAI_MODEL", "some-model");
        assert_eq!(from(&[]), Err(ConfigError::MissingModel));
        assert_eq!(from(&[model]), Err(ConfigError::MissingApiKey));
        assert_eq!(
            from(&[model, ("OPENAI_API_KEY", " ")]),
            Err(ConfigError::MissingApiKey)
        );
        let config = from(&[model, ("OPENAI_API_KEY", "secret\n")]).unwrap();
        assert_eq!(config.base_url, "https://api.openai.com/v1");
        assert_eq!(config.api_key, Some(ApiKey::new("secret")));
    }

    #[test]
    fn other_servers_do_not() {
        let config = from(&[
            ("OPENAI_MODEL", "qwen3:8b"),
            ("OPENAI_BASE_URL", "http://localhost:11434/v1"),
        ])
        .unwrap();
        assert_eq!(config.base_url, "http://localhost:11434/v1");
        assert_eq!(config.api_key, None);
    }

    #[test]
    fn more_fields_come_as_json() {
        let from = |extra| {
            from(&[
                ("OPENAI_MODEL", "m"),
                ("OPENAI_BASE_URL", "http://localhost"),
                ("OPENAI_EXTRA_BODY", extra),
            ])
        };
        let config = from(r#"{"thinking": {"type": "disabled"}}"#).unwrap();
        assert_eq!(config.extra_body["thinking"]["type"], "disabled");
        assert_eq!(from("[1]"), Err(ConfigError::MalformedExtraBody));
        assert_eq!(from("{"), Err(ConfigError::MalformedExtraBody));
    }

    #[test]
    fn debug_output_hides_the_key() {
        let mut config = OpenAiConfig::new("http://localhost", "m");
        config.api_key = Some(ApiKey::new("top-secret"));
        assert!(!format!("{config:?}").contains("top-secret"));
    }
}
