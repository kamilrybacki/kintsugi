use std::time::Duration;

use serde_json::Value;
use ureq::Agent;
use ureq::http::{HeaderMap, StatusCode};
use ureq::tls::{RootCerts, TlsConfig};

use super::config::OpenAiConfig;

/// Error codes of 429 responses that waiting does not fix.
const BILLING_CODES: [&str; 6] = [
    "insufficient_quota",
    "credit_balance_exhausted",
    "api_key_spend_limit_exceeded",
    "project_spend_limit_exceeded",
    "organization_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
];

/// Sends chat completion requests, one attempt at a time.
#[derive(Debug)]
pub(super) struct ChatClient {
    agent: Agent,
    endpoint: String,
    authorization: Option<Secret>,
}

struct Secret(String);

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Secret(..)")
    }
}

/// What came back from a successful request.
#[derive(Debug, PartialEq)]
pub(super) struct Reply {
    pub(super) text: String,
    pub(super) prompt_tokens: u64,
    pub(super) completion_tokens: u64,
}

#[derive(Debug, thiserror::Error)]
pub(super) enum ChatError {
    #[error("no response from {endpoint}: {source}")]
    Transport {
        endpoint: String,
        source: ureq::Error,
    },
    #[error("{endpoint} answered {status}: {message}")]
    Rejected {
        endpoint: String,
        status: u16,
        message: String,
        retry: Retry,
    },
    #[error("the model refused to answer: {0}")]
    Refused(String),
    #[error("the reply was cut off; use a smaller `batch_size` or allow the model more tokens")]
    CutOff,
    #[error("unusable reply: {0}")]
    Unusable(String),
}

/// Whether it makes sense to send the same request again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Retry {
    Never,
    /// Yes, after the pause the server asked for, if it did.
    After(Option<Duration>),
}

impl ChatError {
    /// Whether the server doesn't know the way in which it was asked for JSON.
    pub(super) fn is_about_format(&self) -> bool {
        let Self::Rejected {
            status, message, ..
        } = self
        else {
            return false;
        };
        let message = message.to_lowercase();
        let hints = ["response_format", "json_schema", "json_object", "json mode"];
        matches!(status, 400 | 404 | 415 | 422 | 501)
            && hints.iter().any(|hint| message.contains(hint))
    }

    pub(super) fn retry(&self) -> Retry {
        match self {
            Self::Transport { source, .. } => match source {
                // Nothing about these is going to change within a few seconds.
                ureq::Error::BadUri(_)
                | ureq::Error::Http(_)
                | ureq::Error::Tls(_)
                | ureq::Error::Rustls(_)
                | ureq::Error::InvalidProxyUrl => Retry::Never,
                _ => Retry::After(None),
            },
            Self::Rejected { retry, .. } => *retry,
            Self::Refused(_) | Self::CutOff => Retry::Never,
            Self::Unusable(_) => Retry::After(None),
        }
    }
}

impl ChatClient {
    pub(super) fn new(config: &OpenAiConfig) -> Self {
        let tls = TlsConfig::builder()
            .root_certs(RootCerts::PlatformVerifier)
            .build();
        let agent = Agent::config_builder()
            .tls_config(tls)
            .timeout_global(Some(config.timeout))
            .timeout_connect(Some(config.timeout.min(Duration::from_secs(10))))
            // Error responses have a body worth reading.
            .http_status_as_error(false)
            // A redirect means the base URL is wrong. Following it would send the data elsewhere.
            .max_redirects(0)
            .max_redirects_will_error(false)
            .user_agent(concat!("nemalite-compiler/", env!("CARGO_PKG_VERSION")))
            .build()
            .new_agent();
        Self {
            agent,
            endpoint: format!("{}/chat/completions", config.base_url.trim_end_matches('/')),
            authorization: config
                .api_key
                .as_ref()
                .map(|key| Secret(format!("Bearer {}", key.reveal()))),
        }
    }

    pub(super) fn complete(&self, body: &Value) -> Result<Reply, ChatError> {
        let transport = |source| ChatError::Transport {
            endpoint: self.endpoint.clone(),
            source,
        };
        let mut request = self
            .agent
            .post(&self.endpoint)
            .header("content-type", "application/json");
        if let Some(Secret(authorization)) = &self.authorization {
            request = request.header("authorization", authorization);
        }
        let mut response = request.send(body.to_string()).map_err(transport)?;
        let text = response.body_mut().read_to_string().map_err(transport)?;
        let json = serde_json::from_str(&text).unwrap_or(Value::Null);

        let status = response.status();
        // Some gateways report upstream errors with status 200.
        let is_disguised_error = json.get("choices").is_none() && json.get("error").is_some();
        if !status.is_success() || is_disguised_error {
            return Err(self.rejection(status, response.headers(), &text, &json));
        }
        read_completion(&json)
    }

    fn rejection(
        &self,
        status: StatusCode,
        headers: &HeaderMap,
        text: &str,
        json: &Value,
    ) -> ChatError {
        let error = &json["error"];
        let status = match error["code"].as_u64().map(u16::try_from) {
            Some(Ok(upstream)) if status.is_success() => upstream,
            _ => status.as_u16(),
        };
        // OpenAI, Ollama and FastAPI-based servers each put the message somewhere else.
        let message = [&error["message"], error, &json["detail"], &json["message"]]
            .into_iter()
            .find_map(Value::as_str)
            .map_or_else(|| excerpt(text), str::to_owned);
        ChatError::Rejected {
            endpoint: self.endpoint.clone(),
            status,
            message,
            retry: retry_after_rejection(status, headers, error),
        }
    }
}

fn retry_after_rejection(status: u16, headers: &HeaderMap, error: &Value) -> Retry {
    let header = |name: &str| headers.get(name)?.to_str().ok().map(str::trim);
    let is_billing = [&error["code"], &error["type"]]
        .into_iter()
        .filter_map(Value::as_str)
        .any(|code| BILLING_CODES.contains(&code));
    let is_temporary = match header("x-should-retry") {
        Some("true") => true,
        Some("false") => false,
        _ => matches!(status, 408 | 409 | 429 | 500 | 502..=599),
    };
    if is_billing || !is_temporary {
        return Retry::Never;
    }
    let parse = |name, unit: f64| {
        let amount: f64 = header(name)?.parse().ok()?;
        Duration::try_from_secs_f64(amount * unit).ok()
    };
    Retry::After(parse("retry-after-ms", 0.001).or_else(|| parse("retry-after", 1.0)))
}

fn read_completion(json: &Value) -> Result<Reply, ChatError> {
    let choice = &json["choices"][0];
    let message = &choice["message"];
    if let Some(refusal) = message["refusal"].as_str().filter(|text| !text.is_empty()) {
        return Err(ChatError::Refused(refusal.to_owned()));
    }
    match choice["finish_reason"].as_str() {
        Some("length") => return Err(ChatError::CutOff),
        Some("content_filter") => return Err(ChatError::Refused("content filter".into())),
        _ => {}
    }
    match message["content"].as_str() {
        Some(text) if !text.trim().is_empty() => Ok(Reply {
            text: text.to_owned(),
            prompt_tokens: json["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
            completion_tokens: json["usage"]["completion_tokens"].as_u64().unwrap_or(0),
        }),
        _ => Err(ChatError::Unusable("the message has no content".into())),
    }
}

/// The beginning of a text, short enough for an error message.
pub(super) fn excerpt(text: &str) -> String {
    const LIMIT: usize = 200;
    let text = text.trim();
    match text.char_indices().nth(LIMIT) {
        Some((end, _)) => format!("{}...", &text[..end]),
        None => text.to_owned(),
    }
}
