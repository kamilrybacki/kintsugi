//! Talks to a real HTTP server on localhost that plays the language model.
#![cfg(feature = "openai")]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use compiler::adapters::{
    ApiKey, BoundProver, FsArtifactStore, LocalEvalRunner, OpenAiConfig, OpenAiTeacher,
    ReplyFormat, SimpleMlpTrainer,
};
use compiler::domain::{Dataset, Task};
use compiler::ports::{TeacherError, TeacherProvider};
use compiler::services::{CompilationConfig, CompilationService};
use nemalite::domain::{Activation, Asked, Feature, FunctionSpec, Hidden, RawCase, SpecHash};
use pollster::block_on;
use serde_json::{Map, Value, json};

const XOR: FunctionSpec = FunctionSpec {
    hash: SpecHash::of(&["xor"]),
    name: "xor",
    module: "openai_teacher",
    behavior: "True when exactly one of the two numbers is positive.",
    inputs: &[Feature::real("x"), Feature::real("y")],
    outputs: &[Feature::flag("result")],
    activation: Activation::Sigmoid,
    asked: Asked::Values,
    hidden: Hidden::Neurons(8),
    sealed: false,
    crate_root: "",
};

fn xor(x: f64, y: f64) -> bool {
    (x > 0.0) != (y > 0.0)
}

struct Request {
    /// Request line and headers, in lower case.
    head: String,
    body: Value,
}

struct Response {
    status: u16,
    headers: &'static str,
    body: String,
}

fn status(status: u16, body: Value) -> Response {
    Response {
        status,
        headers: "",
        body: body.to_string(),
    }
}

/// A completion as OpenAI would send it.
fn says(content: &str) -> Response {
    status(
        200,
        json!({
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": { "role": "assistant", "content": content, "refusal": null },
            }],
            "usage": { "prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110 },
        }),
    )
}

/// Solves the task by reading the prompt, like a model would.
fn solves(request: &Request) -> Response {
    let prompt = request.body["messages"][1]["content"].as_str().unwrap();
    let answers: Map<_, _> = prompt
        .lines()
        .map(|line| {
            let (key, input) = line.split_once(": ").unwrap();
            let input: Value = serde_json::from_str(input).unwrap();
            let answer = xor(input["x"].as_f64().unwrap(), input["y"].as_f64().unwrap());
            (key.to_owned(), json!(answer))
        })
        .collect();
    says(&Value::Object(answers).to_string())
}

struct Server {
    url: String,
    requests: Arc<Mutex<Vec<Request>>>,
}

impl Server {
    /// `respond` gets the number of the request, starting at 1, and the request itself.
    fn start(respond: impl Fn(usize, &Request) -> Response + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&requests);
        let respond = Arc::new(respond);
        let count = Arc::new(AtomicUsize::new(0));
        thread::spawn(move || {
            for stream in listener.incoming() {
                let (log, respond) = (Arc::clone(&log), Arc::clone(&respond));
                let count = Arc::clone(&count);
                thread::spawn(move || {
                    let mut stream = stream.unwrap();
                    let request = read(&stream);
                    let response = respond(count.fetch_add(1, Ordering::SeqCst) + 1, &request);
                    log.lock().unwrap().push(request);
                    let _ = write!(
                        stream,
                        "HTTP/1.1 {} Status\r\n{}connection: close\r\ncontent-length: {}\r\n\r\n{}",
                        response.status,
                        response.headers,
                        response.body.len(),
                        response.body
                    );
                });
            }
        });
        Self { url, requests }
    }

    fn config(&self) -> OpenAiConfig {
        OpenAiConfig {
            retry_delay: Duration::from_millis(1),
            ..OpenAiConfig::new(&self.url, "some-model")
        }
    }

    fn request_count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }
}

fn read(stream: &TcpStream) -> Request {
    let mut reader = BufReader::new(stream);
    let mut head = String::new();
    while !head.ends_with("\r\n\r\n") {
        assert_ne!(reader.read_line(&mut head).unwrap(), 0);
    }
    let head = head.to_lowercase();
    let length = head
        .lines()
        .find_map(|line| line.strip_prefix("content-length: "))
        .unwrap();
    let mut body = vec![0; length.parse().unwrap()];
    reader.read_exact(&mut body).unwrap();
    Request {
        head,
        body: serde_json::from_slice(&body).unwrap(),
    }
}

fn label_two(config: OpenAiConfig) -> Result<Dataset, TeacherError> {
    let inputs = [vec![0.5, -0.5], vec![0.5, 0.5]];
    block_on(OpenAiTeacher::new(config).label(&XOR, &inputs))
}

fn targets(dataset: &Dataset) -> Vec<f32> {
    dataset.samples.iter().map(|s| s.target[0]).collect()
}

const GOOD: &str = r#"{"case_1": true, "case_2": false}"#;

#[test]
fn compiles_a_network_from_a_model_behind_http() {
    let server = Server::start(|_, request| solves(request));
    let ticks = [-0.8, -0.2, 0.2, 0.8];
    let cases = ticks.iter().flat_map(|&x| {
        ticks.iter().map(move |&y| RawCase {
            input: vec![x, y],
            expected: vec![f32::from(xor(x.into(), y.into()))],
        })
    });
    let task = Task::new(XOR, cases, []).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let service = CompilationService {
        teacher: OpenAiTeacher::new(server.config()),
        trainer: SimpleMlpTrainer::default(),
        evaluator: LocalEvalRunner::default(),
        prover: BoundProver::default(),
        store: FsArtifactStore::rooted_at(dir.path()),
        config: CompilationConfig::default(),
    };
    block_on(service.compile(&task)).unwrap();

    let usage = service.teacher.usage();
    assert_eq!(usage.requests, server.request_count() as u64);
    assert_eq!(usage.prompt_tokens, 100 * usage.requests);
    assert_eq!(usage.completion_tokens, 10 * usage.requests);
}

#[test]
fn batches_run_in_parallel_but_keep_their_order() {
    let running = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let (now, max) = (Arc::clone(&running), Arc::clone(&peak));
    let server = Server::start(move |number, request| {
        max.fetch_max(now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
        // Earlier requests take longer, so that replies overtake each other.
        thread::sleep(Duration::from_millis(60 - 10 * (number as u64).min(5)));
        now.fetch_sub(1, Ordering::SeqCst);
        solves(request)
    });
    let config = OpenAiConfig {
        batch_size: 7,
        parallel_requests: 3,
        ..server.config()
    };
    let inputs: Vec<_> = (0..50)
        .map(|i| vec![i as f32 - 24.5, if i % 3 == 0 { 1.0 } else { -1.0 }])
        .collect();
    let dataset = block_on(OpenAiTeacher::new(config).label(&XOR, &inputs)).unwrap();

    assert_eq!(server.request_count(), 8);
    assert_eq!(peak.load(Ordering::SeqCst), 3);
    for (sample, input) in dataset.samples.iter().zip(&inputs) {
        assert_eq!(sample.input, *input);
        let expected = xor(input[0].into(), input[1].into());
        assert_eq!(sample.target, [f32::from(expected)], "{input:?}");
    }
}

#[test]
fn sends_a_well_formed_request() {
    let server = Server::start(|_, _| says(GOOD));
    let mut config = OpenAiConfig {
        api_key: Some(ApiKey::new("Secret")),
        base_url: format!("{}/", server.url),
        ..server.config()
    };
    config
        .extra_body
        .insert("reasoning_effort".into(), json!("low"));
    assert_eq!(targets(&label_two(config).unwrap()), [1.0, 0.0]);

    let requests = server.requests.lock().unwrap();
    let head = &requests[0].head;
    assert!(
        head.starts_with("post /v1/chat/completions http/1.1"),
        "{head}"
    );
    assert!(head.contains("authorization: bearer secret\r\n"), "{head}");
    assert!(
        head.contains("content-type: application/json\r\n"),
        "{head}"
    );
    let body = &requests[0].body;
    assert_eq!(body["model"], "some-model");
    assert_eq!(body["reasoning_effort"], "low");
    assert_eq!(body["response_format"]["type"], "json_schema");
}

#[test]
fn works_without_a_key_and_without_response_format() {
    let server = Server::start(|_, _| says(&format!("Sure!\n```json\n{GOOD}\n```")));
    let config = OpenAiConfig {
        reply_format: ReplyFormat::Text,
        ..server.config()
    };
    assert_eq!(targets(&label_two(config).unwrap()), [1.0, 0.0]);
    let requests = server.requests.lock().unwrap();
    assert!(!requests[0].head.contains("authorization"));
    assert_eq!(requests[0].body.get("response_format"), None);
}

#[test]
fn temporary_problems_are_retried() {
    let server = Server::start(|number, _| match number {
        1 => status(500, json!({ "error": { "message": "oops" } })),
        2 => status(
            429,
            json!({ "error": { "message": "slow down", "type": "rate_limit_error" } }),
        ),
        3 => says(r#"{"case_1": true}"#),
        // Reported with status 200, as some gateways do.
        4 => status(
            200,
            json!({ "error": { "message": "upstream is down", "code": 502 } }),
        ),
        _ => says(GOOD),
    });
    assert_eq!(targets(&label_two(server.config()).unwrap()), [1.0, 0.0]);
    assert_eq!(server.request_count(), 5);
}

#[test]
fn retrying_ends_eventually() {
    let server = Server::start(|_, _| says("I would rather write a poem."));
    let config = OpenAiConfig {
        max_attempts: 3,
        ..server.config()
    };
    let error = label_two(config).unwrap_err().to_string();
    assert!(error.contains("rather write a poem"), "{error}");
    assert_eq!(server.request_count(), 3);
}

#[test]
fn a_requested_pause_is_respected() {
    let server = Server::start(|number, _| match number {
        1 => Response {
            headers: "retry-after-ms: 150\r\n",
            ..status(429, json!({}))
        },
        _ => says(GOOD),
    });
    let start = Instant::now();
    label_two(server.config()).unwrap();
    assert!(start.elapsed() >= Duration::from_millis(150));

    // But not if it takes forever.
    let server = Server::start(|_, _| Response {
        headers: "retry-after: 3600\r\n",
        ..status(429, json!({ "error": { "message": "come back later" } }))
    });
    let error = label_two(server.config()).unwrap_err().to_string();
    assert!(error.contains("come back later"), "{error}");
    assert_eq!(server.request_count(), 1);
}

#[test]
fn permanent_problems_are_reported_right_away() {
    let error = |message: &str, code: &str| json!({ "error": { "message": message, "type": "some_type", "code": code } });
    let choice = |finish_reason: &str, refusal: Value| {
        json!({ "choices": [{
            "finish_reason": finish_reason,
            "message": { "content": "{", "refusal": refusal },
        }] })
    };
    for (status_code, body, hint) in [
        (401, error("Incorrect API key", "invalid_api_key"), "401"),
        (400, error("Unknown field", "unknown"), "Unknown field"),
        (429, error("Pay up", "insufficient_quota"), "Pay up"),
        (
            429,
            error("No credit", "credit_balance_exhausted"),
            "No credit",
        ),
        // The way Ollama and FastAPI-based servers phrase it.
        (
            404,
            json!({ "error": "model not found" }),
            "model not found",
        ),
        (422, json!({ "detail": "bad schema" }), "bad schema"),
        (308, json!("moved"), "308"),
        (200, choice("length", Value::Null), "smaller `batch_size`"),
        (
            200,
            choice("stop", json!("No way.")),
            "refused to answer: No way.",
        ),
    ] {
        let response = body.clone();
        let server = Server::start(move |_, _| status(status_code, response.clone()));
        let config = OpenAiConfig {
            api_key: Some(ApiKey::new("top-secret")),
            ..server.config()
        };
        let error = label_two(config).unwrap_err();
        assert!(error.to_string().contains(hint), "{body} gave {error}");
        assert!(!format!("{error:?}").contains("top-secret"));
        assert_eq!(server.request_count(), 1, "{body} was retried");
    }
}

#[test]
fn a_failed_batch_stops_the_others() {
    let server = Server::start(|_, _| status(401, json!({ "error": { "message": "no" } })));
    let config = OpenAiConfig {
        batch_size: 1,
        parallel_requests: 2,
        ..server.config()
    };
    let teacher = OpenAiTeacher::new(config);
    assert!(block_on(teacher.synthesize_dataset(&XOR, 100)).is_err());
    assert!(server.request_count() <= 4, "{}", server.request_count());
}

#[test]
fn silent_and_absent_servers_do_not_block_forever() {
    let server = Server::start(|_, _| {
        thread::sleep(Duration::from_secs(30));
        says(GOOD)
    });
    let impatient = |url: &str| OpenAiConfig {
        timeout: Duration::from_millis(100),
        max_attempts: 2,
        retry_delay: Duration::from_millis(1),
        ..OpenAiConfig::new(url, "some-model")
    };
    let start = Instant::now();
    let error = label_two(impatient(&server.url)).unwrap_err().to_string();
    assert!(
        error.contains("no response from http://127.0.0.1"),
        "{error}"
    );
    // Port 9 is reserved for a service nobody runs.
    assert!(label_two(impatient("http://127.0.0.1:9/v1")).is_err());
    assert!(start.elapsed() < Duration::from_secs(10));
}

#[test]
fn servers_that_know_fewer_formats_work_too() {
    // DeepSeek's doesn't know schemas, and some don't know any format.
    for known in ["json_object", "none"] {
        let server = Server::start(
            move |_, request| match request.body["response_format"]["type"].as_str() {
                Some(format) if format != known => status(
                    400,
                    json!({ "error": { "message": "This response_format type is unavailable now" } }),
                ),
                _ => solves(request),
            },
        );
        let config = OpenAiConfig {
            parallel_requests: 1,
            batch_size: 10,
            ..server.config()
        };
        let teacher = OpenAiTeacher::new(config);
        let dataset = block_on(teacher.synthesize_dataset(&XOR, 40)).unwrap();
        assert_eq!(dataset.len(), 40);
        // It only has to find that out once.
        let refused = if known == "none" { 2 } else { 1 };
        assert_eq!(server.request_count(), 4 + refused);
    }
}
