//! Findings about one function, as text and as JSON.

use std::fmt::Write;

use kintsugi::domain::{Feature, FeatureKind};
use serde_json::{Map, Value, json};

use crate::domain::{EvalFailure, Task, feature_names};

/// How a function is doing.
#[derive(Clone, Debug)]
pub(super) struct Report {
    pub(super) function: String,
    /// `frozen`, `not frozen` or `broken`.
    pub(super) state: &'static str,
    pub(super) facts: Vec<String>,
    /// Anything here makes the command fail.
    pub(super) problems: Vec<String>,
    pub(super) failing: Vec<Value>,
    pub(super) next: Option<String>,
    /// Only for programs.
    pub(super) details: Map<String, Value>,
}

impl Report {
    pub(super) fn new(task: &Task, state: &'static str) -> Self {
        Self {
            function: task.spec.path(),
            state,
            facts: Vec::new(),
            problems: Vec::new(),
            failing: Vec::new(),
            next: None,
            details: Map::new(),
        }
    }

    pub(super) fn text(&self) -> String {
        let mut text = format!("{}: {}\n", self.function, self.state);
        for fact in &self.facts {
            let _ = writeln!(text, "  {fact}");
        }
        for problem in &self.problems {
            let _ = writeln!(text, "  problem: {problem}");
        }
        if let Some(next) = &self.next {
            let _ = writeln!(text, "  next: {next}");
        }
        text
    }

    pub(super) fn json(&self) -> Value {
        let mut json = Map::new();
        json.insert("function".into(), json!(self.function));
        json.insert("state".into(), json!(self.state));
        json.insert("facts".into(), json!(self.facts));
        json.extend(self.details.clone());
        json.insert("problems".into(), json!(self.problems));
        if !self.failing.is_empty() {
            json.insert("failing_cases".into(), json!(self.failing));
        }
        json.insert("next".into(), json!(self.next));
        Value::Object(json)
    }
}

/// `1 law`, `2 laws`
pub(super) fn plural(count: usize, one: &str) -> String {
    format!("{count} {one}{}", if count == 1 { "" } else { "s" })
}

/// `error_rate=60 is_billing=false`
pub(super) fn named_values(features: &[Feature], values: &[f32]) -> String {
    let names = feature_names(features);
    let pairs = (names.iter().zip(features).zip(values)).map(|((name, feature), value)| {
        match feature.kind {
            FeatureKind::Flag if [0.0, 1.0].contains(value) => format!("{name}={}", *value == 1.0),
            _ => format!("{name}={value}"),
        }
    });
    pairs.collect::<Vec<_>>().join(" ")
}

pub(super) fn json_values(features: &[Feature], values: &[f32]) -> Value {
    let names = feature_names(features);
    let pairs = (names.into_iter().zip(features).zip(values)).map(|((name, feature), &value)| {
        let value = match feature.kind {
            FeatureKind::Flag if [0.0, 1.0].contains(&value) => json!(value == 1.0),
            _ => number(value),
        };
        (name, value)
    });
    Value::Object(pairs.collect())
}

/// The shortest number that reads back as `value`, not its long expansion as `f64`.
pub(super) fn number(value: f32) -> Value {
    value.to_string().parse().map_or(Value::Null, Value::Number)
}

pub(super) fn failure_text(task: &Task, failure: &EvalFailure) -> String {
    let spec = &task.spec;
    format!(
        "{} should give {}, gives {}",
        named_values(spec.inputs, &failure.input),
        named_values(spec.outputs, &failure.expected),
        named_values(spec.outputs, &rounded(spec.outputs, &failure.actual)),
    )
}

pub(super) fn failure_json(task: &Task, failure: &EvalFailure) -> Value {
    let spec = &task.spec;
    json!({
        "input": json_values(spec.inputs, &failure.input),
        "expected": json_values(spec.outputs, &failure.expected),
        "actual": json_values(spec.outputs, &rounded(spec.outputs, &failure.actual)),
    })
}

/// Nobody needs seven digits of a probability.
pub(super) fn rounded(features: &[Feature], values: &[f32]) -> Vec<f32> {
    let round = |(feature, value): (&Feature, &f32)| match feature.kind {
        FeatureKind::Flag => format!("{value:.3}").parse().unwrap_or(*value),
        FeatureKind::Range { .. } | FeatureKind::Real => *value,
    };
    features.iter().zip(values).map(round).collect()
}

/// The features of a function, for programs that have to fill them in.
pub(super) fn schema(features: &[Feature]) -> Value {
    let names = feature_names(features);
    let describe = |(name, feature): (String, &Feature)| match feature.kind {
        FeatureKind::Flag => json!({ "name": name, "kind": "flag" }),
        FeatureKind::Range { min, max } => {
            json!({ "name": name, "kind": "range", "min": number(min), "max": number(max) })
        }
        FeatureKind::Real => json!({ "name": name, "kind": "real" }),
    };
    names.into_iter().zip(features).map(describe).collect()
}
