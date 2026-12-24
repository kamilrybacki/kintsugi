//! The conversation with the model: describing the task and reading the answers.
//!
//! Every input gets a key (`case_1`, `case_2`, ..) and the reply is one object with exactly these
//! keys. That way an answer cannot slip to the wrong input, and a schema can demand completeness.

use std::fmt::Write;

use kintsugi::domain::{Feature, FeatureKind, FunctionSpec};
use serde_json::{Map, Value, json};

use super::client::excerpt;
use super::config::{OpenAiConfig, ReplyFormat};

const INSTRUCTIONS: &str = "\
You provide the training labels for a small neural network that is going to replace a function. \
You get a description of the function and a list of inputs. For each input, state what the function \
returns. Judge every case on its own, only by the description, and take the numbers literally.";

/// The body of a request that labels `inputs`.
pub(super) fn request(config: &OpenAiConfig, spec: &FunctionSpec, inputs: &[Vec<f32>]) -> Value {
    let mut body = json!({
        "model": config.model,
        "messages": [
            // The part that never changes comes first, so that servers can cache it.
            { "role": "system", "content": task(spec) },
            { "role": "user", "content": cases(spec, inputs) },
        ],
    });
    match config.reply_format {
        ReplyFormat::JsonSchema => {
            body["response_format"] = json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "labels",
                    "strict": true,
                    "schema": reply_schema(spec, inputs.len()),
                },
            });
        }
        ReplyFormat::JsonObject => body["response_format"] = json!({ "type": "json_object" }),
        ReplyFormat::Text => {}
    }
    for (field, value) in &config.extra_body {
        body[field] = value.clone();
    }
    body
}

fn task(spec: &FunctionSpec) -> String {
    let answer = match spec.outputs {
        [output] => type_name(output).to_owned(),
        outputs => {
            let fields: Vec<_> = names(outputs)
                .iter()
                .zip(outputs)
                .map(|(name, output)| format!("\"{name}\": {}", type_name(output)))
                .collect();
            format!("{{{}}}", fields.join(", "))
        }
    };
    format!(
        "{INSTRUCTIONS}\n\n\
         Function: {}\n\
         Description: {}\n\n\
         Input:\n{}\n\
         Output:\n{}\n\
         Reply with nothing but a JSON object that has one entry per case, in this form:\n\
         {{\"case_1\": {answer}, \"case_2\": {answer}, ...}}",
        spec.name,
        spec.behavior,
        describe(spec.inputs),
        describe(spec.outputs),
    )
}

fn describe(features: &[Feature]) -> String {
    let mut text = String::new();
    for (name, feature) in names(features).iter().zip(features) {
        let _ = writeln!(text, "- {name}: {}", expected(feature));
    }
    text
}

fn expected(feature: &Feature) -> String {
    match feature.kind {
        FeatureKind::Range { min, max } => format!("number between {min} and {max}"),
        FeatureKind::Flag | FeatureKind::Real => type_name(feature).to_owned(),
    }
}

fn cases(spec: &FunctionSpec, inputs: &[Vec<f32>]) -> String {
    let names = names(spec.inputs);
    let mut text = String::new();
    for (index, input) in inputs.iter().enumerate() {
        let fields: Vec<_> = names
            .iter()
            .zip(spec.inputs)
            .zip(input)
            .map(|((name, feature), &value)| match feature.kind {
                FeatureKind::Flag => format!("\"{name}\": {}", value > 0.5),
                FeatureKind::Range { .. } | FeatureKind::Real => format!("\"{name}\": {value}"),
            })
            .collect();
        let _ = writeln!(text, "{}: {{{}}}", key(index), fields.join(", "));
    }
    text
}

/// Restricted to what strict mode allows: every property required, no others permitted.
fn reply_schema(spec: &FunctionSpec, count: usize) -> Value {
    let object = |properties: Map<String, Value>| {
        json!({
            "type": "object",
            "required": properties.keys().collect::<Vec<_>>(),
            "properties": properties,
            "additionalProperties": false,
        })
    };
    let answer = match spec.outputs {
        [output] => json!({ "type": type_name(output) }),
        outputs => object(
            names(outputs)
                .into_iter()
                .zip(outputs)
                .map(|(name, output)| (name, json!({ "type": type_name(output) })))
                .collect(),
        ),
    };
    object(
        (0..count)
            .map(|index| (key(index), answer.clone()))
            .collect(),
    )
}

/// One target vector per case, or what is wrong with the reply.
pub(super) fn read_reply(
    spec: &FunctionSpec,
    count: usize,
    reply: &str,
) -> Result<Vec<Vec<f32>>, String> {
    let answers = find_object(reply)
        .ok_or_else(|| format!("expected a JSON object, got `{}`", excerpt(reply)))?;
    let names = names(spec.outputs);
    (0..count)
        .map(|index| {
            let key = key(index);
            let answer = answers.get(&key).ok_or(format!("`{key}` is missing"))?;
            spec.outputs
                .iter()
                .zip(&names)
                .map(|(output, name)| {
                    let value = match spec.outputs {
                        [_] => answer,
                        _ => &answer[name],
                    };
                    read_value(output, value).ok_or_else(|| {
                        format!("`{key}` should be {}, got {value}", expected(output))
                    })
                })
                .collect()
        })
        .collect()
}

fn read_value(feature: &Feature, value: &Value) -> Option<f32> {
    match feature.kind {
        FeatureKind::Flag => value.as_bool().map(f32::from),
        FeatureKind::Real => value.as_f64().map(|value| value as f32),
        FeatureKind::Range { min, max } => {
            let value = value.as_f64()? as f32;
            (min..=max).contains(&value).then_some(value)
        }
    }
}

/// Finds the answer in replies that were not forced to be pure JSON: models like to think aloud
/// first or to wrap the result in a code block.
fn find_object(reply: &str) -> Option<Map<String, Value>> {
    let reply = match reply.rsplit_once("</think>") {
        Some((_, answer)) => answer,
        None => reply,
    };
    let start = reply.find('{')?;
    serde_json::Deserializer::from_str(&reply[start..])
        .into_iter()
        .next()?
        .ok()
}

fn key(index: usize) -> String {
    format!("case_{}", index + 1)
}

fn type_name(feature: &Feature) -> &'static str {
    match feature.kind {
        FeatureKind::Flag => "boolean",
        FeatureKind::Range { .. } | FeatureKind::Real => "number",
    }
}

/// Feature names, numbered if they are not unique, as with plain arrays.
fn names(features: &[Feature]) -> Vec<String> {
    let is_unique = |feature: &Feature| {
        let same = features.iter().filter(|other| other.name == feature.name);
        same.count() == 1
    };
    features
        .iter()
        .enumerate()
        .map(|(index, feature)| {
            if is_unique(feature) {
                feature.name.to_owned()
            } else {
                format!("{}_{}", feature.name, index + 1)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::SAMPLE_SPEC as SPEC;

    const TWO_OUTPUTS: FunctionSpec = {
        const INPUTS: &[Feature] = &[Feature::real("value"); 2];
        const OUTPUTS: &[Feature] = &[Feature::flag("alarm"), Feature::range("delay", 0.0, 60.0)];
        FunctionSpec {
            inputs: INPUTS,
            outputs: OUTPUTS,
            ..SPEC
        }
    };

    fn config(reply_format: ReplyFormat) -> OpenAiConfig {
        OpenAiConfig {
            reply_format,
            ..OpenAiConfig::new("http://localhost", "some-model")
        }
    }

    #[test]
    fn the_prompt_says_everything_a_reader_needs() {
        let inputs = [vec![7.5, 0.0], vec![0.1, 1.0]];
        let body = request(&config(ReplyFormat::Text), &SPEC, &inputs);
        let system = body["messages"][0]["content"].as_str().unwrap();
        assert!(system.contains("Function: overloaded"));
        assert!(system.contains("Description: Is the machine overloaded?"));
        assert!(system.contains("- load: number between 0 and 10"));
        assert!(system.contains("- idle: boolean"));
        assert!(system.contains(r#"{"case_1": boolean, "case_2": boolean, ...}"#));
        assert_eq!(
            body["messages"][1]["content"],
            "case_1: {\"load\": 7.5, \"idle\": false}\n\
             case_2: {\"load\": 0.1, \"idle\": true}\n"
        );
    }

    #[test]
    fn unnamed_and_multiple_features_are_told_apart() {
        let body = request(&config(ReplyFormat::Text), &TWO_OUTPUTS, &[vec![1.0, -2.0]]);
        let system = body["messages"][0]["content"].as_str().unwrap();
        assert!(system.contains(r#""case_1": {"alarm": boolean, "delay": number}"#));
        assert_eq!(
            body["messages"][1]["content"],
            "case_1: {\"value_1\": 1, \"value_2\": -2}\n"
        );
        assert_eq!(
            read_reply(
                &TWO_OUTPUTS,
                1,
                r#"{"case_1": {"delay": 12.5, "alarm": true}}"#
            ),
            Ok(vec![vec![1.0, 12.5]])
        );
    }

    #[test]
    fn the_schema_demands_every_case_in_order() {
        let body = request(
            &config(ReplyFormat::JsonSchema),
            &SPEC,
            &vec![vec![0.0; 2]; 11],
        );
        let format = &body["response_format"];
        assert_eq!(format["type"], "json_schema");
        assert_eq!(format["json_schema"]["strict"], true);

        let schema = &format["json_schema"]["schema"];
        assert_eq!(schema["additionalProperties"], false);
        let keys: Vec<_> = (1..=11).map(|i| format!("case_{i}")).collect();
        assert_eq!(schema["required"], json!(keys));
        // Not a given: sorted alphabetically, `case_10` would precede `case_2`.
        assert!(
            schema["properties"]
                .as_object()
                .unwrap()
                .keys()
                .eq(keys.iter())
        );
        assert_eq!(schema["properties"]["case_1"], json!({ "type": "boolean" }));
    }

    #[test]
    fn only_what_was_asked_for_is_sent() {
        let mut config = config(ReplyFormat::Text);
        let body = request(&config, &SPEC, &[vec![0.0; 2]]);
        assert!(
            body.as_object()
                .unwrap()
                .keys()
                .eq(["model", "messages"].iter())
        );

        config.extra_body.insert("temperature".into(), json!(0));
        config.extra_body.insert("model".into(), json!("other"));
        let body = request(&config, &SPEC, &[vec![0.0; 2]]);
        assert_eq!(body["temperature"], 0);
        assert_eq!(body["model"], "other");

        config.reply_format = ReplyFormat::JsonObject;
        let body = request(&config, &SPEC, &[vec![0.0; 2]]);
        assert_eq!(body["response_format"], json!({ "type": "json_object" }));
    }

    #[test]
    fn answers_are_found_in_chatty_replies() {
        for reply in [
            r#"{"case_1": true, "case_2": false}"#,
            r#"{"case_2": false, "case_1": true}"#,
            "```json\n{\"case_1\": true, \"case_2\": false}\n```\nLet me know!",
            "<think>{\"case_1\": false}? No.</think>\n{\"case_1\": true, \"case_2\": false}",
        ] {
            assert_eq!(
                read_reply(&SPEC, 2, reply),
                Ok(vec![vec![1.0], vec![0.0]]),
                "{reply}"
            );
        }
    }

    #[test]
    fn incomplete_or_mistyped_answers_are_errors() {
        for (reply, hint) in [
            ("I cannot do that.", "expected a JSON object"),
            (r#"{"case_1": true, "case_"#, "expected a JSON object"),
            (r#"{"case_1": true}"#, "`case_2` is missing"),
            (r#"{"case_1": true, "case_2": "no"}"#, "`case_2` should be"),
            (r#"{"case_1": true, "case_2": null}"#, "`case_2` should be"),
        ] {
            let error = read_reply(&SPEC, 2, reply).unwrap_err();
            assert!(error.contains(hint), "{reply} gave {error}");
        }

        let error = read_reply(
            &TWO_OUTPUTS,
            1,
            r#"{"case_1": {"alarm": true, "delay": -95}}"#,
        );
        assert_eq!(
            error.unwrap_err(),
            "`case_1` should be number between 0 and 60, got -95"
        );
    }
}
