//! Spells things out in Lean.

use std::fmt::Write;

use kintsugi::domain::{Condition, FeatureKind, RawLaw};
use kintsugi::{FunctionSpec, WeightArtifact};

use super::certificate::{Certificate, Tolerance};

pub(super) fn network(
    spec: &FunctionSpec,
    weights: &WeightArtifact,
    tolerance: &Tolerance,
) -> String {
    let shape = weights.shape;
    let inputs = spec.inputs.iter().map(|feature| match feature.kind {
        FeatureKind::Flag => ".flag".to_owned(),
        FeatureKind::Range { min, max } => {
            format!(".range {} {}", argument(min.into()), argument(max.into()))
        }
        FeatureKind::Real => ".real".to_owned(),
    });
    let (hidden, output) = weights
        .params
        .split_at(shape.neurons() * (shape.inputs + 1));
    let layer = |params: &[f32], inputs: usize, neurons: usize| {
        let (rows, biases) = params.split_at(inputs * neurons);
        let neurons = rows.chunks_exact(inputs).zip(biases).map(|(row, &bias)| {
            let row = row.iter().map(|&weight| float(weight.into()));
            format!("⟨{}, {}⟩", list(row), float(bias.into()))
        });
        block(neurons, "    ")
    };
    format!(
        "def network : Network where\n  \
         inputs := {}\n  hidden := {}\n  output := {}\n  \
         hiddenSlack := {}\n  outputSlack := {}\n",
        list(inputs),
        layer(hidden, shape.inputs, shape.neurons()),
        layer(output, shape.neurons(), shape.outputs),
        float(tolerance.hidden),
        float(tolerance.output),
    )
}

pub(super) fn theorem(
    spec: &FunctionSpec,
    law: &RawLaw,
    number: usize,
    certificates: &[Certificate],
) -> String {
    let names = names(spec);
    let mut hypotheses = String::new();
    let mut limits = Vec::new();
    let mut evidence = Vec::new();
    let mut count = 0;
    let mut assume = |statement: String| {
        count += 1;
        let name = format!("h{}", subscript(count));
        let _ = write!(hypotheses, "\n    ({name} : {statement})");
        name
    };
    for (feature, name) in spec.inputs.iter().zip(&names) {
        let (mut flag, mut low, mut high) = (None, None::<f32>, None::<f32>);
        for condition in law
            .conditions
            .iter()
            .filter(|c| c.feature() == feature.name)
        {
            match *condition {
                Condition::Is(_) => flag = Some(true),
                Condition::IsNot(_) => flag = Some(false),
                Condition::AtLeast(_, t) => low = Some(low.map_or(t, |low| low.max(t))),
                Condition::AtMost(_, t) => high = Some(high.map_or(t, |high| high.min(t))),
            }
        }
        let low = low.map(|t| fraction(t.into()));
        let high = high.map(|t| fraction(t.into()));
        let (limit, proof) = match (flag, low, high) {
            (Some(true), ..) => (".on".to_owned(), assume(format!("1 / 2 < {name}"))),
            (Some(false), ..) => (".off".to_owned(), assume(format!("{name} ≤ 1 / 2"))),
            (None, None, None) => (".any".to_owned(), "trivial".to_owned()),
            (None, Some(t), None) => (format!(".atLeast ({t})"), assume(format!("{t} ≤ {name}"))),
            (None, None, Some(t)) => (format!(".atMost ({t})"), assume(format!("{name} ≤ {t}"))),
            (None, Some(low), Some(high)) => {
                let above = assume(format!("{low} ≤ {name}"));
                let below = assume(format!("{name} ≤ {high}"));
                (
                    format!(".within ({low}) ({high})"),
                    format!("⟨{above}, {below}⟩"),
                )
            }
        };
        limits.push(limit);
        evidence.push(proof);
    }
    evidence.push("trivial".to_owned());

    let input = names.join(", ");
    let variables = names.join(" ");
    let expected = list(law.expected.iter().map(|&flag| (flag > 0.5).to_string()));
    let arguments = std::iter::once(variables.clone())
        .chain((1..=count).map(|index| format!("h{}", subscript(index))))
        .collect::<Vec<_>>()
        .join(" ");
    let text = comment(&law.to_string());
    let proofs = block(certificates.iter().map(certificate), "      ");
    format!(
        "/-- {text} -/\n\
         theorem law_{number} ({variables} : Rat){hypotheses} :\n    \
         network.Answers [{input}] {expected} :=\n  \
         Network.sound (limits := {limits}) {proofs}\n    \
         (by decide +kernel) ⟨{evidence}⟩\n\n\
         /-- The same without any rounding. -/\n\
         theorem law_{number}_exact ({variables} : Rat){hypotheses} :\n    \
         network.run [{input}] = {expected} :=\n  \
         (law_{number} {arguments}).exact (by decide +kernel) (by decide +kernel)\n\n\
         #print axioms law_{number}\n",
        limits = list(limits),
        evidence = evidence.join(", "),
    )
}

fn certificate(certificate: &Certificate) -> String {
    match certificate {
        Certificate::Lines(lines) => {
            let lines = (lines.iter())
                .map(|line| format!("⟨{}, {}⟩", float(line.slope), float(line.offset)));
            format!(".lines {}", list(lines))
        }
        Certificate::Split {
            slot,
            at,
            below,
            above,
        } => format!(
            ".split {slot} {}\n      ({})\n      ({})",
            argument(*at),
            self::certificate(below),
            self::certificate(above),
        ),
    }
}

/// Names for the inputs that Lean accepts and that differ from each other.
fn names(spec: &FunctionSpec) -> Vec<String> {
    let is_unique = (spec.inputs.iter().enumerate())
        .all(|(index, a)| spec.inputs[..index].iter().all(|b| a.name != b.name));
    (spec.inputs.iter().enumerate())
        .map(|(index, feature)| {
            if is_unique {
                identifier(feature.name)
            } else {
                format!("x{}", subscript(index + 1))
            }
        })
        .collect()
}

pub(super) fn identifier(name: &str) -> String {
    const RESERVED: &[&str] = &[
        "at",
        "by",
        "class",
        "def",
        "deriving",
        "do",
        "else",
        "end",
        "example",
        "exists",
        "extends",
        "false",
        "for",
        "forall",
        "from",
        "fun",
        "have",
        "if",
        "import",
        "in",
        "inductive",
        "infix",
        "instance",
        "let",
        "local",
        "macro",
        "match",
        "meta",
        "mut",
        "mutual",
        "namespace",
        "network",
        "notation",
        "open",
        "partial",
        "postfix",
        "prefix",
        "private",
        "protected",
        "public",
        "return",
        "section",
        "set_option",
        "show",
        "structure",
        "suffices",
        "syntax",
        "then",
        "theorem",
        "true",
        "unless",
        "universe",
        "unsafe",
        "using",
        "variable",
        "where",
        "while",
        "with",
    ];
    let is_plain = name.starts_with(|c: char| c.is_ascii_alphabetic())
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if is_plain && !RESERVED.contains(&name) {
        return name.to_owned();
    }
    let quotable = name.replace(['«', '»', '\n'], "_");
    format!("«{quotable}»")
}

/// Text that cannot end the comment it is put into.
pub(super) fn comment(text: &str) -> String {
    text.replace("-/", "- /").replace("/-", "/ -")
}

fn list(items: impl IntoIterator<Item = String>) -> String {
    format!("[{}]", items.into_iter().collect::<Vec<_>>().join(", "))
}

/// Like [`list`], one item per line.
fn block(items: impl IntoIterator<Item = String>, indent: &str) -> String {
    let separator = format!(",\n{indent}");
    let items = items.into_iter().collect::<Vec<_>>().join(&separator);
    format!("[\n{indent}{items}]")
}

/// Numerator and the exponent of a power of two as denominator. Exact.
fn dyadic(value: f64) -> (i128, u32) {
    assert!(value.is_finite(), "only finite numbers end up in a proof");
    let (mut mantissa, mut shift) = (value, 0);
    while mantissa.fract() != 0.0 {
        mantissa *= 2.0;
        shift += 1;
    }
    (mantissa as i128, shift)
}

fn float(value: f64) -> String {
    match dyadic(value) {
        (mantissa, 0) => mantissa.to_string(),
        (mantissa @ ..0, shift) => format!("float ({mantissa}) {shift}"),
        (mantissa, shift) => format!("float {mantissa} {shift}"),
    }
}

/// Like [`float`], fit to be passed to a function.
fn argument(value: f64) -> String {
    match float(value) {
        text if text.contains(' ') || text.starts_with('-') => format!("({text})"),
        text => text,
    }
}

/// For people to read.
fn fraction(value: f64) -> String {
    match dyadic(value) {
        (mantissa, 0) => mantissa.to_string(),
        (mantissa, shift) => format!("{mantissa} / {}", 1_u128 << shift),
    }
}

fn subscript(number: usize) -> String {
    (number.to_string().bytes())
        .map(|digit| char::from_u32(0x2080 + u32::from(digit - b'0')).expect("a digit"))
        .collect()
}
