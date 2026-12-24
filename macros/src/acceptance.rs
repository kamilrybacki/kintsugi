/// Parsed form of `acceptance = "Pass rate >= 0.98, latency < 100us"`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Acceptance {
    pub(crate) min_pass_rate: f32,
    pub(crate) max_latency_ns: Option<u64>,
}

pub(crate) fn parse(text: &str) -> Result<Acceptance, String> {
    let (mut pass_rate, mut latency) = (None, None);
    for clause in text.split(',') {
        let clause = clause.trim().to_lowercase();
        let operator = clause
            .find(['<', '>', '='])
            .ok_or_else(|| format!("`{clause}` is not a comparison"))?;
        let (metric, comparison) = clause.split_at(operator);
        let previous = match metric.trim() {
            "pass rate" | "pass_rate" => pass_rate
                .replace(parse_pass_rate(comparison)?)
                .map(|_| "pass rate"),
            "latency" => latency
                .replace(parse_latency(comparison)?)
                .map(|_| "latency"),
            other => {
                return Err(format!(
                    "unknown metric `{other}`; expected `pass rate` or `latency`"
                ));
            }
        };
        if let Some(metric) = previous {
            return Err(format!("{metric} is given more than once"));
        }
    }
    Ok(Acceptance {
        min_pass_rate: pass_rate
            .ok_or("a minimum pass rate is required, e.g. `pass rate >= 0.98`")?,
        max_latency_ns: latency,
    })
}

fn parse_pass_rate(comparison: &str) -> Result<f32, String> {
    let value = comparison
        .strip_prefix(">=")
        .ok_or("write the pass rate as a minimum: `pass rate >= 0.98`")?
        .trim();
    let (digits, scale) = match value.strip_suffix('%') {
        Some(percent) => (percent.trim(), 100.0),
        None => (value, 1.0),
    };
    let rate = digits
        .parse::<f32>()
        .map_err(|_| format!("`{value}` is not a number"))?
        / scale;
    if (0.0..=1.0).contains(&rate) {
        Ok(rate)
    } else {
        Err(format!("a pass rate of {value} is outside 0..=1"))
    }
}

fn parse_latency(comparison: &str) -> Result<u64, String> {
    let value = comparison
        .strip_prefix('<')
        .filter(|rest| !rest.starts_with('='))
        .ok_or("write the latency as an upper bound: `latency < 100us`")?
        .trim();
    let unit_at = value
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .ok_or_else(|| format!("`{value}` needs a unit: ns, us, ms or s"))?;
    let (digits, unit) = value.split_at(unit_at);
    let nanoseconds = match unit.trim() {
        "ns" => 1.0,
        // Micro sign and Greek mu look the same.
        "us" | "\u{b5}s" | "\u{3bc}s" => 1e3,
        "ms" => 1e6,
        "s" => 1e9,
        other => return Err(format!("unknown unit `{other}`; expected ns, us, ms or s")),
    };
    match digits.parse::<f64>() {
        Ok(number) if number * nanoseconds >= 1.0 => Ok((number * nanoseconds).round() as u64),
        _ => Err(format!("`{value}` is not a positive duration")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn accept(min_pass_rate: f32, max_latency_ns: Option<u64>) -> Result<Acceptance, String> {
        Ok(Acceptance {
            min_pass_rate,
            max_latency_ns,
        })
    }

    #[test]
    fn understands_common_spellings() {
        assert_eq!(
            parse("Pass rate >= 0.98, latency < 100us"),
            accept(0.98, Some(100_000))
        );
        assert_eq!(parse("pass_rate>=98%"), accept(0.98, None));
        assert_eq!(
            parse("latency < 1.5 ms, PASS RATE >= 1"),
            accept(1.0, Some(1_500_000))
        );
        assert_eq!(
            parse("pass rate >= 1, latency < 5\u{b5}s"),
            parse("pass rate >= 1, latency < 5\u{3bc}s")
        );
    }

    #[test]
    fn explains_what_is_wrong() {
        for (text, hint) in [
            ("", "not a comparison"),
            ("latency < 1ms", "minimum pass rate is required"),
            ("pass rate > 0.9", "as a minimum"),
            ("pass rate >= 98", "outside 0..=1"),
            ("pass rate >= high", "not a number"),
            ("pass rate >= 1, latency < 100", "needs a unit"),
            ("pass rate >= 1, latency <= 1ms", "upper bound"),
            ("pass rate >= 1, latency < 0us", "not a positive duration"),
            ("pass rate >= 1, latency < 3h", "unknown unit"),
            ("accuracy >= 1", "unknown metric"),
            ("pass rate >= 1, pass rate >= 0.5", "more than once"),
        ] {
            let error = parse(text).unwrap_err();
            assert!(error.contains(hint), "{text:?} gave {error:?}");
        }
    }
}
