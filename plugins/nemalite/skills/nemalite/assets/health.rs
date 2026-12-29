// The file is named after the input. It can't have the name of the function, because in tuning builds
// `needs_attention` is a module as well.
use nemalite::law::{Law, is};
use nemalite::{EvalCase, Features, nematic_fn};

// Ranges cover every value that can occur. Whatever is outside gets clamped.
#[derive(Clone, Copy, Debug, Features)]
pub struct Health {
    /// In percent.
    #[range(0.0..=100.0)]
    pub cpu: f32,
    #[range(0.0..=500.0)]
    pub errors_per_minute: f32,
    pub in_maintenance: bool,
}

// Whoever labels the inputs only sees this description, so it has to say where the line is.
#[nematic_fn(
    behavior = "Decides whether an operator should look at a host. More than 100 errors per \
                minute always deserve a look. So does a CPU above 90%, unless there are \
                practically no errors. A host in maintenance never does.",
    eval_suite = [clear_cases, close_calls],
    always = [never_in_maintenance]
)]
pub fn needs_attention(health: Health) -> bool;

fn never_in_maintenance() -> Law<bool> {
    Law::when(is("in_maintenance")).returns(false)
}

fn case(cpu: f32, errors: f32, in_maintenance: bool, expected: bool) -> EvalCase<Health, bool> {
    let health = Health {
        cpu,
        errors_per_minute: errors,
        in_maintenance,
    };
    EvalCase::new(health, expected)
}

pub fn clear_cases() -> Vec<EvalCase<Health, bool>> {
    vec![
        case(30.0, 0.0, false, false),
        case(40.0, 400.0, false, true),
        case(99.0, 450.0, true, false),
    ]
}

/// Near the line, where a network is most likely to slip.
pub fn close_calls() -> Vec<EvalCase<Health, bool>> {
    vec![
        case(50.0, 130.0, false, true),
        case(50.0, 70.0, false, false),
        case(97.0, 50.0, false, true),
        case(80.0, 50.0, false, false),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_weights_pass_the_eval_suite() {
        for case in clear_cases().into_iter().chain(close_calls()) {
            assert_eq!(
                needs_attention(case.input),
                case.expected,
                "{:?}",
                case.input
            );
        }
    }
}
