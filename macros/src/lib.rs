//! `#[nematic_fn]` and `#[derive(Features)]`, re-exported by `nemalite`.

mod args;
mod expand;
mod features;
mod hash;

use proc_macro::TokenStream;
use syn::parse_macro_input;

/// Declares a function by its behavior and runs it as a micro neural network.
///
/// ```ignore
/// #[nematic_fn(
///     behavior = "Determines whether a support ticket is an urgent infrastructure outage.",
///     eval_suite = [test_outages, test_billing],
///     always = [never_for_billing], // optional: laws to prove
///     hidden = 16, // optional: neurons in the hidden layer, or `auto` to let the network find out
/// )]
/// fn is_urgent(input: TicketFeatures) -> bool;
/// ```
///
/// - The input type implements `nemalite::FeatureEncode`, the output type `nemalite::FeatureDecode`.
/// - An eval suite is a function `fn() -> Vec<nemalite::EvalCase<Input, Output>>`.
/// - A law is a function `fn() -> nemalite::law::Law<Output>`.
/// - The declaration has to be at module level.
///
/// `is_urgent(ticket)` runs the frozen weights from `.nemalite/artifacts/`, embedded at compile time.
/// Missing, corrupt or outdated weights are compile errors.
///
/// With nemalite's `online-tuning` feature there is also a module of the same name with
/// `is_urgent::unfreeze()` and `is_urgent::freeze()`.
///
/// A macro cannot tell Cargo that it looked for a file that did not exist. For the first frozen
/// weights to be noticed without touching the source, add this `build.rs`:
///
/// ```ignore
/// fn main() {
///     println!("cargo::rerun-if-changed=.nemalite");
/// }
/// ```
#[proc_macro_attribute]
pub fn nematic_fn(args: TokenStream, item: TokenStream) -> TokenStream {
    let args = parse_macro_input!(args as args::Args);
    let declaration = parse_macro_input!(item as args::Declaration);
    expand::expand(&args, &declaration).into()
}

/// Lets a network read a type, and answer with it.
///
/// ```ignore
/// #[derive(Features)]
/// struct Ticket {
///     /// In percent.
///     #[range(0.0..=100.0)]
///     error_rate: f32,
///     #[range(0..=10_000)]
///     affected_users: u32,
///     mentions_outage: bool,
///     plan: Plan,
/// }
///
/// #[derive(Features)]
/// enum Plan { Free, Team, Enterprise }
/// ```
///
/// - A `bool` is a yes or no.
/// - A number needs the range of its values, or `#[unscaled]` if it's always about as big as 1.
///   Values beyond the range count as the end of it.
/// - An enum without data is one option out of several. Each is a flag with its name in lower case,
///   which laws can refer to: `is("enterprise")`.
/// - Any other field has to implement `nemalite::FeatureEncode`, for example with this derive. Its
///   features take the place of the field.
///
/// Enums also work as an answer, and so do structs with nothing but `bool`s or nothing but `f32`s.
#[proc_macro_derive(Features, attributes(range, unscaled))]
pub fn features(item: TokenStream) -> TokenStream {
    let input = parse_macro_input!(item as syn::DeriveInput);
    features::expand(&input)
        .unwrap_or_else(|error| error.to_compile_error())
        .into()
}
