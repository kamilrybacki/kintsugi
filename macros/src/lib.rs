//! The `#[nematic_fn]` attribute macro, re-exported as `nemalite::nematic_fn`.

mod args;
mod expand;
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
/// `is_urgent(ticket)` runs the frozen weights from `.seams/artifacts/`, embedded at compile time.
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
///     println!("cargo::rerun-if-changed=.seams");
/// }
/// ```
#[proc_macro_attribute]
pub fn nematic_fn(args: TokenStream, item: TokenStream) -> TokenStream {
    let args = parse_macro_input!(args as args::Args);
    let declaration = parse_macro_input!(item as args::Declaration);
    expand::expand(&args, &declaration).into()
}
