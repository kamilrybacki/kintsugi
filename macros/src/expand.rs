use std::path::Path;

use proc_macro2::TokenStream;
use quote::{ToTokens, format_ident, quote};
use syn::ext::IdentExt;

use crate::args::{Args, Declaration, Hidden};
use crate::hash::hash;

pub(crate) fn expand(args: &Args, declaration: &Declaration) -> TokenStream {
    let artifact = format!(
        "/.seams/artifacts/{:016x}.bin",
        spec_hash(args, declaration)
    );
    let crate_root = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
    let is_frozen = Path::new(&format!("{crate_root}{artifact}")).is_file();
    generate(args, declaration, &artifact, is_frozen)
}

/// Everything that decides whether existing weights still fit.
///
/// Not included: where the function lives, so that it can be moved around, and the features of its
/// types, which a macro cannot see. The weight file has a separate fingerprint for those.
fn spec_hash(args: &Args, declaration: &Declaration) -> u64 {
    let list = |paths: &[syn::Path]| {
        let paths: Vec<_> = paths.iter().map(source_text).collect();
        paths.join(",")
    };
    let hidden = match args.hidden {
        Hidden::Neurons(neurons) => neurons.to_string(),
        Hidden::Auto => "auto".into(),
    };
    hash(&[
        &declaration.name.unraw().to_string(),
        &source_text(&declaration.input),
        &source_text(&declaration.output),
        &args.behavior,
        &list(&args.eval_suite),
        &list(&args.always),
        &hidden,
    ])
}

/// Token text without whitespace, whose placement is up to the compiler version.
fn source_text(tokens: &impl ToTokens) -> String {
    let mut text = tokens.to_token_stream().to_string();
    text.retain(|c| !c.is_whitespace());
    text
}

fn generate(
    args: &Args,
    declaration: &Declaration,
    artifact: &str,
    is_frozen: bool,
) -> TokenStream {
    let Declaration {
        attributes,
        visibility,
        name,
        parameter,
        input,
        output,
    } = declaration;
    let Args {
        behavior,
        eval_suite,
        always,
        hidden,
    } = args;
    let hidden = match hidden {
        Hidden::Neurons(neurons) => quote!(::nemalite::domain::Hidden::Neurons(#neurons)),
        Hidden::Auto => quote!(::nemalite::domain::Hidden::Grown),
    };
    let hash = spec_hash(args, declaration);
    let plain_name = name.unraw().to_string();
    let handle = format_ident!("__NEMALITE_{}", plain_name.to_uppercase());
    let handle_type = format_ident!("__nemalite_{}_handle", plain_name);
    let suite_type = quote!(&'static [::nemalite::domain::EvalSuiteFn<#input, #output>]);

    let law_type = quote!(&'static [::nemalite::domain::LawFn<#output>]);

    let embedded = quote!(::core::include_bytes!(::core::concat!(
        ::core::env!("CARGO_MANIFEST_DIR"),
        #artifact
    )));
    let baked = if is_frozen {
        quote!(::core::option::Option::Some(#embedded))
    } else {
        quote!(::core::option::Option::None)
    };
    let frozen_body = if is_frozen {
        quote!({
            const BYTES: &[u8] = #embedded;
            const HEADER: ::nemalite::inference::Header =
                ::nemalite::macro_support::verify::<#input, #output>(
                    BYTES,
                    ::nemalite::SpecHash::from_raw(#hash),
                );
            static PARAMS: [f32; HEADER.shape.param_count()] = HEADER.params(BYTES);

            let __value: #input = #parameter;
            let mut __features = [0.0_f32; HEADER.shape.inputs];
            let mut __hidden = [0.0_f32; HEADER.shape.hidden];
            let mut __output = [0.0_f32; HEADER.shape.outputs];
            ::nemalite::encoding::encode(&__value, &mut __features);
            ::nemalite::inference::Mlp::new(HEADER.shape, HEADER.activation, &PARAMS)
                .forward(&__features, &mut __hidden, &mut __output);
            ::nemalite::encoding::decode(&mut __output)
        })
    } else {
        let message = format!(
            "`{plain_name}` has no frozen weights (looked for `{}`). \
             Label some inputs and run `cargo nemalite freeze {plain_name}`, or call \
             `{plain_name}::freeze()` in a build with the `online-tuning` feature of `nemalite`. \
             https://kamilrybacki.github.io/nemalite/#cli shows both.",
            artifact.trim_start_matches('/'),
        );
        quote!({ ::core::compile_error!(#message) })
    };

    quote! {
        #(#attributes)*
        #[doc = #behavior]
        #visibility fn #name(#parameter: #input) -> #output {
            ::nemalite::__if_online_tuning!(
                { #handle.call_frozen(&#parameter) }
                { #frozen_body }
            )
        }

        // Keeps eval suites and laws type-checked in builds that have no other use for them.
        const _: #suite_type = &[#(#eval_suite),*];
        const _: #law_type = &[#(#always),*];

        ::nemalite::__if_online_tuning! {
            {
                #[allow(non_camel_case_types)]
                type #handle_type = ::nemalite::tuning::Tuned<#input, #output>;

                static #handle: #handle_type = ::nemalite::tuning::Tuned::new(
                    ::nemalite::FunctionSpec {
                        hash: ::nemalite::SpecHash::from_raw(#hash),
                        name: #plain_name,
                        module: ::core::module_path!(),
                        behavior: #behavior,
                        inputs: <#input as ::nemalite::FeatureEncode>::FEATURES,
                        outputs: <#output as ::nemalite::FeatureEncode>::FEATURES,
                        activation: <#output as ::nemalite::FeatureDecode>::ACTIVATION,
                        hidden: #hidden,
                        crate_root: ::core::env!("CARGO_MANIFEST_DIR"),
                    }
                    .validated(),
                    &[#(#eval_suite),*],
                    &[#(#always),*],
                    #baked,
                );

                /// Shadow mode of the function of the same name.
                #[allow(dead_code)]
                #visibility mod #name {
                    /// The tunable version of this function.
                    pub fn unfreeze() -> &'static super::#handle_type {
                        &super::#handle
                    }

                    /// Makes the current state of the tunable version the frozen one.
                    pub fn freeze() -> ::core::result::Result<(), ::nemalite::tuning::FreezeError> {
                        super::#handle.freeze()
                    }
                }
            }
            {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use syn::parse_str;

    fn hash_of(args: &str, declaration: &str) -> u64 {
        spec_hash(&parse_str(args).unwrap(), &parse_str(declaration).unwrap())
    }

    const ARGS: &str = r#"behavior = "b", eval_suite = [t]"#;
    const DECLARATION: &str = "fn f(x: Vec<A>) -> bool;";

    #[test]
    fn hash_ignores_formatting_and_visibility() {
        let base = hash_of(ARGS, DECLARATION);
        let same = [
            hash_of(ARGS, "/// Docs.\npub fn f(y: Vec < A >) -> bool;"),
            hash_of(&format!("{ARGS}, hidden = 16"), DECLARATION),
        ];
        assert!(same.iter().all(|other| *other == base));
    }

    #[test]
    fn hash_follows_the_spec() {
        let base = hash_of(ARGS, DECLARATION);
        let different = [
            hash_of(ARGS, "fn g(x: Vec<A>) -> bool;"),
            hash_of(ARGS, "fn f(x: Vec<B>) -> bool;"),
            hash_of(ARGS, "fn f(x: Vec<A>) -> f32;"),
            hash_of(&ARGS.replace("\"b\"", "\"c\""), DECLARATION),
            hash_of(&format!("{ARGS}, always = [l]"), DECLARATION),
            hash_of(&ARGS.replace("[t]", "[t, u]"), DECLARATION),
            hash_of(&format!("{ARGS}, hidden = 8"), DECLARATION),
            hash_of(&format!("{ARGS}, hidden = auto"), DECLARATION),
        ];
        assert!(different.iter().all(|other| *other != base));
    }

    #[test]
    fn missing_weights_are_an_error_only_in_frozen_builds() {
        let expand = |is_frozen| {
            let args = parse_str(ARGS).unwrap();
            let declaration = parse_str(DECLARATION).unwrap();
            generate(&args, &declaration, "/.seams/artifacts/x.bin", is_frozen).to_string()
        };
        assert!(expand(false).contains("compile_error"));
        assert!(!expand(false).contains("include_bytes"));
        assert!(expand(true).contains("include_bytes"));
        assert!(!expand(true).contains("compile_error"));
    }
}
