use std::path::Path;

use proc_macro2::TokenStream;
use quote::{ToTokens, format_ident, quote};
use syn::ext::IdentExt;

use crate::args::{Args, Declaration, Hidden};
use crate::hash::hash;

pub(crate) fn expand(args: &Args, declaration: &Declaration) -> TokenStream {
    let artifact = format!(
        "/.nemalite/artifacts/{:016x}.{}",
        spec_hash(args, declaration),
        if args.sealed { "sealed" } else { "bin" },
    );
    let crate_root = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
    let is_frozen = Path::new(&format!("{crate_root}{artifact}")).is_file();
    generate(args, declaration, &artifact, is_frozen)
}

/// Everything that decides whether existing weights still fit.
///
/// Not included: where the function lives, so that it can be moved around, and the features of its
/// types, which a macro cannot see. The weight file has a separate fingerprint for those. Neither is
/// `sealed`, so that a function can be sealed later without losing its labels.
fn spec_hash(args: &Args, declaration: &Declaration) -> u64 {
    let list = |paths: &[syn::Path]| {
        let paths: Vec<_> = paths.iter().map(source_text).collect();
        paths.join(",")
    };
    let hidden = match args.hidden {
        Hidden::Neurons(neurons) => neurons.to_string(),
        Hidden::Auto => "auto".into(),
    };
    let mut parts = vec![
        declaration.name.unraw().to_string(),
        source_text(&declaration.input),
        source_text(&declaration.output),
        args.behavior.clone(),
        list(&args.eval_suite),
        list(&args.always),
        hidden,
    ];
    // Without goals the hash is what it was before there were any, and so are everybody's weights.
    if !args.goals.is_empty() {
        parts.push(list(&args.goals));
    }
    hash(&parts.iter().map(String::as_str).collect::<Vec<_>>())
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
        goals,
        hidden,
        sealed,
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
    let goal_type = quote!(&'static [(&'static str, ::nemalite::domain::GoalFn<#output>)]);
    let goal_names = goals.iter().map(|path| {
        let last = path.segments.last().expect("a path has a last segment");
        last.ident.unraw().to_string()
    });
    let goals = quote!(&[#((#goal_names, #goals)),*]);

    let embedded = quote!(::core::include_bytes!(::core::concat!(
        ::core::env!("CARGO_MANIFEST_DIR"),
        #artifact
    )));
    let baked = if is_frozen {
        quote!(::core::option::Option::Some(#embedded))
    } else {
        quote!(::core::option::Option::None)
    };
    let frozen_body = if is_frozen && *sealed {
        quote!({
            const HEADER: ::nemalite::inference::Header =
                ::nemalite::macro_support::verify_sealed::<#input, #output>(
                    #embedded,
                    ::nemalite::SpecHash::from_raw(#hash),
                );

            let __value: #input = #parameter;
            let mut __features = [0.0_f32; HEADER.shape.inputs];
            let mut __hidden = [0.0_f32; HEADER.shape.hidden];
            let mut __output = [0.0_f32; HEADER.shape.outputs];
            ::nemalite::encoding::answer(
                ::nemalite::inference::Packed::new(HEADER.shape, HEADER.activation, #handle.params()),
                &__value,
                [&mut __features, &mut __hidden, &mut __output],
            )
        })
    } else if is_frozen {
        quote!({
            const BYTES: &[u8] = #embedded;
            const HEADER: ::nemalite::inference::Header =
                ::nemalite::macro_support::verify::<#input, #output>(
                    BYTES,
                    ::nemalite::SpecHash::from_raw(#hash),
                );
            static PARAMS: [f32; HEADER.shape.param_count()] =
                ::nemalite::inference::pack(HEADER.shape, HEADER.params(BYTES));

            let __value: #input = #parameter;
            let mut __features = [0.0_f32; HEADER.shape.inputs];
            let mut __hidden = [0.0_f32; HEADER.shape.hidden];
            let mut __output = [0.0_f32; HEADER.shape.outputs];
            ::nemalite::encoding::answer(
                ::nemalite::inference::Packed::new(HEADER.shape, HEADER.activation, &PARAMS),
                &__value,
                [&mut __features, &mut __hidden, &mut __output],
            )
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

    let unlock = sealed.then(|| {
        quote! {
            /// Decrypts the weights with the [key](::nemalite::sealed) of this process. The first call
            /// does the same, but it can only panic if the key is missing or wrong.
            #[allow(dead_code)]
            pub fn unlock() -> ::core::result::Result<(), ::nemalite::sealed::SealError> {
                super::#handle.unlock()
            }
        }
    });
    let spec = |behavior: &str, crate_root: TokenStream| {
        quote! {
        ::nemalite::FunctionSpec {
            hash: ::nemalite::SpecHash::from_raw(#hash),
            name: #plain_name,
            module: ::core::module_path!(),
            behavior: #behavior,
            inputs: <#input as ::nemalite::FeatureEncode>::FEATURES,
            outputs: <#output as ::nemalite::FeatureEncode>::FEATURES,
            activation: <#output as ::nemalite::FeatureDecode>::ACTIVATION,
            asked: <#output as ::nemalite::FeatureDecode>::ASKED,
            hidden: #hidden,
            sealed: #sealed,
            crate_root: #crate_root,
        }
        .validated()
        }
    };
    let full_spec = spec(behavior, quote!(::core::env!("CARGO_MANIFEST_DIR")));
    // What the function is for and where it was built is nobody's business in a finished program.
    let short_spec = spec("", quote!(""));
    let input_type = format_ident!("__nemalite_{}_input", plain_name);
    let output_type = format_ident!("__nemalite_{}_output", plain_name);
    let types = quote! {
        #[allow(non_camel_case_types, dead_code)]
        type #input_type = #input;
        #[allow(non_camel_case_types, dead_code)]
        type #output_type = #output;
    };
    // A type alias for `bool` doesn't get this, which is all that a macro can tell.
    let is_flag = source_text(output) == "bool";
    let decisions = |maker: &proc_macro2::Ident| {
        let explore = is_flag.then(|| {
            quote! {
                /// Like [`decide`], but gives the other answer with this chance, so that scores have
                /// something to be compared with. Never where a law decides.
                #[allow(dead_code)]
                pub fn explore(
                    input: super::#input_type,
                    share: f32,
                ) -> ::nemalite::feedback::Decision<super::#output_type> {
                    super::#maker.explore(input, share)
                }
            }
        });
        quote! {
            /// Answers like the function itself. The answer can be told later how it went.
            #[allow(dead_code)]
            pub fn decide(
                input: super::#input_type,
            ) -> ::nemalite::feedback::Decision<super::#output_type> {
                super::#maker.decide(input)
            }

            /// The decision that [`keep`](::nemalite::feedback::Decision::keep) turned into this text.
            #[allow(dead_code)]
            pub fn recall(
                text: &str,
            ) -> ::core::result::Result<
                ::nemalite::feedback::Decision<super::#output_type>,
                ::nemalite::feedback::RecallError,
            > {
                super::#maker.recall(text)
            }

            #explore
        }
    };

    // Next to an ordinary function there is nothing else in a frozen build, unless it wants feedback.
    let frozen_items = is_frozen.then(|| {
        let key = sealed.then(|| {
            quote! {
                static #handle: ::nemalite::sealed::Sealed =
                    ::nemalite::sealed::Sealed::new(#plain_name, #embedded);
            }
        });
        let only_unlock = sealed.then(|| {
            quote! {
                /// The key to the function of the same name.
                #visibility mod #name {
                    #unlock
                }
            }
        });
        let decider = format_ident!("__NEMALITE_{}_DECIDER", plain_name.to_uppercase());
        let decisions = decisions(&decider);
        quote! {
            #key

            ::nemalite::__if_feedback! {
                {
                    #types

                    static #decider: ::nemalite::feedback::Decider<#input, #output> =
                        ::nemalite::feedback::Decider::new(#short_spec, &[#(#always),*], #name);

                    /// Decisions of the function of the same name that can be told how they went.
                    #visibility mod #name {
                        #decisions
                        #unlock
                    }
                }
                { #only_unlock }
            }
        }
    });
    let decisions = decisions(&handle);

    let expansion = quote! {
        #(#attributes)*
        #[doc = #behavior]
        #visibility fn #name(#parameter: #input) -> #output {
            ::nemalite::__if_online_tuning!(
                { #handle.call_frozen(&#parameter) }
                { #frozen_body }
            )
        }

        // Keeps eval suites, laws and goals type-checked in builds that have no other use for them.
        const _: #suite_type = &[#(#eval_suite),*];
        const _: #law_type = &[#(#always),*];
        const _: #goal_type = #goals;

        ::nemalite::__if_online_tuning! {
            {
                #[allow(non_camel_case_types)]
                type #handle_type = ::nemalite::tuning::Tuned<#input, #output>;

                #types

                static #handle: #handle_type = ::nemalite::tuning::Tuned::new(
                    #full_spec,
                    &[#(#eval_suite),*],
                    &[#(#always),*],
                    #goals,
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

                    #decisions

                    #unlock
                }
            }
            { #frozen_items }
        }
    };
    if !sealed {
        return expansion;
    }
    let message = "`sealed` needs the feature `sealed` of `nemalite`, and that of `compiler`";
    quote!(::nemalite::__if_sealed! { { #expansion } { ::core::compile_error!(#message); } })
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
            hash_of(&format!("{ARGS}, sealed"), DECLARATION),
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
            hash_of(&format!("{ARGS}, goals = [l]"), DECLARATION),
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
            generate(&args, &declaration, "/.nemalite/artifacts/x.bin", is_frozen).to_string()
        };
        assert!(expand(false).contains("compile_error"));
        assert!(!expand(false).contains("include_bytes"));
        assert!(expand(true).contains("include_bytes"));
        assert!(!expand(true).contains("compile_error"));
    }

    #[test]
    fn only_sealed_functions_can_be_unlocked() {
        let expand = |args: &str| {
            let (args, declaration) = (parse_str(args).unwrap(), parse_str(DECLARATION).unwrap());
            expand(&args, &declaration).to_string()
        };
        assert!(!expand(ARGS).contains("unlock"));
        let sealed = expand(&format!("{ARGS}, sealed"));
        assert!(sealed.contains("unlock") && sealed.contains("__if_sealed"));
        assert!(sealed.contains(".sealed`)"), "{sealed}");
    }
}
