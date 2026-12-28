use proc_macro2::Span;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{
    Attribute, Error, FnArg, Ident, LitInt, LitStr, Pat, Path, Result, ReturnType, Safety,
    Signature, Token, Type, Visibility, bracketed,
};

/// Size of the network between inputs and outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Hidden {
    /// `hidden = 16`
    Neurons(usize),
    /// `hidden = auto`
    Auto,
}

/// Unless a spec asks for something else.
const DEFAULT_HIDDEN: Hidden = Hidden::Neurons(16);

/// The arguments of `#[nematic_fn(..)]`.
pub(crate) struct Args {
    pub(crate) behavior: String,
    pub(crate) eval_suite: Vec<Path>,
    pub(crate) always: Vec<Path>,
    pub(crate) goals: Vec<Path>,
    pub(crate) hidden: Hidden,
    /// Whether its files are encrypted.
    pub(crate) sealed: bool,
}

impl Parse for Args {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let (mut behavior, mut eval_suite, mut always, mut hidden) = (None, None, None, None);
        let (mut goals, mut sealed) = (None, false);
        while !input.is_empty() {
            let key: Ident = input.parse()?;
            if key != "sealed" {
                input.parse::<Token![=]>()?;
            }
            let repeated = match key.to_string().as_str() {
                "sealed" => std::mem::replace(&mut sealed, true),
                "behavior" => behavior.replace(parse_behavior(input)?).is_some(),
                "acceptance" => {
                    return Err(Error::new(
                        key.span(),
                        "there is no acceptance threshold: all eval cases have to pass",
                    ));
                }
                "eval_suite" => eval_suite.replace(parse_eval_suite(input)?).is_some(),
                "always" => always.replace(parse_paths(input)?.1).is_some(),
                "goals" => goals.replace(parse_paths(input)?.1).is_some(),
                "hidden" => hidden.replace(parse_hidden(input)?).is_some(),
                _ => {
                    return Err(Error::new(
                        key.span(),
                        "expected `behavior`, `eval_suite`, `always`, `goals`, `hidden` or `sealed`",
                    ));
                }
            };
            if repeated {
                return Err(Error::new(
                    key.span(),
                    format!("`{key}` is given more than once"),
                ));
            }
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
        }
        let missing = |name: &str| input.error(format!("missing argument `{name} = ..`"));
        Ok(Self {
            behavior: behavior.ok_or_else(|| missing("behavior"))?,
            eval_suite: eval_suite.ok_or_else(|| missing("eval_suite"))?,
            always: always.unwrap_or_default(),
            goals: goals.unwrap_or_default(),
            hidden: hidden.unwrap_or(DEFAULT_HIDDEN),
            sealed,
        })
    }
}

fn parse_behavior(input: ParseStream<'_>) -> Result<String> {
    let text: LitStr = input.parse()?;
    if text.value().trim().is_empty() {
        return Err(Error::new(text.span(), "describe what the function does"));
    }
    Ok(text.value())
}

fn parse_eval_suite(input: ParseStream<'_>) -> Result<Vec<Path>> {
    let (span, suites) = parse_paths(input)?;
    if suites.is_empty() {
        return Err(Error::new(
            span,
            "at least one eval suite is required, otherwise nothing can be accepted",
        ));
    }
    Ok(suites)
}

fn parse_paths(input: ParseStream<'_>) -> Result<(Span, Vec<Path>)> {
    let content;
    let brackets = bracketed!(content in input);
    let paths = Punctuated::<Path, Token![,]>::parse_terminated(&content)?;
    Ok((brackets.span.join(), paths.into_iter().collect()))
}

fn parse_hidden(input: ParseStream<'_>) -> Result<Hidden> {
    let expected = "expected a number of neurons, or `auto` for a network that finds its own size";
    if input.peek(Ident) {
        let word: Ident = input.parse()?;
        return if word == "auto" {
            Ok(Hidden::Auto)
        } else {
            Err(Error::new(word.span(), expected))
        };
    }
    let literal: LitInt = (input.parse()).map_err(|error| Error::new(error.span(), expected))?;
    match literal.base10_parse()? {
        0 => Err(Error::new(
            literal.span(),
            "the hidden layer needs at least one neuron",
        )),
        neurons => Ok(Hidden::Neurons(neurons)),
    }
}

/// `fn name(input: Input) -> Output;`
pub(crate) struct Declaration {
    pub(crate) attributes: Vec<Attribute>,
    pub(crate) visibility: Visibility,
    pub(crate) name: Ident,
    pub(crate) parameter: Ident,
    pub(crate) input: Type,
    pub(crate) output: Type,
}

impl Parse for Declaration {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let attributes = input.call(Attribute::parse_outer)?;
        let visibility = input.parse()?;
        let signature: Signature = input.parse()?;
        if !input.peek(Token![;]) {
            return Err(input.error(
                "a nematic function has no body, its behavior is learned; end it with `;`",
            ));
        }
        input.parse::<Token![;]>()?;

        let error = |message| Err(Error::new_spanned(&signature, message));
        if signature.constness.is_some()
            || signature.asyncness.is_some()
            || !matches!(signature.safety, Safety::Default)
            || signature.abi.is_some()
            || !signature.generics.params.is_empty()
            || signature.generics.where_clause.is_some()
        {
            return error("a nematic function is a plain `fn` without qualifiers or generics");
        }
        let ReturnType::Type(_, output) = &signature.output else {
            return error("a nematic function has to return something");
        };
        let mut parameters = signature.inputs.iter();
        let (Some(FnArg::Typed(parameter)), None) = (parameters.next(), parameters.next()) else {
            return error(
                "a nematic function takes exactly one argument; combine several in a struct",
            );
        };
        let Pat::Ident(name) = &*parameter.pat else {
            return error("the argument needs a plain name");
        };
        if matches!(*parameter.ty, Type::Reference(_)) {
            return error("a nematic function takes its argument by value");
        }
        Ok(Self {
            attributes,
            visibility,
            parameter: name.ident.clone(),
            input: (*parameter.ty).clone(),
            output: (**output).clone(),
            name: signature.ident,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use syn::parse_str;

    #[test]
    fn parses_the_documented_form() {
        let args: Args = parse_str(
            r#"behavior = "Is it urgent?",
               eval_suite = [test_outages, suites::test_billing],
               always = [laws::never_for_billing]"#,
        )
        .unwrap();
        assert_eq!(args.behavior, "Is it urgent?");
        assert_eq!(args.eval_suite.len(), 2);
        assert_eq!(args.always.len(), 1);
        assert_eq!(args.hidden, Hidden::Neurons(16));

        let grown = r#"behavior = "x", eval_suite = [t], hidden = auto"#;
        assert_eq!(parse_str::<Args>(grown).unwrap().hidden, Hidden::Auto);

        let sealed = |text| parse_str::<Args>(text).unwrap().sealed;
        assert!(!sealed(r#"behavior = "x", eval_suite = [t]"#));
        assert!(sealed(r#"behavior = "x", eval_suite = [t], sealed"#));
        assert!(sealed(r#"sealed, behavior = "x", eval_suite = [t],"#));

        let declaration: Declaration =
            parse_str("pub fn is_urgent(input: TicketFeatures) -> bool;").unwrap();
        assert_eq!(declaration.name, "is_urgent");
        assert_eq!(declaration.parameter, "input");
    }

    #[test]
    fn rejects_bad_arguments() {
        let base = r#"behavior = "x", eval_suite = [t]"#;
        for (text, hint) in [
            (String::new(), "missing argument `behavior"),
            (r#"behavior = " ""#.into(), "describe what"),
            (r#"behaviour = "x""#.into(), "expected `behavior`"),
            (format!("{base}, hidden = 0"), "at least one neuron"),
            (format!("{base}, hidden = 4, hidden = 5"), "more than once"),
            (format!("{base}, sealed, sealed"), "more than once"),
            (format!("{base}, sealed = true"), "expected `,`"),
            (format!("{base}, hidden = many"), "or `auto`"),
            (format!("{base}, hidden = \"4\""), "a number of neurons"),
            (base.replace("[t]", "[]"), "at least one eval suite"),
            (
                format!("{base}, acceptance = \"0.9\""),
                "all eval cases have to pass",
            ),
        ] {
            let error = parse_str::<Args>(&text).err().unwrap().to_string();
            assert!(error.contains(hint), "{text:?} gave {error:?}");
        }
    }

    #[test]
    fn rejects_unsupported_signatures() {
        for (text, hint) in [
            ("fn f(x: A) -> bool { true }", "has no body"),
            ("fn f(x: A);", "return something"),
            ("fn f() -> bool;", "exactly one argument"),
            ("fn f(x: A, y: B) -> bool;", "exactly one argument"),
            ("fn f(x: &A) -> bool;", "by value"),
            ("fn f<T>(x: T) -> bool;", "without qualifiers or generics"),
            (
                "async fn f(x: A) -> bool;",
                "without qualifiers or generics",
            ),
        ] {
            let error = parse_str::<Declaration>(text).err().unwrap().to_string();
            assert!(error.contains(hint), "{text:?} gave {error:?}");
        }
    }
}
