use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{
    Attribute, Error, FnArg, Ident, LitInt, LitStr, Pat, Path, Result, ReturnType, Safety,
    Signature, Token, Type, Visibility, bracketed,
};

use crate::acceptance::{self, Acceptance};

/// Neurons in the hidden layer unless a spec asks for something else.
const DEFAULT_HIDDEN: usize = 16;

/// The arguments of `#[neural_fn(..)]`.
pub(crate) struct Args {
    pub(crate) behavior: String,
    pub(crate) acceptance: Acceptance,
    pub(crate) eval_suite: Vec<Path>,
    pub(crate) hidden: usize,
}

impl Parse for Args {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let (mut behavior, mut acceptance, mut eval_suite, mut hidden) = (None, None, None, None);
        while !input.is_empty() {
            let key: Ident = input.parse()?;
            input.parse::<Token![=]>()?;
            let repeated = match key.to_string().as_str() {
                "behavior" => behavior.replace(parse_behavior(input)?).is_some(),
                "acceptance" => {
                    let text: LitStr = input.parse()?;
                    let parsed = acceptance::parse(&text.value())
                        .map_err(|message| Error::new(text.span(), message))?;
                    acceptance.replace(parsed).is_some()
                }
                "eval_suite" => eval_suite.replace(parse_eval_suite(input)?).is_some(),
                "hidden" => hidden.replace(parse_hidden(input)?).is_some(),
                _ => {
                    return Err(Error::new(
                        key.span(),
                        "expected `behavior`, `acceptance`, `eval_suite` or `hidden`",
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
            acceptance: acceptance.ok_or_else(|| missing("acceptance"))?,
            eval_suite: eval_suite.ok_or_else(|| missing("eval_suite"))?,
            hidden: hidden.unwrap_or(DEFAULT_HIDDEN),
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
    let content;
    let brackets = bracketed!(content in input);
    let suites = Punctuated::<Path, Token![,]>::parse_terminated(&content)?;
    if suites.is_empty() {
        return Err(Error::new(
            brackets.span.join(),
            "at least one eval suite is required, otherwise nothing can be accepted",
        ));
    }
    Ok(suites.into_iter().collect())
}

fn parse_hidden(input: ParseStream<'_>) -> Result<usize> {
    let literal: LitInt = input.parse()?;
    match literal.base10_parse()? {
        0 => Err(Error::new(
            literal.span(),
            "the hidden layer needs at least one neuron",
        )),
        neurons => Ok(neurons),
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
            return Err(input
                .error("a neural function has no body, its behavior is learned; end it with `;`"));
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
            return error("a neural function is a plain `fn` without qualifiers or generics");
        }
        let ReturnType::Type(_, output) = &signature.output else {
            return error("a neural function has to return something");
        };
        let mut parameters = signature.inputs.iter();
        let (Some(FnArg::Typed(parameter)), None) = (parameters.next(), parameters.next()) else {
            return error(
                "a neural function takes exactly one argument; combine several in a struct",
            );
        };
        let Pat::Ident(name) = &*parameter.pat else {
            return error("the argument needs a plain name");
        };
        if matches!(*parameter.ty, Type::Reference(_)) {
            return error("a neural function takes its argument by value");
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
               acceptance = "Pass rate >= 0.98, latency < 100us",
               eval_suite = [test_outages, suites::test_billing]"#,
        )
        .unwrap();
        assert_eq!(args.behavior, "Is it urgent?");
        assert_eq!(args.eval_suite.len(), 2);
        assert_eq!(args.hidden, 16);

        let declaration: Declaration =
            parse_str("pub fn is_urgent(input: TicketFeatures) -> bool;").unwrap();
        assert_eq!(declaration.name, "is_urgent");
        assert_eq!(declaration.parameter, "input");
    }

    #[test]
    fn rejects_bad_arguments() {
        let base = r#"behavior = "x", acceptance = "pass rate >= 1", eval_suite = [t]"#;
        for (text, hint) in [
            (String::new(), "missing argument `behavior"),
            (r#"behavior = " ""#.into(), "describe what"),
            (r#"behaviour = "x""#.into(), "expected `behavior`"),
            (format!("{base}, hidden = 0"), "at least one neuron"),
            (format!("{base}, hidden = 4, hidden = 5"), "more than once"),
            (base.replace("[t]", "[]"), "at least one eval suite"),
            (base.replace(">= 1", "> 1"), "as a minimum"),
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
