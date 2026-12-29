//! `#[derive(Features)]`.

use proc_macro2::TokenStream;
use quote::quote;
use syn::ext::IdentExt;
use syn::spanned::Spanned;
use syn::{Data, DeriveInput, Error, Expr, ExprRange, Field, Fields, RangeLimits, Result, Type};

const NUMBERS: [&str; 12] = [
    "f32", "f64", "u8", "u16", "u32", "u64", "usize", "i8", "i16", "i32", "i64", "isize",
];

/// How a field gets into the network.
enum Kind {
    Flag,
    /// A number, with the ends of its range if it has one.
    Number(Option<Box<(Expr, Expr)>>),
    /// Something that has features of its own.
    Nested,
}

pub(crate) fn expand(input: &DeriveInput) -> Result<TokenStream> {
    if !input.generics.params.is_empty() {
        let message = "features have to be known when the function is declared, so no generics";
        return Err(Error::new(input.generics.span(), message));
    }
    match &input.data {
        Data::Struct(data) => fields(input, &data.fields),
        Data::Enum(data) => {
            let mut variants = Vec::new();
            for variant in &data.variants {
                if !matches!(variant.fields, Fields::Unit) {
                    let message = "an option can't carry data, only its name";
                    return Err(Error::new(variant.span(), message));
                }
                variants.push(&variant.ident);
            }
            if variants.len() < 2 {
                let message = "there have to be at least two options to choose from";
                return Err(Error::new(input.ident.span(), message));
            }
            Ok(options(input, &variants))
        }
        Data::Union(_) => Err(Error::new(input.span(), "unions aren't supported")),
    }
}

/// One feature per field, or several if the field has several.
fn fields(input: &DeriveInput, fields: &Fields) -> Result<TokenStream> {
    let Fields::Named(fields) = fields else {
        let message = "the fields need names, because teachers, laws and label files use them";
        return Err(Error::new(input.span(), message));
    };
    if fields.named.is_empty() {
        let message = "there has to be at least one field";
        return Err(Error::new(input.span(), message));
    }
    let name = &input.ident;
    let (mut parts, mut writes, mut reads) = (Vec::new(), Vec::new(), Vec::new());
    let mut kinds = Vec::new();
    for field in &fields.named {
        let ident = field.ident.as_ref().expect("the field has a name");
        let (text, ty) = (ident.unraw().to_string(), &field.ty);
        let kind = kind(field)?;
        let (part, write) = match &kind {
            Kind::Flag => (
                quote!(&[::nemalite::Feature::flag(#text)]),
                quote!(__out[__at] = ::core::primitive::f32::from(self.#ident);),
            ),
            Kind::Number(range) => (
                match range {
                    Some(ends) => {
                        let (min, max) = &**ends;
                        quote!(&[::nemalite::Feature::range(
                            #text,
                            (#min) as ::core::primitive::f32,
                            (#max) as ::core::primitive::f32,
                        )])
                    }
                    None => quote!(&[::nemalite::Feature::real(#text)]),
                },
                quote!(__out[__at] = self.#ident as ::core::primitive::f32;),
            ),
            Kind::Nested => (
                quote!(<#ty as ::nemalite::FeatureEncode>::FEATURES),
                quote!(::nemalite::FeatureEncode::write(
                    &self.#ident,
                    &mut __out[__at..__at + <#ty as ::nemalite::FeatureEncode>::FEATURES.len()],
                );),
            ),
        };
        let length = match kind {
            Kind::Nested => quote!(<#ty as ::nemalite::FeatureEncode>::FEATURES.len()),
            _ => quote!(1),
        };
        parts.push(part);
        writes.push(quote!(#write __at += #length;));
        let slot = reads.len();
        reads.push(match kind {
            Kind::Flag => quote!(#ident: __out[#slot] > 0.5),
            _ => quote!(#ident: __out[#slot]),
        });
        kinds.push((kind, last_segment(ty)));
    }

    // A struct is only good as an answer if all its fields come out of the same kind of network.
    let all_flags = kinds.iter().all(|(kind, _)| matches!(kind, Kind::Flag));
    let all_floats = (kinds.iter())
        .all(|(kind, ty)| matches!(kind, Kind::Number(_)) && ty.as_deref() == Some("f32"));
    let activation = match (all_flags, all_floats) {
        (true, _) => Some(quote!(Sigmoid)),
        (_, true) => Some(quote!(Identity)),
        _ => None,
    };
    let decode = activation.map(|activation| {
        let asked = if all_flags {
            quote!(YesOrNo)
        } else {
            quote!(Values)
        };
        quote! {
            #[automatically_derived]
            impl ::nemalite::FeatureDecode for #name {
                const ACTIVATION: ::nemalite::domain::Activation =
                    ::nemalite::domain::Activation::#activation;
                const ASKED: ::nemalite::encoding::Asked = ::nemalite::encoding::Asked::#asked;

                fn read(__out: &[::core::primitive::f32]) -> Self {
                    Self { #(#reads),* }
                }
            }
        }
    });
    Ok(quote! {
        #[automatically_derived]
        impl ::nemalite::FeatureEncode for #name {
            const FEATURES: &'static [::nemalite::Feature] = &{
                const PARTS: &[&[::nemalite::Feature]] = &[#(#parts),*];
                ::nemalite::macro_support::joined::<{ ::nemalite::macro_support::total(PARTS) }>(PARTS)
            };

            #[allow(unused_assignments, clippy::unnecessary_cast)]
            fn write(&self, __out: &mut [::core::primitive::f32]) {
                let mut __at = 0;
                #(#writes)*
            }
        }

        #decode
    })
}

/// One flag per variant, of which exactly one is set. The answer is the likeliest.
fn options(input: &DeriveInput, variants: &[&syn::Ident]) -> TokenStream {
    let name = &input.ident;
    let names = variants
        .iter()
        .map(|one| snake_case(&one.unraw().to_string()));
    let slots = 0..variants.len();
    let (last, others) = variants.split_last().expect("there are at least two");
    let other_slots = 0..others.len();
    quote! {
        #[automatically_derived]
        impl ::nemalite::FeatureEncode for #name {
            const FEATURES: &'static [::nemalite::Feature] =
                &[#(::nemalite::Feature::flag(#names)),*];

            fn write(&self, __out: &mut [::core::primitive::f32]) {
                __out.fill(0.0);
                __out[match self { #(Self::#variants => #slots),* }] = 1.0;
            }
        }

        #[automatically_derived]
        impl ::nemalite::FeatureDecode for #name {
            const ACTIVATION: ::nemalite::domain::Activation =
                ::nemalite::domain::Activation::Sigmoid;
            const ASKED: ::nemalite::encoding::Asked = ::nemalite::encoding::Asked::Largest;

            fn read(__out: &[::core::primitive::f32]) -> Self {
                match ::nemalite::macro_support::likeliest(__out) {
                    #(#other_slots => Self::#others,)*
                    _ => Self::#last,
                }
            }
        }
    }
}

fn kind(field: &Field) -> Result<Kind> {
    let (mut range, mut is_real) = (None, false);
    for attribute in &field.attrs {
        if attribute.path().is_ident("range") {
            range = Some((attribute.span(), ends(attribute.parse_args()?)?));
        } else if attribute.path().is_ident("unscaled") {
            attribute.meta.require_path_only()?;
            is_real = true;
        }
    }
    let ty = last_segment(&field.ty);
    let is_number = ty.as_deref().is_some_and(|ty| NUMBERS.contains(&ty));
    match (is_number, range, is_real) {
        (true, Some((span, _)), true) => {
            let message = "a number is either scaled by its `range` or `unscaled`";
            Err(Error::new(span, message))
        }
        (true, Some((_, ends)), false) => Ok(Kind::Number(Some(Box::new(ends)))),
        (true, None, true) => Ok(Kind::Number(None)),
        (true, None, false) => Err(Error::new(
            field.span(),
            "which values can it have? Say it with `#[range(0.0..=100.0)]`, so that it can be scaled. \
             If it's always about as big as 1 anyway, `#[unscaled]` will do",
        )),
        (false, Some((span, _)), _) => Err(Error::new(span, "only a number has a `range`")),
        (false, None, true) => Err(Error::new(field.span(), "only a number can be `unscaled`")),
        (false, None, false) if ty.as_deref() == Some("bool") => Ok(Kind::Flag),
        (false, None, false) => Ok(Kind::Nested),
    }
}

fn ends(range: ExprRange) -> Result<(Expr, Expr)> {
    let hint = "write both ends, as in `#[range(0.0..=100.0)]`";
    match (range.start.clone(), range.limits, range.end.clone()) {
        (Some(start), RangeLimits::Closed(_), Some(end)) => Ok((*start, *end)),
        _ => Err(Error::new(range.span(), hint)),
    }
}

/// `f32` of `std::primitive::f32`.
fn last_segment(ty: &Type) -> Option<String> {
    let Type::Path(path) = ty else { return None };
    let last = path.path.segments.last()?;
    last.arguments.is_empty().then(|| last.ident.to_string())
}

fn snake_case(name: &str) -> String {
    let mut snake = String::new();
    let mut before = None;
    for c in name.chars() {
        if c.is_uppercase() && before.is_some_and(|b: char| b != '_' && !b.is_uppercase()) {
            snake.push('_');
        }
        snake.extend(c.to_lowercase());
        before = Some(c);
    }
    snake
}

#[cfg(test)]
mod tests {
    use super::*;

    fn error_of(item: &str) -> String {
        let input = syn::parse_str(item).unwrap();
        expand(&input).unwrap_err().to_string()
    }

    #[test]
    fn options_get_the_names_people_would_write() {
        for (name, expected) in [
            ("Billing", "billing"),
            ("SecondLine", "second_line"),
            ("HTTPError", "httperror"),
            ("Tier2", "tier2"),
        ] {
            assert_eq!(snake_case(name), expected);
        }
    }

    #[test]
    fn mistakes_say_what_to_write() {
        for (item, hint) in [
            ("struct A { x: f32 }", "`#[range(0.0..=100.0)]`"),
            ("struct A { #[range(0.0..9.0)] x: f32 }", "both ends"),
            ("struct A { #[range(..=9.0)] x: f32 }", "both ends"),
            ("struct A { #[range(0..=1)] x: bool }", "only a number"),
            ("struct A { #[unscaled] x: bool }", "only a number"),
            ("struct A { #[unscaled] #[range(0..=1)] x: u8 }", "either"),
            ("struct A(f32);", "need names"),
            ("struct A {}", "at least one field"),
            ("struct A<T> { x: T }", "no generics"),
            ("enum A { X }", "at least two options"),
            ("enum A { X(f32), Y }", "can't carry data"),
        ] {
            let error = error_of(item);
            assert!(error.contains(hint), "{item} gave {error}");
        }
    }
}
