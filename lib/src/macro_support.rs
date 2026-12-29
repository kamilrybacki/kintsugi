//! Used by the code `#[nematic_fn]` generates. Not part of the public API.

use crate::domain::{Feature, SpecHash, schema_fingerprint};
use crate::encoding::FeatureDecode;
use crate::encoding::FeatureEncode;
use crate::inference::Header;

/// Expands to its first group if `online-tuning` is enabled and to its second group otherwise.
///
/// A `#[cfg]` in generated code would look at the features of the crate using `#[nematic_fn]`. This
/// macro is compiled as part of this crate, so it looks at the feature that actually counts.
#[cfg(feature = "online-tuning")]
#[doc(hidden)]
#[macro_export]
macro_rules! __if_online_tuning {
    ({ $($online:tt)* } { $($frozen:tt)* }) => { $($online)* };
}

#[cfg(not(feature = "online-tuning"))]
#[doc(hidden)]
#[macro_export]
macro_rules! __if_online_tuning {
    ({ $($online:tt)* } { $($frozen:tt)* }) => { $($frozen)* };
}

/// Expands to its first group if `feedback` is enabled and to its second group otherwise.
#[cfg(feature = "feedback")]
#[doc(hidden)]
#[macro_export]
macro_rules! __if_feedback {
    ({ $($yes:tt)* } { $($no:tt)* }) => { $($yes)* };
}

#[cfg(not(feature = "feedback"))]
#[doc(hidden)]
#[macro_export]
macro_rules! __if_feedback {
    ({ $($yes:tt)* } { $($no:tt)* }) => { $($no)* };
}

/// Expands to its first group if `sealed` is enabled and to its second group otherwise.
#[cfg(feature = "sealed")]
#[doc(hidden)]
#[macro_export]
macro_rules! __if_sealed {
    ({ $($yes:tt)* } { $($no:tt)* }) => { $($yes)* };
}

#[cfg(not(feature = "sealed"))]
#[doc(hidden)]
#[macro_export]
macro_rules! __if_sealed {
    ({ $($yes:tt)* } { $($no:tt)* }) => { $($no)* };
}

/// Validates baked-in weights. Called in a `const` context, where a panic is a compile error.
pub const fn verify<I: FeatureEncode, O: FeatureDecode>(bytes: &[u8], spec: SpecHash) -> Header {
    match Header::parse(bytes) {
        Ok(header) => fitting::<I, O>(header, spec),
        Err(error) => panic!("{}", error.message()),
    }
}

/// The same for encrypted ones, as far as that goes without the key.
#[cfg(feature = "sealed")]
pub const fn verify_sealed<I: FeatureEncode, O: FeatureDecode>(
    bytes: &[u8],
    spec: SpecHash,
) -> Header {
    match Header::parse_sealed(bytes) {
        Ok(header) => fitting::<I, O>(header, spec),
        Err(error) => panic!("{}", error.message()),
    }
}

const fn fitting<I: FeatureEncode, O: FeatureDecode>(header: Header, spec: SpecHash) -> Header {
    assert!(
        header.spec.as_raw() == spec.as_raw(),
        "the frozen weights belong to a different spec"
    );
    assert!(
        header.schema == schema_fingerprint(I::FEATURES, O::FEATURES)
            && header.activation as u8 == O::ACTIVATION as u8,
        "the input or output features have changed since these weights were trained; \
         tune and freeze the function again"
    );
    header
}

/// Number of features in all parts.
pub const fn total(parts: &[&[Feature]]) -> usize {
    let (mut total, mut part) = (0, 0);
    while part < parts.len() {
        total += parts[part].len();
        part += 1;
    }
    total
}

/// The features of all parts in a row.
pub const fn joined<const N: usize>(parts: &[&[Feature]]) -> [Feature; N] {
    let mut joined = [Feature::flag(""); N];
    let (mut at, mut part) = (0, 0);
    while part < parts.len() {
        let mut i = 0;
        while i < parts[part].len() {
            joined[at] = parts[part][i];
            at += 1;
            i += 1;
        }
        part += 1;
    }
    joined
}

/// Position of the largest number, the first one if there are several.
#[inline]
pub fn likeliest(out: &[f32]) -> usize {
    let better = |best, next| if out[next] > out[best] { next } else { best };
    (1..out.len()).fold(0, better)
}
