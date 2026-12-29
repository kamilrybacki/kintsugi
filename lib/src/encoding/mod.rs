//! Conversion between Rust values and the flat vectors a network works on.

mod builtin;

use crate::domain::{Activation, Feature};
use crate::inference::Packed;

/// A type that can be fed to a network (and, for outputs, be learned from).
///
/// ```
/// use nemalite::{Feature, FeatureEncode};
///
/// struct Reading {
///     celsius: f32,
///     door_open: bool,
/// }
///
/// impl FeatureEncode for Reading {
///     const FEATURES: &'static [Feature] = &[
///         Feature::range("celsius", -40.0, 60.0),
///         Feature::flag("door_open"),
///     ];
///
///     fn write(&self, out: &mut [f32]) {
///         out[0] = self.celsius;
///         out[1] = f32::from(self.door_open);
///     }
/// }
/// ```
pub trait FeatureEncode {
    /// Name and kind of every slot, in the order [`write`](Self::write) fills them.
    const FEATURES: &'static [Feature];

    /// Writes one value per feature in natural units; scaling is taken care of by the caller.
    fn write(&self, out: &mut [f32]);
}

/// What [`FeatureDecode::read`] wants to know about the probabilities that come out of a network. If that
/// isn't their value, nobody computes them, and `read` gets a 1 for yes and a 0 for no.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Asked {
    /// How high they are.
    Values,
    /// Only which of them are above 0.5.
    YesOrNo,
    /// Only which one is the highest. It's the first one if there are several.
    Largest,
}

/// A type that can be read off a network's output layer.
///
/// The [`FeatureEncode`] half describes the same slots in the other direction. It is how expected
/// values from an eval suite become training targets.
pub trait FeatureDecode: FeatureEncode + Sized {
    /// Function applied to the output layer; [`Activation::Sigmoid`] requires flag features.
    const ACTIVATION: Activation;

    /// What [`read`](Self::read) wants to know about probabilities. Anything but [`Asked::Values`] makes
    /// a function answer about twice as fast.
    const ASKED: Asked = Asked::Values;

    /// Builds a value from one number per feature: probabilities for flags, natural units
    /// otherwise.
    fn read(out: &[f32]) -> Self;
}

/// Fills `out` with `value` in network units.
#[inline]
pub fn encode<T: FeatureEncode>(value: &T, out: &mut [f32]) {
    value.write(out);
    for (slot, feature) in out.iter_mut().zip(T::FEATURES) {
        *slot = feature.normalize(*slot);
    }
}

/// Turns the output layer, given in network units, into a value.
#[inline]
pub fn decode<T: FeatureDecode>(out: &mut [f32]) -> T {
    for (slot, feature) in out.iter_mut().zip(T::FEATURES) {
        *slot = feature.denormalize(*slot);
    }
    T::read(out)
}

/// Answers with a network whose weights are [packed](crate::inference::pack). The other slices are
/// scratch space for as many values as its shape says.
#[inline(always)]
pub fn answer<I: FeatureEncode, O: FeatureDecode>(
    network: Packed<'_>,
    input: &I,
    [features, hidden, output]: [&mut [f32]; 3],
) -> O {
    encode(input, features);
    network.forward(O::ASKED, features, hidden, output);
    decode(output)
}

/// `value` in natural units, as teachers and eval suites see it.
pub fn natural<T: FeatureEncode>(value: &T) -> Vec<f32> {
    let mut out = vec![0.0; T::FEATURES.len()];
    value.write(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    struct Price(f32);

    impl FeatureEncode for Price {
        const FEATURES: &'static [Feature] = &[Feature::range("price", 0.0, 1000.0)];

        fn write(&self, out: &mut [f32]) {
            out[0] = self.0;
        }
    }

    impl FeatureDecode for Price {
        const ACTIVATION: Activation = Activation::Identity;

        fn read(out: &[f32]) -> Self {
            Self(out[0])
        }
    }

    #[test]
    fn encode_scales_and_decode_undoes_it() {
        let mut slots = [0.0];
        encode(&Price(250.0), &mut slots);
        assert_eq!(slots, [-0.5]);
        assert_eq!(decode::<Price>(&mut slots), Price(250.0));
    }

    #[test]
    fn natural_values_are_not_scaled() {
        assert_eq!(natural(&Price(250.0)), [250.0]);
    }
}
