use super::{Asked, FeatureDecode, FeatureEncode};
use crate::domain::{Activation, Feature};

impl FeatureEncode for bool {
    const FEATURES: &'static [Feature] = &[Feature::flag("value")];

    fn write(&self, out: &mut [f32]) {
        out[0] = f32::from(*self);
    }
}

impl FeatureDecode for bool {
    const ACTIVATION: Activation = Activation::Sigmoid;
    const ASKED: Asked = Asked::YesOrNo;

    fn read(out: &[f32]) -> Self {
        out[0] > 0.5
    }
}

impl FeatureEncode for f32 {
    const FEATURES: &'static [Feature] = &[Feature::real("value")];

    fn write(&self, out: &mut [f32]) {
        out[0] = *self;
    }
}

impl FeatureDecode for f32 {
    const ACTIVATION: Activation = Activation::Identity;

    fn read(out: &[f32]) -> Self {
        out[0]
    }
}

/// Anonymous numbers, for quick experiments. Prefer a struct with named features whenever a
/// teacher has to make sense of the input.
impl<const N: usize> FeatureEncode for [f32; N] {
    const FEATURES: &'static [Feature] = &[Feature::real("value"); N];

    fn write(&self, out: &mut [f32]) {
        out.copy_from_slice(self);
    }
}

#[cfg(test)]
mod tests {
    use super::super::{decode, encode};
    use super::*;

    #[test]
    fn booleans_round_trip() {
        for value in [true, false] {
            let mut slots = [0.0];
            encode(&value, &mut slots);
            assert_eq!(decode::<bool>(&mut slots), value);
        }
    }

    #[test]
    fn probabilities_round_to_booleans() {
        assert!(decode::<bool>(&mut [0.51]));
        assert!(!decode::<bool>(&mut [0.5]));
        assert!(!decode::<bool>(&mut [f32::NAN]));
    }

    #[test]
    fn floats_and_arrays_pass_through() {
        let mut slots = [0.0];
        encode(&42.5_f32, &mut slots);
        assert_eq!(decode::<f32>(&mut slots), 42.5);

        let mut slots = [0.0; 3];
        encode(&[1.0, -2.0, 3.0], &mut slots);
        assert_eq!(slots, [1.0, -2.0, 3.0]);
        assert_eq!(<[f32; 3]>::FEATURES.len(), 3);
    }
}
