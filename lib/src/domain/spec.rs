use super::{Activation, Feature, FeatureKind, Fnv1a, Shape, SpecHash};

/// How the network between inputs and outputs gets its size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hidden {
    /// One layer with this many neurons.
    Neurons(usize),
    /// Starts with a single neuron and evolves: neurons and layers are added where they help and
    /// taken away where they don't.
    Grown,
}

/// What a function wants to know about the probabilities that come out of its network. If that isn't their
/// value, nobody computes them, and [`FeatureDecode::read`](crate::FeatureDecode::read) gets a 1 for yes and
/// a 0 for no.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Asked {
    /// How high they are.
    Values,
    /// Only which of them are above 0.5.
    YesOrNo,
    /// Only which one is the highest. It's the first one if there are several.
    Largest,
}

/// Everything there is to know about a nematic function except its eval cases.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FunctionSpec {
    /// Identity of this spec. Weights with another one do not fit.
    pub hash: SpecHash,
    /// Function name, e.g. `is_urgent`.
    pub name: &'static str,
    /// Module the function is declared in; together with `name` it is unique within a crate.
    pub module: &'static str,
    /// What the function should do, in natural language. This is what a teacher works from.
    pub behavior: &'static str,
    /// Features of the input type, in the order in which the network gets them.
    pub inputs: &'static [Feature],
    /// Features of the output type, in the same way.
    pub outputs: &'static [Feature],
    /// What the output layer ends with.
    pub activation: Activation,
    /// What the function reads from the outputs, and with that what counts as the right answer.
    pub asked: Asked,
    /// Size of the network in between.
    pub hidden: Hidden,
    /// Whether its weights and labels are only stored encrypted, see the module
    /// `sealed`.
    pub sealed: bool,
    /// Directory of the declaring crate; `.nemalite/` and `nemalite.lock` live next to its manifest.
    pub crate_root: &'static str,
}

impl FunctionSpec {
    /// Rejects specs that no network can be built for. In a `const` this is a compile error.
    ///
    /// # Panics
    /// If a layer would be empty, or if a sigmoid is asked to produce something other than flags.
    #[must_use]
    pub const fn validated(self) -> Self {
        assert!(!self.inputs.is_empty(), "the input type has no features");
        assert!(!self.outputs.is_empty(), "the output type has no features");
        assert!(
            !matches!(self.hidden, Hidden::Neurons(0)),
            "the hidden layer needs at least one neuron"
        );
        if matches!(self.activation, Activation::Sigmoid) {
            let mut i = 0;
            while i < self.outputs.len() {
                assert!(
                    matches!(self.outputs[i].kind, FeatureKind::Flag),
                    "outputs behind a sigmoid have to be flags"
                );
                i += 1;
            }
        }
        self
    }

    /// Layer widths of its network, or the ones it starts from if it is [grown](Hidden::Grown).
    pub const fn shape(&self) -> Shape {
        let neurons = match self.hidden {
            Hidden::Neurons(neurons) => neurons,
            Hidden::Grown => 1,
        };
        Shape::new(self.inputs.len(), neurons, self.outputs.len())
    }

    /// Whether its network may have this shape.
    pub fn allows(&self, shape: Shape) -> bool {
        match self.hidden {
            Hidden::Neurons(_) => shape == self.shape(),
            Hidden::Grown => {
                (shape.inputs, shape.outputs) == (self.inputs.len(), self.outputs.len())
            }
        }
    }

    /// Fingerprint of its input and output features, see [`schema_fingerprint`].
    pub const fn schema_fingerprint(&self) -> u64 {
        schema_fingerprint(self.inputs, self.outputs)
    }

    /// Key of this function in `nemalite.lock`.
    pub fn path(&self) -> String {
        format!("{}::{}", self.module, self.name)
    }
}

/// Fingerprint of a feature layout.
///
/// Renaming, reordering or rescaling a feature changes what a trained weight means even though the
/// layer widths still match. The fingerprint turns that into a detectable mismatch.
pub const fn schema_fingerprint(inputs: &[Feature], outputs: &[Feature]) -> u64 {
    hash_features(hash_features(Fnv1a::new(), inputs).write(&[0xfe]), outputs).finish()
}

const fn hash_features(mut hash: Fnv1a, features: &[Feature]) -> Fnv1a {
    let mut i = 0;
    while i < features.len() {
        hash = hash.write(features[i].name.as_bytes()).write(&[0xff]);
        hash = match features[i].kind {
            FeatureKind::Flag => hash.write(&[0]),
            FeatureKind::Range { min, max } => hash
                .write(&[1])
                .write(&min.to_bits().to_le_bytes())
                .write(&max.to_bits().to_le_bytes()),
            FeatureKind::Real => hash.write(&[2]),
        };
        i += 1;
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOAD: Feature = Feature::range("load", 0.0, 1.0);
    const DOWN: Feature = Feature::flag("down");

    #[test]
    fn fingerprint_notices_every_layout_change() {
        let base = schema_fingerprint(&[LOAD, DOWN], &[DOWN]);
        let changed = [
            schema_fingerprint(&[DOWN, LOAD], &[DOWN]),
            schema_fingerprint(&[LOAD, Feature::flag("up")], &[DOWN]),
            schema_fingerprint(&[Feature::range("load", 0.0, 2.0), DOWN], &[DOWN]),
            schema_fingerprint(&[LOAD, DOWN], &[Feature::real("down")]),
            schema_fingerprint(&[LOAD], &[DOWN, DOWN]),
        ];
        assert!(changed.iter().all(|other| *other != base));
        assert_eq!(base, schema_fingerprint(&[LOAD, DOWN], &[DOWN]));
    }

    #[test]
    fn shape_counts_weights_and_biases() {
        assert_eq!(Shape::new(2, 4, 1).param_count(), 2 * 4 + 4 + 4 + 1);
    }
}
