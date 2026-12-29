use std::fmt;

use super::{FunctionSpec, SpecHash};

/// Function applied to the output layer. Hidden layers always use ReLU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Activation {
    /// Raw logits, for regression.
    Identity = 0,
    /// Independent probabilities, for flags and one-vs-rest classes.
    Sigmoid = 1,
}

/// Most hidden layers a network can have.
pub const MAX_HIDDEN_LAYERS: usize = 3;

/// Layer widths of a network.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Shape {
    /// Features of the input type.
    pub inputs: usize,
    /// Features of the output type.
    pub outputs: usize,
    /// Neurons of all hidden layers together. A forward pass needs this much scratch space.
    pub hidden: usize,
    /// Neurons per hidden layer. Zero stands for a layer that isn't there.
    layers: [usize; MAX_HIDDEN_LAYERS],
}

impl Shape {
    /// A network with one hidden layer.
    pub const fn new(inputs: usize, hidden: usize, outputs: usize) -> Self {
        Self::deep(inputs, &[hidden], outputs)
    }

    /// A network with several hidden layers, listed from the input to the output.
    ///
    /// # Panics
    /// If there are none, or more than [`MAX_HIDDEN_LAYERS`].
    pub const fn deep(inputs: usize, hidden: &[usize], outputs: usize) -> Self {
        assert!(!hidden.is_empty(), "a network needs a hidden layer");
        assert!(hidden.len() <= MAX_HIDDEN_LAYERS, "too many hidden layers");
        let mut layers = [0; MAX_HIDDEN_LAYERS];
        let (mut all, mut i) = (0, 0);
        while i < hidden.len() {
            layers[i] = hidden[i];
            all += hidden[i];
            i += 1;
        }
        Self {
            inputs,
            outputs,
            hidden: all,
            layers,
        }
    }

    /// Neurons of each hidden layer, from the input to the output.
    #[inline]
    pub const fn hidden_layers(&self) -> &[usize] {
        let mut layers = 1;
        while layers < MAX_HIDDEN_LAYERS && self.layers[layers] > 0 {
            layers += 1;
        }
        self.layers.split_at(layers).0
    }

    /// Number of `f32` parameters: weights and biases of all layers.
    #[inline]
    pub const fn param_count(&self) -> usize {
        let hidden = self.hidden_layers();
        let (mut params, mut from) = (0, self.inputs);
        let mut i = 0;
        while i < hidden.len() {
            params += hidden[i] * (from + 1);
            from = hidden[i];
            i += 1;
        }
        params + self.outputs * (from + 1)
    }

    /// Widths of all layers in order: inputs, hidden layers, outputs.
    pub fn widths(&self) -> impl Iterator<Item = usize> + Clone + use<> {
        let hidden = self.layers.into_iter().filter(|&neurons| neurons > 0);
        (std::iter::once(self.inputs).chain(hidden)).chain(std::iter::once(self.outputs))
    }
}

/// The widths with arrows in between, for example `4 → 16 → 1`.
impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, width) in self.widths().enumerate() {
            let arrow = if i == 0 { "" } else { " → " };
            write!(f, "{arrow}{width}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Shape({self})")
    }
}

/// Trained weights together with the identity of the spec they belong to.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightArtifact {
    /// The spec that they were trained for.
    pub spec: SpecHash,
    /// Fingerprint of the input and output features, see
    /// [`schema_fingerprint`](super::schema_fingerprint).
    pub schema: u64,
    /// Layer widths, which say how long `params` is.
    pub shape: Shape,
    /// What the output layer ends with.
    pub activation: Activation,
    /// `[weights][biases]` of every layer, from the first hidden one to the output. Weights have one
    /// row per neuron.
    pub params: Vec<f32>,
}

impl WeightArtifact {
    /// Weights in the [first shape](FunctionSpec::shape) of `spec` that are all zero.
    pub fn zeroed(spec: &FunctionSpec) -> Self {
        Self::zeroed_in(spec, spec.shape())
    }

    /// Weights for `spec` in any shape that are all zero.
    pub fn zeroed_in(spec: &FunctionSpec, shape: Shape) -> Self {
        Self {
            spec: spec.hash,
            schema: spec.schema_fingerprint(),
            shape,
            activation: spec.activation,
            params: vec![0.0; shape.param_count()],
        }
    }

    /// Whether these weights were produced for exactly this spec and feature layout.
    pub fn belongs_to(&self, spec: &FunctionSpec) -> bool {
        self.spec == spec.hash
            && self.schema == spec.schema_fingerprint()
            && spec.allows(self.shape)
            && self.activation == spec.activation
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_know_their_layers() {
        const DEEP: Shape = Shape::deep(4, &[5, 3], 2);
        const NEURONS: usize = DEEP.hidden;
        assert_eq!((DEEP.hidden_layers(), NEURONS), (&[5, 3][..], 8));
        assert_eq!(DEEP.param_count(), 5 * (4 + 1) + 3 * (5 + 1) + 2 * (3 + 1));
        assert_eq!(DEEP.to_string(), "4 → 5 → 3 → 2");
        assert!(DEEP.widths().eq([4, 5, 3, 2]));

        let flat = Shape::new(4, 16, 1);
        assert_eq!((flat.hidden_layers(), flat.param_count()), (&[16][..], 97));
    }

    #[test]
    #[should_panic(expected = "too many hidden layers")]
    fn shapes_have_a_limit() {
        let _ = Shape::deep(1, &[1; MAX_HIDDEN_LAYERS + 1], 1);
    }
}
