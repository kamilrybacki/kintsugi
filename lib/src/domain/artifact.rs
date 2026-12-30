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

/// Parameters of a piece: which input it belongs to, where it begins, and how steep it is.
pub const PIECE: usize = 3;

/// Most hidden layers a network can have.
pub const MAX_HIDDEN_LAYERS: usize = 3;

/// Layer widths of a network.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Shape {
    /// Features of the input type.
    pub inputs: usize,
    /// Features of the output type.
    pub outputs: usize,
    /// Pieces that the inputs are cut into, or 0 if the first hidden layer sees them as they are.
    ///
    /// A piece is 0 for every value before it, 1 for every value after it, and in between it says how far
    /// the value has come. The other way round if its steepness is negative. So a small network sees
    /// steps and thresholds that would otherwise take it many neurons, see Gorishniy et al., "On
    /// Embeddings for Numerical Features in Tabular Deep Learning" (2022).
    pub pieces: usize,
    /// Pieces and neurons of all hidden layers together. A forward pass needs this much scratch space.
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
            pieces: 0,
            hidden: all,
            layers,
        }
    }

    /// The same layers behind inputs that are cut into this many pieces.
    #[must_use]
    pub const fn with_pieces(mut self, pieces: usize) -> Self {
        self.hidden = self.hidden - self.pieces + pieces;
        self.pieces = pieces;
        self
    }

    /// What the first hidden layer sees: the pieces, or the inputs if there are none.
    #[inline]
    pub const fn seen(&self) -> usize {
        if self.pieces > 0 {
            self.pieces
        } else {
            self.inputs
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

    /// Number of `f32` parameters: three for each piece, and the weights and biases of all layers.
    #[inline]
    pub const fn param_count(&self) -> usize {
        let hidden = self.hidden_layers();
        let (mut params, mut from) = (PIECE * self.pieces, self.seen());
        let mut i = 0;
        while i < hidden.len() {
            params += hidden[i] * (from + 1);
            from = hidden[i];
            i += 1;
        }
        params + self.outputs * (from + 1)
    }

    /// Widths of all layers in order: what the first one [sees](Self::seen), hidden layers, outputs.
    pub fn widths(&self) -> impl Iterator<Item = usize> + Clone + use<> {
        let hidden = self.layers.into_iter().filter(|&neurons| neurons > 0);
        (std::iter::once(self.seen()).chain(hidden)).chain(std::iter::once(self.outputs))
    }
}

/// The widths with arrows in between, for example `4 → 16 → 1`, or `4 → 13 pieces → 16 → 1`.
impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.pieces > 0 {
            write!(f, "{} → {} pieces", self.inputs, self.pieces)?;
            let layers = self.widths().skip(1);
            return layers
                .into_iter()
                .try_for_each(|width| write!(f, " → {width}"));
        }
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
    /// row per neuron. If the inputs are cut into pieces, all of these come first:
    /// `[which input][where it begins][how steep it is]`.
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

        let cut = DEEP.with_pieces(9);
        assert_eq!((cut.seen(), cut.hidden), (9, 9 + 8));
        assert_eq!(
            cut.param_count(),
            9 * 3 + 5 * (9 + 1) + 3 * (5 + 1) + 2 * (3 + 1)
        );
        assert_eq!(cut.to_string(), "4 → 9 pieces → 5 → 3 → 2");
        assert_eq!(cut.with_pieces(0), DEEP);

        let flat = Shape::new(4, 16, 1);
        assert_eq!((flat.hidden_layers(), flat.param_count()), (&[16][..], 97));
    }

    #[test]
    #[should_panic(expected = "too many hidden layers")]
    fn shapes_have_a_limit() {
        let _ = Shape::deep(1, &[1; MAX_HIDDEN_LAYERS + 1], 1);
    }
}
