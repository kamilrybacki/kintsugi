use super::{FunctionSpec, SpecHash};

/// Function applied to the output layer. The hidden layer always uses ReLU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Activation {
    /// Raw logits, for regression.
    Identity = 0,
    /// Independent probabilities, for flags and one-vs-rest classes.
    Sigmoid = 1,
}

/// Layer widths of the two-layer network.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// Features of the input type.
    pub inputs: usize,
    /// Neurons in between.
    pub hidden: usize,
    /// Features of the output type.
    pub outputs: usize,
}

impl Shape {
    /// A network with these widths.
    pub const fn new(inputs: usize, hidden: usize, outputs: usize) -> Self {
        Self {
            inputs,
            hidden,
            outputs,
        }
    }

    /// Number of `f32` parameters: weights and biases of both layers.
    pub const fn param_count(&self) -> usize {
        self.hidden * (self.inputs + 1) + self.outputs * (self.hidden + 1)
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
    /// `[hidden weights][hidden biases][output weights][output biases]`, one row per neuron.
    pub params: Vec<f32>,
}

impl WeightArtifact {
    /// Weights of the right size for `spec` that are all zero.
    pub fn zeroed(spec: &FunctionSpec) -> Self {
        let shape = spec.shape();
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
            && self.shape == spec.shape()
            && self.activation == spec.activation
    }
}
