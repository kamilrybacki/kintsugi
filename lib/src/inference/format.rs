//! Binary weight format, versions 1 to 3. All integers and floats are little-endian.
//!
//! | offset | size | field                                              |
//! |-------:|-----:|----------------------------------------------------|
//! |      0 |    4 | magic `NRLW`                                       |
//! |      4 |    2 | version                                            |
//! |      6 |    1 | output activation                                  |
//! |      7 |    1 | reserved, zero                                     |
//! |      8 |   12 | inputs, first hidden layer, outputs as `u32`       |
//! |     20 |    4 | second and third hidden layer as `u16`, or zero    |
//! |     24 |    8 | spec hash                                          |
//! |     32 |    8 | feature schema fingerprint                         |
//! |     40 |    8 | FNV-1a checksum of everything but itself           |
//! |     48 |  4*n | parameters as `f32`, see [`WeightArtifact::params`]|
//!
//! Weights with one hidden layer are written as version 1, which only knows these. Version 2 is the same
//! with more of them. In version 3 the inputs are cut into pieces. How many there are is in the upper half of the first hidden
//! layer, and the parameters begin with those of the pieces.
//!
//! With the feature `sealed` there are encrypted files as well. Their magic is `NRLS`, their checksum
//! is zero, and in place of the parameters they have 24 bytes of nonce, the encrypted parameters, and
//! 16 bytes that prove nobody has changed them.
//!
//! Parsing is `const`, so weights baked in with `include_bytes!` are validated by the compiler and
//! a broken or outdated artifact cannot make it into a binary.

use std::fmt;

use crate::domain::{Activation, Fnv1a, MAX_HIDDEN_LAYERS, PIECE, Shape, SpecHash, WeightArtifact};

/// Size of the fixed part in front of the parameters.
pub const HEADER_LEN: usize = 48;

const MAGIC: [u8; 4] = *b"NRLW";
#[cfg(feature = "sealed")]
pub(crate) const SEALED_MAGIC: [u8; 4] = *b"NRLS";
/// Has one hidden layer.
const FLAT: u16 = 1;
/// Has several.
const DEEP: u16 = 2;
/// Has pieces, and one or more hidden layers behind them.
const CUT: u16 = 3;
const CHECKSUM_AT: usize = 40;

/// Why some bytes are not usable as weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatError {
    /// Shorter than the header.
    Truncated,
    /// Does not begin like a weight file.
    BadMagic,
    /// Written in another version of the format.
    UnsupportedVersion,
    /// Names an activation that does not exist.
    UnknownActivation,
    /// One of the layers has no neurons.
    EmptyLayer,
    /// Has more or fewer parameters than its layers need.
    WrongLength,
    /// Has a piece of an input that doesn't exist.
    UnknownInput,
    /// Was changed after it had been written.
    ChecksumMismatch,
}

impl FormatError {
    /// The same as `Display`, for a `const`.
    pub const fn message(self) -> &'static str {
        match self {
            Self::Truncated => "the weight file is shorter than its header",
            Self::BadMagic => "not a weight file",
            Self::UnsupportedVersion => "the weight file uses an unsupported format version",
            Self::UnknownActivation => "the weight file names an unknown activation",
            Self::EmptyLayer => "the weight file describes a layer without neurons",
            Self::WrongLength => "the weight file size does not match its layer widths",
            Self::UnknownInput => "the weight file cuts an input into pieces that does not exist",
            Self::ChecksumMismatch => "the weight file is corrupt (checksum mismatch)",
        }
    }
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for FormatError {}

/// The validated fixed part of a weight file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    /// The spec that the weights were trained for.
    pub spec: SpecHash,
    /// Fingerprint of the input and output features.
    pub schema: u64,
    /// Layer widths.
    pub shape: Shape,
    /// What the output layer ends with.
    pub activation: Activation,
}

impl Header {
    /// Validates the complete file, parameters included.
    pub const fn parse(bytes: &[u8]) -> Result<Self, FormatError> {
        let header = match Self::parse_layout(bytes, MAGIC, 0) {
            Ok(header) => header,
            Err(error) => return Err(error),
        };
        if read_u64(bytes, CHECKSUM_AT) != checksum(bytes) {
            return Err(FormatError::ChecksumMismatch);
        }
        let mut piece = 0;
        while piece < header.shape.pieces {
            let which = f32::from_bits(read_u32(bytes, HEADER_LEN + 4 * piece));
            // Only numbers of inputs survive this unchanged. Everything else would ask for the wrong one.
            let input = which as usize;
            if input as f32 != which || input >= header.shape.inputs {
                return Err(FormatError::UnknownInput);
            }
            piece += 1;
        }
        Ok(header)
    }

    #[cfg(feature = "sealed")]
    pub(crate) const CHECKSUM_AT: usize = CHECKSUM_AT;

    /// Validates everything about a sealed file that can be seen without the key.
    #[cfg(feature = "sealed")]
    pub const fn parse_sealed(bytes: &[u8]) -> Result<Self, FormatError> {
        Self::parse_layout(bytes, SEALED_MAGIC, crate::sealed::OVERHEAD)
    }

    /// `overhead` is what the file has besides header and parameters.
    const fn parse_layout(
        bytes: &[u8],
        magic: [u8; 4],
        overhead: usize,
    ) -> Result<Self, FormatError> {
        if bytes.len() < HEADER_LEN + overhead {
            return Err(FormatError::Truncated);
        }
        if read_u32(bytes, 0) != u32::from_le_bytes(magic) {
            return Err(FormatError::BadMagic);
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        let further = match version {
            FLAT => [0, 0],
            DEEP | CUT => [read_u16(bytes, 20), read_u16(bytes, 22)],
            _ => return Err(FormatError::UnsupportedVersion),
        };
        let (first, pieces) = match version {
            CUT => (read_u16(bytes, 12) as usize, read_u16(bytes, 14) as usize),
            _ => (read_u32(bytes, 12) as usize, 0),
        };
        let activation = match bytes[6] {
            0 => Activation::Identity,
            1 => Activation::Sigmoid,
            _ => return Err(FormatError::UnknownActivation),
        };
        let widths = [
            read_u32(bytes, 8) as usize,
            first,
            further[0] as usize,
            further[1] as usize,
            read_u32(bytes, 16) as usize,
        ];
        let [inputs, first, second, third, outputs] = widths;
        let has_gap = second == 0 && third > 0;
        if inputs == 0 || first == 0 || outputs == 0 || has_gap || (version == CUT && pieces == 0) {
            return Err(FormatError::EmptyLayer);
        }
        // In u128 the widths cannot overflow, no matter what a corrupt header claims.
        let seen = if pieces > 0 { pieces } else { inputs };
        let (mut params, mut from) = ((PIECE * pieces) as u128, seen as u128);
        let mut i = 1;
        while i < widths.len() {
            if widths[i] > 0 {
                params += widths[i] as u128 * (from + 1);
                from = widths[i] as u128;
            }
            i += 1;
        }
        if (bytes.len() - HEADER_LEN - overhead) as u128 != params * 4 {
            return Err(FormatError::WrongLength);
        }
        let shape = match (second, third) {
            (0, _) => Shape::new(inputs, first, outputs),
            (_, 0) => Shape::deep(inputs, &[first, second], outputs),
            _ => Shape::deep(inputs, &[first, second, third], outputs),
        };
        let shape = shape.with_pieces(pieces);
        Ok(Self {
            spec: SpecHash::from_raw(read_u64(bytes, 24)),
            schema: read_u64(bytes, 32),
            shape,
            activation,
        })
    }

    /// Decodes the parameters of a file this header was parsed from.
    ///
    /// # Panics
    /// If `N` is not the parameter count of `bytes`.
    pub const fn params<const N: usize>(&self, bytes: &[u8]) -> [f32; N] {
        assert!(self.shape.param_count() == N, "parameter count");
        let mut params = [0.0; N];
        let mut i = 0;
        while i < N {
            params[i] = f32::from_bits(read_u32(bytes, HEADER_LEN + 4 * i));
            i += 1;
        }
        params
    }
}

impl WeightArtifact {
    /// Reads a complete weight file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        let header = Header::parse(bytes)?;
        let (values, _) = bytes[HEADER_LEN..].as_chunks::<4>();
        Ok(Self {
            spec: header.spec,
            schema: header.schema,
            shape: header.shape,
            activation: header.activation,
            params: values.iter().copied().map(f32::from_le_bytes).collect(),
        })
    }

    /// The complete weight file. The same weights always give the same bytes.
    ///
    /// # Panics
    /// If a layer is wider than the format allows, which is billions of neurons in the first hidden
    /// layer and 65,535 in the next ones. With pieces, there can be 65,535 of those and of any neurons.
    pub fn to_bytes(&self) -> Vec<u8> {
        let width = |neurons: usize| {
            u32::try_from(neurons)
                .expect("layer widths fit into 32 bits")
                .to_le_bytes()
        };
        let (&first, further) =
            (self.shape.hidden_layers().split_first()).expect("there is a layer");
        let pieces = self.shape.pieces;
        let version = match further {
            _ if pieces > 0 => CUT,
            [] => FLAT,
            _ => DEEP,
        };
        let mut bytes = Vec::with_capacity(HEADER_LEN + 4 * self.params.len());
        bytes.extend(MAGIC);
        bytes.extend(version.to_le_bytes());
        bytes.extend([self.activation as u8, 0]);
        bytes.extend(width(self.shape.inputs));
        if pieces > 0 {
            for count in [first, pieces] {
                let count = u16::try_from(count).expect("behind pieces, layers fit into 16 bits");
                bytes.extend(count.to_le_bytes());
            }
        } else {
            bytes.extend(width(first));
        }
        bytes.extend(width(self.shape.outputs));
        for layer in 0..MAX_HIDDEN_LAYERS - 1 {
            let neurons = further.get(layer).copied().unwrap_or(0);
            let neurons = u16::try_from(neurons).expect("further layers fit into 16 bits");
            bytes.extend(neurons.to_le_bytes());
        }
        bytes.extend(self.spec.as_raw().to_le_bytes());
        bytes.extend(self.schema.to_le_bytes());
        bytes.extend([0; 8]);
        bytes.extend(self.params.iter().flat_map(|param| param.to_le_bytes()));

        let checksum = checksum(&bytes);
        bytes[CHECKSUM_AT..HEADER_LEN].copy_from_slice(&checksum.to_le_bytes());
        bytes
    }
}

const fn checksum(bytes: &[u8]) -> u64 {
    let (header, params) = bytes.split_at(HEADER_LEN);
    Fnv1a::new()
        .write(header.split_at(CHECKSUM_AT).0)
        .write(params)
        .finish()
}

const fn read_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

const fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

const fn read_u64(bytes: &[u8], at: usize) -> u64 {
    read_u32(bytes, at) as u64 | (read_u32(bytes, at + 4) as u64) << 32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn artifact() -> WeightArtifact {
        artifact_in(Shape::new(3, 2, 1))
    }

    /// One, two and three hidden layers, and two behind pieces.
    fn artifacts() -> [WeightArtifact; 4] {
        let deep = |hidden: &[usize]| Shape::deep(3, hidden, 1);
        let mut cut = artifact_in(deep(&[2, 4]).with_pieces(5));
        cut.params[..5].copy_from_slice(&[0.0, 0.0, 1.0, 2.0, 2.0]);
        let [one, two, three] = [&[2][..], &[2, 4], &[2, 4, 3]].map(|one| artifact_in(deep(one)));
        [one, two, three, cut]
    }

    fn artifact_in(shape: Shape) -> WeightArtifact {
        WeightArtifact {
            spec: SpecHash::from_raw(0x0123_4567_89ab_cdef),
            schema: 0xfedc_ba98_7654_3210,
            shape,
            activation: Activation::Sigmoid,
            params: (0..shape.param_count())
                .map(|i| i as f32 * -0.37 + 1.0)
                .collect(),
        }
    }

    #[test]
    fn round_trips() {
        for artifact in artifacts() {
            let bytes = artifact.to_bytes();
            assert_eq!(bytes.len(), HEADER_LEN + 4 * artifact.params.len());
            assert_eq!(WeightArtifact::from_bytes(&bytes), Ok(artifact));
        }
    }

    /// Everybody who has weights has them in version 1.
    #[test]
    fn one_hidden_layer_is_still_version_1() {
        let [flat, deep, _, cut] = artifacts().map(|artifact| artifact.to_bytes());
        assert_eq!((flat[4], &flat[20..24]), (1, &[0; 4][..]));
        assert_eq!((deep[4], &deep[20..24]), (2, &[4, 0, 0, 0][..]));
        assert_eq!((cut[4], &cut[12..16]), (3, &[2, 0, 5, 0][..]));
    }

    #[test]
    fn a_piece_belongs_to_an_input() {
        let [_, _, _, artifact] = artifacts();
        for which in [3.0, -1.0, 0.5, f32::NAN, f32::INFINITY, 1e20] {
            let mut artifact = artifact.clone();
            artifact.params[2] = which;
            assert_eq!(
                WeightArtifact::from_bytes(&artifact.to_bytes()),
                Err(FormatError::UnknownInput),
                "{which}"
            );
        }
        let mut bytes = artifact.to_bytes();
        bytes[14] = 0;
        assert_eq!(
            WeightArtifact::from_bytes(&bytes),
            Err(FormatError::EmptyLayer)
        );
    }

    #[test]
    fn loads_from_any_alignment() {
        let artifact = artifact();
        for offset in 0..4 {
            let mut shifted = vec![0; offset];
            shifted.extend(artifact.to_bytes());
            assert_eq!(
                WeightArtifact::from_bytes(&shifted[offset..]).as_ref(),
                Ok(&artifact)
            );
        }
    }

    #[test]
    fn every_flipped_bit_is_detected() {
        for bytes in artifacts().map(|artifact| artifact.to_bytes()) {
            for i in 0..bytes.len() * 8 {
                let mut corrupt = bytes.clone();
                corrupt[i / 8] ^= 1 << (i % 8);
                assert!(WeightArtifact::from_bytes(&corrupt).is_err(), "bit {i}");
            }
        }
    }

    #[test]
    fn every_truncation_is_detected() {
        for bytes in artifacts().map(|artifact| artifact.to_bytes()) {
            for len in 0..bytes.len() {
                assert!(WeightArtifact::from_bytes(&bytes[..len]).is_err());
            }
        }
    }

    #[test]
    fn absurd_layer_widths_do_not_overflow() {
        let mut bytes = artifact().to_bytes();
        bytes[8..20].fill(0xff);
        assert_eq!(
            WeightArtifact::from_bytes(&bytes),
            Err(FormatError::WrongLength)
        );
    }

    #[test]
    fn specific_errors_are_reported() {
        let with = |at: usize, value: u8| {
            let mut bytes = artifact().to_bytes();
            bytes[at] = value;
            WeightArtifact::from_bytes(&bytes).unwrap_err()
        };
        assert_eq!(with(0, b'X'), FormatError::BadMagic);
        assert_eq!(with(4, 9), FormatError::UnsupportedVersion);
        assert_eq!(with(6, 7), FormatError::UnknownActivation);
        assert_eq!(with(8, 0), FormatError::EmptyLayer);
        let mut gap = artifact_in(Shape::deep(3, &[2, 4, 3], 1)).to_bytes();
        gap[20] = 0; // no second hidden layer, but a third one
        assert_eq!(
            WeightArtifact::from_bytes(&gap),
            Err(FormatError::EmptyLayer)
        );
        assert_eq!(with(HEADER_LEN, 0xAA), FormatError::ChecksumMismatch);
        assert_eq!(
            WeightArtifact::from_bytes(b"NRLW"),
            Err(FormatError::Truncated)
        );
    }

    #[test]
    fn parsing_works_at_compile_time() {
        // Weights of a 1-1-1 network: hidden = relu(2x + 0), output = 3h + 1.
        const BYTES: [u8; HEADER_LEN + 16] = {
            let mut bytes = [0; HEADER_LEN + 16];
            let head = *b"NRLW\x01\0\0\0\x01\0\0\0\x01\0\0\0\x01\0\0\0";
            let mut i = 0;
            while i < head.len() {
                bytes[i] = head[i];
                i += 1;
            }
            let params = [2.0f32, 0.0, 3.0, 1.0];
            let mut i = 0;
            while i < 16 {
                bytes[HEADER_LEN + i] = params[i / 4].to_le_bytes()[i % 4];
                i += 1;
            }
            let sum = checksum(&bytes).to_le_bytes();
            let mut i = 0;
            while i < 8 {
                bytes[CHECKSUM_AT + i] = sum[i];
                i += 1;
            }
            bytes
        };
        const HEADER: Header = match Header::parse(&BYTES) {
            Ok(header) => header,
            Err(error) => panic!("{}", error.message()),
        };
        static PARAMS: [f32; HEADER.shape.param_count()] = HEADER.params(&BYTES);
        assert_eq!(PARAMS, [2.0, 0.0, 3.0, 1.0]);
    }
}
