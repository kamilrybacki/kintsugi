use std::fmt;

/// 64-bit FNV-1a, usable in `const` contexts.
///
/// It guards against accidental mismatches (stale or truncated artifacts), not against tampering.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fnv1a(u64);

impl Fnv1a {
    pub(crate) const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    #[must_use]
    pub(crate) const fn write(mut self, bytes: &[u8]) -> Self {
        let mut i = 0;
        while i < bytes.len() {
            self.0 = (self.0 ^ bytes[i] as u64).wrapping_mul(0x0000_0100_0000_01b3);
            i += 1;
        }
        self
    }

    pub(crate) const fn finish(self) -> u64 {
        self.0
    }
}

/// Content address of a [`FunctionSpec`](super::FunctionSpec).
///
/// Changing the behavior text, signature, eval suites, laws or network size yields a new hash, so
/// weights trained for an older spec are never picked up by a newer one.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpecHash(u64);

impl SpecHash {
    /// The hash with this value, for example one that was read from a file.
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// The value that is written into files.
    pub const fn as_raw(self) -> u64 {
        self.0
    }

    /// Hashes `parts` with a separator, so that `["ab", "c"]` and `["a", "bc"]` differ.
    pub const fn of(parts: &[&str]) -> Self {
        let mut hash = Fnv1a::new();
        let mut i = 0;
        while i < parts.len() {
            hash = hash.write(parts[i].as_bytes()).write(&[0xff]);
            i += 1;
        }
        Self(hash.finish())
    }
}

impl fmt::Display for SpecHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

impl fmt::Debug for SpecHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SpecHash({self})")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_published_fnv1a_vectors() {
        assert_eq!(Fnv1a::new().finish(), 0xcbf2_9ce4_8422_2325);
        assert_eq!(Fnv1a::new().write(b"a").finish(), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(
            Fnv1a::new().write(b"foobar").finish(),
            0x8594_4171_f739_67e8
        );
    }

    #[test]
    fn part_boundaries_are_significant() {
        assert_ne!(SpecHash::of(&["ab", "c"]), SpecHash::of(&["a", "bc"]));
        assert_ne!(SpecHash::of(&["ab"]), SpecHash::of(&["ab", ""]));
    }

    #[test]
    fn displays_as_fixed_width_hex() {
        assert_eq!(SpecHash::from_raw(0xab).to_string(), "00000000000000ab");
    }
}
