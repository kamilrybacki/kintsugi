//! Weights and labels that nobody can read without the key.
//!
//! A function that is declared `sealed` keeps its files encrypted, in the repository and in the
//! finished program. The program needs the key once, before the first call:
//!
//! ```ignore
//! #[nematic_fn(behavior = "..", eval_suite = [tickets], sealed)]
//! fn is_urgent(ticket: Ticket) -> bool;
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     is_urgent::unlock()?; // with the key from `NEMALITE_KEY`
//!     # Ok(())
//! }
//! ```
//!
//! To get the key from somewhere else, call [`set_key`] before that.
//!
//! The cipher is XChaCha20-Poly1305. It also notices every change, so a program refuses weights
//! that somebody without the key has replaced. The nonce is an HMAC-SHA256 of the content, which
//! keeps a promise of this library: the same labels and the same key always give the same bytes.
//! The keys for weights, labels, nonces and seeds are derived from yours with HKDF-SHA256.
//!
//! None of that protects a program from the person who runs it, because its memory holds the key
//! and the weights.

use std::fmt;
use std::str::FromStr;
use std::sync::OnceLock;

use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use hkdf::Hkdf;
use hmac::{Hmac, Mac};
use sha2::Sha256;
use zeroize::Zeroizing;

use crate::domain::{SpecHash, WeightArtifact};
use crate::inference::{FormatError, HEADER_LEN, Header, SEALED_MAGIC};

/// Environment variable with the key, unless there was a call of [`set_key`].
pub const VARIABLE: &str = "NEMALITE_KEY";

const NONCE_LEN: usize = 24;
const TAG_LEN: usize = 16;
/// Bytes that sealing adds.
pub(crate) const OVERHEAD: usize = NONCE_LEN + TAG_LEN;

const LABELS_MAGIC: [u8; 8] = *b"NRLL\x01\0\0\0";

static KEY: OnceLock<Key> = OnceLock::new();

/// Why something stays closed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SealError {
    /// Nobody has given the program a key.
    NoKey,
    /// There is one, but it isn't written as 64 hexadecimal digits.
    MalformedKey,
    /// Another key was set or used before. A process has only one.
    KeyInUse,
    /// The key is another one, or the file isn't what was written with it.
    Refused,
    /// This isn't a sealed file at all.
    Format(FormatError),
}

impl fmt::Display for SealError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoKey => write!(
                f,
                "there is no key, set `{VARIABLE}` or call `nemalite::sealed::set_key` first"
            ),
            Self::MalformedKey => write!(
                f,
                "a key has 64 hexadecimal digits, as `cargo nemalite key` prints them"
            ),
            Self::KeyInUse => f.write_str("this process uses another key already"),
            Self::Refused => f.write_str("the key doesn't fit, or somebody has changed the file"),
            Self::Format(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for SealError {}

/// 256 secret bits. Make them with `cargo nemalite key`, and never from a password.
#[derive(Clone)]
pub struct Key(Zeroizing<[u8; 32]>);

impl Key {
    /// The key with these bytes. They have to be random.
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(Zeroizing::new(bytes))
    }

    /// The key in the environment variable [`NEMALITE_KEY`](VARIABLE).
    pub fn from_env() -> Result<Self, SealError> {
        match std::env::var(VARIABLE) {
            Ok(text) => Zeroizing::new(text).trim().parse(),
            Err(std::env::VarError::NotPresent) => Err(SealError::NoKey),
            Err(std::env::VarError::NotUnicode(_)) => Err(SealError::MalformedKey),
        }
    }

    /// The 64 digits that [`parse`](str::parse) turns back into this key.
    pub fn to_hex(&self) -> Zeroizing<String> {
        let digits = self.0.iter().map(|byte| format!("{byte:02x}"));
        Zeroizing::new(digits.collect())
    }

    /// Seed for training the function with this hash. Without the key, even somebody who knows all
    /// labels can't make the same weights again.
    pub fn seed(&self, spec: SpecHash) -> u64 {
        let mut seed = [0; 8];
        self.derive(&[b"seed", &spec.as_raw().to_le_bytes()], &mut seed);
        u64::from_le_bytes(seed)
    }

    /// Encrypts labels, or any other text that belongs to the function with this hash.
    pub fn seal_labels(&self, spec: SpecHash, text: &str) -> Vec<u8> {
        self.seal(b"labels", &labels_header(spec), text.as_bytes())
    }

    /// The text that went into [`seal_labels`](Self::seal_labels) for the same function.
    pub fn open_labels(&self, spec: SpecHash, bytes: &[u8]) -> Result<String, SealError> {
        let header = labels_header(spec);
        let Some((begin, _)) = bytes.split_at_checked(LABELS_MAGIC.len()) else {
            return Err(SealError::Format(FormatError::Truncated));
        };
        if begin != LABELS_MAGIC {
            return Err(SealError::Format(FormatError::BadMagic));
        }
        let text = self.open(b"labels", &header, bytes)?;
        String::from_utf8(text).map_err(|_| SealError::Refused)
    }

    /// The header stays readable, but can't be changed either.
    fn seal(&self, purpose: &[u8], header: &[u8], content: &[u8]) -> Vec<u8> {
        let nonce = self.nonce(purpose, header, content);
        let payload = Payload {
            msg: content,
            aad: header,
        };
        let sealed = (self.cipher(purpose).encrypt(&nonce, payload))
            .expect("nothing here is longer than 256 GB");
        [header, &nonce[..], &sealed].concat()
    }

    fn open(&self, purpose: &[u8], header: &[u8], bytes: &[u8]) -> Result<Vec<u8>, SealError> {
        let sealed = bytes.strip_prefix(header).ok_or(SealError::Refused)?;
        let (nonce, sealed) = (sealed.split_first_chunk::<NONCE_LEN>())
            .ok_or(SealError::Format(FormatError::Truncated))?;
        let payload = Payload {
            msg: sealed,
            aad: header,
        };
        self.cipher(purpose)
            .decrypt(&XNonce::from(*nonce), payload)
            .map_err(|_| SealError::Refused)
    }

    fn cipher(&self, purpose: &[u8]) -> XChaCha20Poly1305 {
        let mut key = Zeroizing::new([0; 32]);
        self.derive(&[b"cipher", purpose], &mut *key);
        XChaCha20Poly1305::new(&(*key).into())
    }

    /// Other content gets another nonce. Only the very same content gets the same one, and then the
    /// result is the very same file.
    fn nonce(&self, purpose: &[u8], header: &[u8], content: &[u8]) -> XNonce {
        let mut key = Zeroizing::new([0; 32]);
        self.derive(&[b"nonce", purpose], &mut *key);
        let mut mac = <Hmac<Sha256> as KeyInit>::new_from_slice(&*key).expect("any length will do");
        mac.update(&(header.len() as u64).to_le_bytes());
        mac.update(header);
        mac.update(content);
        let digest: [u8; 32] = mac.finalize().into_bytes().into();
        let nonce = digest.first_chunk::<NONCE_LEN>();
        XNonce::from(*nonce.expect("a digest is longer than a nonce"))
    }

    fn derive(&self, purpose: &[&[u8]], out: &mut [u8]) {
        let context = [&[&b"nemalite 1"[..]], purpose].concat();
        Hkdf::<Sha256>::new(None, &*self.0)
            .expand_multi_info(&separated(&context), out)
            .expect("the output is short");
    }
}

/// Each part with a zero after it. None of them contains one except numbers, which come last.
fn separated<'a>(parts: &[&'a [u8]]) -> Vec<&'a [u8]> {
    parts.iter().flat_map(|part| [*part, &[0]]).collect()
}

fn labels_header(spec: SpecHash) -> Vec<u8> {
    [&LABELS_MAGIC[..], &spec.as_raw().to_le_bytes()].concat()
}

impl FromStr for Key {
    type Err = SealError;

    fn from_str(text: &str) -> Result<Self, SealError> {
        let (pairs, []) = text.as_bytes().as_chunks::<2>() else {
            return Err(SealError::MalformedKey);
        };
        let mut key = Self::from_bytes([0; 32]);
        if pairs.len() != key.0.len() {
            return Err(SealError::MalformedKey);
        }
        let digit = |digit: u8| (digit as char).to_digit(16).map(|value| value as u8);
        for (byte, &[high, low]) in key.0.iter_mut().zip(pairs) {
            let (high, low) = (digit(high).zip(digit(low))).ok_or(SealError::MalformedKey)?;
            *byte = high << 4 | low;
        }
        Ok(key)
    }
}

/// Doesn't show it.
impl fmt::Debug for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Key(..)")
    }
}

/// Gives this process its key, for programs that don't want it in an environment variable. Has to
/// happen before anything sealed is used.
pub fn set_key(key: Key) -> Result<(), SealError> {
    KEY.set(key).map_err(|_| SealError::KeyInUse)
}

/// The key of this process: the one from [`set_key`], or else the one in the environment.
pub fn key() -> Result<&'static Key, SealError> {
    if let Some(key) = KEY.get() {
        return Ok(key);
    }
    let key = Key::from_env()?;
    Ok(KEY.get_or_init(|| key))
}

impl WeightArtifact {
    /// The complete weight file, encrypted. Spec, features and layer widths stay readable, because
    /// the compiler checks them.
    pub fn seal(&self, key: &Key) -> Vec<u8> {
        let plain = self.to_bytes();
        let (header, params) = plain.split_at(HEADER_LEN);
        let mut header = header.to_vec();
        header[..SEALED_MAGIC.len()].copy_from_slice(&SEALED_MAGIC);
        // The checksum would tell somebody who guesses the weights whether that was right.
        header[Header::CHECKSUM_AT..].fill(0);
        key.seal(b"weights", &header, params)
    }

    /// Reads what [`seal`](Self::seal) wrote.
    pub fn unseal(bytes: &[u8], key: &Key) -> Result<Self, SealError> {
        let header = Header::parse_sealed(bytes).map_err(SealError::Format)?;
        let params = Zeroizing::new(key.open(b"weights", &bytes[..HEADER_LEN], bytes)?);
        let (values, _) = params.as_chunks::<4>();
        Ok(Self {
            spec: header.spec,
            schema: header.schema,
            shape: header.shape,
            activation: header.activation,
            params: values.iter().copied().map(f32::from_le_bytes).collect(),
        })
    }
}

/// Encrypted weights in a finished program. `#[nematic_fn]` makes one per sealed function.
#[doc(hidden)]
pub struct Sealed {
    name: &'static str,
    bytes: &'static [u8],
    /// In the order that [`Packed`](crate::inference::Packed) needs.
    params: OnceLock<Vec<f32>>,
}

impl Sealed {
    pub const fn new(name: &'static str, bytes: &'static [u8]) -> Self {
        Self {
            name,
            bytes,
            params: OnceLock::new(),
        }
    }

    pub fn unlock(&self) -> Result<(), SealError> {
        if self.params.get().is_none() {
            let weights = WeightArtifact::unseal(self.bytes, key()?)?;
            // Another thread may have been faster, with the same result.
            let _ = self.params.set(weights.packed());
        }
        Ok(())
    }

    /// # Panics
    /// If it can't be unlocked.
    pub fn params(&self) -> &[f32] {
        if let Err(error) = self.unlock() {
            panic!("`{}` is sealed: {error}", self.name);
        }
        self.params.get().expect("it was unlocked just now")
    }
}

impl fmt::Debug for Sealed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (f.debug_struct("Sealed").field("name", &self.name)).finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{Activation, Shape};

    const SPEC: SpecHash = SpecHash::from_raw(0x0123_4567_89ab_cdef);

    fn key() -> Key {
        Key::from_bytes(std::array::from_fn(|i| i as u8))
    }

    fn weights() -> WeightArtifact {
        let shape = Shape::deep(3, &[4, 2], 1);
        WeightArtifact {
            spec: SPEC,
            schema: 5,
            shape,
            activation: Activation::Sigmoid,
            params: (0..shape.param_count()).map(|i| i as f32 * 0.5).collect(),
        }
    }

    #[test]
    fn weights_survive_and_always_give_the_same_file() {
        let sealed = weights().seal(&key());
        assert_eq!(sealed, weights().seal(&key()));
        assert_eq!(sealed.len(), weights().to_bytes().len() + OVERHEAD);
        assert_eq!(WeightArtifact::unseal(&sealed, &key()), Ok(weights()));
    }

    #[test]
    fn nothing_of_the_weights_can_be_seen() {
        let (plain, sealed) = (weights().to_bytes(), weights().seal(&key()));
        for value in plain[HEADER_LEN..].chunks(4).filter(|v| **v != [0; 4]) {
            assert!(
                !sealed[HEADER_LEN..]
                    .windows(4)
                    .any(|window| window == value)
            );
        }
        assert_eq!(sealed[Header::CHECKSUM_AT..HEADER_LEN], [0; 8]);
        // Not even whether two functions have the same ones.
        let mut other = weights();
        other.spec = SpecHash::from_raw(9);
        assert_ne!(sealed[HEADER_LEN..], other.seal(&key())[HEADER_LEN..]);
        assert_ne!(WeightArtifact::from_bytes(&sealed), Ok(weights()));
    }

    #[test]
    fn every_change_and_every_other_key_is_refused() {
        let sealed = weights().seal(&key());
        for i in 0..sealed.len() * 8 {
            let mut changed = sealed.clone();
            changed[i / 8] ^= 1 << (i % 8);
            assert!(WeightArtifact::unseal(&changed, &key()).is_err(), "bit {i}");
        }
        for len in 0..sealed.len() {
            assert!(WeightArtifact::unseal(&sealed[..len], &key()).is_err());
        }
        for i in 0..256 {
            let mut other = key();
            other.0[i / 8] ^= 1 << (i % 8);
            let refused = WeightArtifact::unseal(&sealed, &other);
            assert_eq!(refused, Err(SealError::Refused));
        }
    }

    #[test]
    fn labels_belong_to_one_function() {
        let sealed = key().seal_labels(SPEC, "load,=on\n1,1\n");
        assert_eq!(key().open_labels(SPEC, &sealed).unwrap(), "load,=on\n1,1\n");
        let other = SpecHash::from_raw(1);
        assert_eq!(key().open_labels(other, &sealed), Err(SealError::Refused));
        for len in 0..sealed.len() {
            assert!(key().open_labels(SPEC, &sealed[..len]).is_err());
        }
        assert_eq!(
            key().open_labels(SPEC, b"load,=on\n1,1\n"),
            Err(SealError::Format(FormatError::BadMagic))
        );
    }

    #[test]
    fn seeds_need_the_key() {
        let seeds = [
            key().seed(SPEC),
            key().seed(SpecHash::from_raw(1)),
            Key::from_bytes([7; 32]).seed(SPEC),
        ];
        assert!(seeds[0] != seeds[1] && seeds[0] != seeds[2]);
        assert_eq!(seeds[0], key().seed(SPEC));
    }

    /// If one of these changes, nobody can open their files anymore.
    #[test]
    fn the_format_stays_as_it_is() {
        let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(
            hex(&key().seal_labels(SPEC, "a")),
            "4e524c4c01000000efcdab8967452301\
             52c6796f5669840cb5128ba246807ce4aa2b04b664411993\
             9f391ef4494fedc26899f14c5bc9dd3d87"
        );
        assert_eq!(format!("{:016x}", key().seed(SPEC)), "cb112122109b58b5");
    }

    #[test]
    fn keys_are_64_digits() {
        let text = key().to_hex();
        assert_eq!(&text[..8], "00010203");
        assert_eq!(text.parse::<Key>().unwrap().0, key().0);
        assert_eq!(text.to_uppercase().parse::<Key>().unwrap().0, key().0);
        for wrong in [
            "",
            &text[2..],
            &text.replace('0', "g"),
            &text.replace('0', "ż"),
        ] {
            assert_eq!(wrong.parse::<Key>().unwrap_err(), SealError::MalformedKey);
        }
        assert_eq!(format!("{:?}", key()), "Key(..)");
    }
}
