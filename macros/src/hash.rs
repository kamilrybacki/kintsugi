/// 64-bit FNV-1a over `parts`, each followed by a separator byte.
///
/// Same algorithm as `kintsugi::SpecHash::of`. It is repeated here because `kintsugi` depends on this
/// crate, not the other way around.
pub(crate) fn hash(parts: &[&str]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for byte in part.bytes().chain([0xff]) {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::hash;

    #[test]
    fn is_stable_and_respects_part_boundaries() {
        // A change here would orphan every artifact that has ever been frozen.
        assert_eq!(hash(&[]), 0xcbf2_9ce4_8422_2325);
        assert_ne!(hash(&["ab", "c"]), hash(&["a", "bc"]));
    }
}
