//! The key to functions that are declared `sealed`. Without the feature of the same name there is
//! none, and everything here refuses rather than writing something readable.

use nemalite::{FunctionSpec, WeightArtifact};

/// Why a sealed function can't be read, trained or written.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum LockedError {
    #[cfg(feature = "sealed")]
    #[error(transparent)]
    Seal(#[from] nemalite::sealed::SealError),
    #[cfg(not(feature = "sealed"))]
    #[error("sealed functions need the feature `sealed` of `compiler`")]
    NoFeature,
}

/// What the key adds to the seed of the training. Nothing for functions that aren't sealed.
pub(crate) fn seed(spec: &FunctionSpec) -> Result<u64, LockedError> {
    if !spec.sealed {
        return Ok(0);
    }
    #[cfg(feature = "sealed")]
    return Ok(nemalite::sealed::key()?.seed(spec.hash));
    #[cfg(not(feature = "sealed"))]
    Err(LockedError::NoFeature)
}

pub(crate) fn seal_weights(weights: &WeightArtifact) -> Result<Vec<u8>, LockedError> {
    #[cfg(feature = "sealed")]
    return Ok(weights.seal(nemalite::sealed::key()?));
    #[cfg(not(feature = "sealed"))]
    {
        let _ = weights;
        Err(LockedError::NoFeature)
    }
}

pub(crate) fn open_weights(bytes: &[u8]) -> Result<WeightArtifact, LockedError> {
    #[cfg(feature = "sealed")]
    return Ok(WeightArtifact::unseal(bytes, nemalite::sealed::key()?)?);
    #[cfg(not(feature = "sealed"))]
    {
        let _ = bytes;
        Err(LockedError::NoFeature)
    }
}

pub(crate) fn seal_labels(spec: &FunctionSpec, csv: &str) -> Result<Vec<u8>, LockedError> {
    #[cfg(feature = "sealed")]
    return Ok(nemalite::sealed::key()?.seal_labels(spec.hash, csv));
    #[cfg(not(feature = "sealed"))]
    {
        let _ = (spec, csv);
        Err(LockedError::NoFeature)
    }
}

pub(crate) fn open_labels(spec: &FunctionSpec, bytes: &[u8]) -> Result<String, LockedError> {
    #[cfg(feature = "sealed")]
    return Ok(nemalite::sealed::key()?.open_labels(spec.hash, bytes)?);
    #[cfg(not(feature = "sealed"))]
    {
        let _ = (spec, bytes);
        Err(LockedError::NoFeature)
    }
}
