//! Everything that needs the key to functions that are declared `sealed`. Without the feature of the same
//! name there is none, and all of this refuses rather than writing something readable.

#[cfg(feature = "online-tuning")]
use nemalite::feedback::Report;
use nemalite::{FunctionSpec, WeightArtifact};

use crate::domain::LockedError;
#[cfg(feature = "online-tuning")]
use crate::domain::{self, LogError};

/// What the key adds to the seed of the training. Nothing for functions that aren't sealed.
pub(super) fn seed(spec: &FunctionSpec) -> Result<u64, LockedError> {
    if !spec.sealed {
        return Ok(0);
    }
    #[cfg(feature = "sealed")]
    return Ok(nemalite::sealed::key()?.seed(spec.hash));
    #[cfg(not(feature = "sealed"))]
    Err(LockedError::NoFeature)
}

pub(super) fn seal_weights(weights: &WeightArtifact) -> Result<Vec<u8>, LockedError> {
    #[cfg(feature = "sealed")]
    return Ok(weights.seal(nemalite::sealed::key()?));
    #[cfg(not(feature = "sealed"))]
    {
        let _ = weights;
        Err(LockedError::NoFeature)
    }
}

pub(super) fn open_weights(bytes: &[u8]) -> Result<WeightArtifact, LockedError> {
    #[cfg(feature = "sealed")]
    return Ok(WeightArtifact::unseal(bytes, nemalite::sealed::key()?)?);
    #[cfg(not(feature = "sealed"))]
    {
        let _ = bytes;
        Err(LockedError::NoFeature)
    }
}

pub(super) fn seal_labels(spec: &FunctionSpec, csv: &str) -> Result<Vec<u8>, LockedError> {
    #[cfg(feature = "sealed")]
    return Ok(nemalite::sealed::key()?.seal_labels(spec.hash, csv));
    #[cfg(not(feature = "sealed"))]
    {
        let _ = (spec, csv);
        Err(LockedError::NoFeature)
    }
}

pub(super) fn open_labels(spec: &FunctionSpec, bytes: &[u8]) -> Result<String, LockedError> {
    #[cfg(feature = "sealed")]
    return Ok(nemalite::sealed::key()?.open_labels(spec.hash, bytes)?);
    #[cfg(not(feature = "sealed"))]
    {
        let _ = (spec, bytes);
        Err(LockedError::NoFeature)
    }
}

/// [`domain::read_log`] with the key of this process, should it take one.
#[cfg(feature = "online-tuning")]
pub fn read_log(spec: &FunctionSpec, text: &str) -> Result<Vec<Report>, LogError> {
    domain::read_log(spec, text, |row| open_labels(spec, row))
}
