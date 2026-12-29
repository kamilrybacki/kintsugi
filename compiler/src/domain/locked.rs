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
