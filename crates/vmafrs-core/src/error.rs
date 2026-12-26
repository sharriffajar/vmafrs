use std::fmt;

/// Errors returned by `vmafrs-core`.
#[derive(Debug, Clone, PartialEq)]
pub enum VmafError {
    /// Invalid argument passed to API.
    InvalidArg(String),
    /// Out-of-bounds or invalid picture dimensions.
    InvalidDimensions { width: usize, height: usize },
    /// Unsupported or invalid bit depth (`bpc` must be 8, 10, 12, or 16).
    InvalidBitDepth(u32),
    /// Stride is smaller than required row size.
    InvalidStride { stride: usize, min_required: usize },
    /// Reference and distorted pictures do not match in format, bit depth, or dimensions.
    PictureMismatch(String),
    /// Requested feature name is unknown or unsupported.
    UnknownFeature(String),
    /// Model JSON parsing or validation failed.
    ModelParse(String),
    /// Requested model size exceeds the safety limit (32 MiB).
    ModelTooLarge(usize),
    /// No scores available for requested frame or pooling.
    NoData,
    /// Invalid frame index.
    InvalidFrameIndex(usize),
    /// I/O error message.
    Io(String),
    /// Unsupported operation.
    Unsupported(String),
}

impl fmt::Display for VmafError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArg(msg) => write!(f, "invalid argument: {msg}"),
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid dimensions: {width}x{height} (must be 16..=16384)")
            }
            Self::InvalidBitDepth(bpc) => write!(f, "invalid bit depth: {bpc}"),
            Self::InvalidStride {
                stride,
                min_required,
            } => write!(f, "invalid stride: {stride} < {min_required}"),
            Self::PictureMismatch(msg) => write!(f, "picture mismatch: {msg}"),
            Self::UnknownFeature(name) => write!(f, "unknown feature: {name}"),
            Self::ModelParse(msg) => write!(f, "model parse error: {msg}"),
            Self::ModelTooLarge(sz) => write!(f, "model too large: {sz} bytes (max 32 MiB)"),
            Self::NoData => write!(f, "no score data available"),
            Self::InvalidFrameIndex(idx) => write!(f, "invalid frame index: {idx}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported: {msg}"),
        }
    }
}

impl std::error::Error for VmafError {}

pub type Result<T> = std::result::Result<T, VmafError>;
