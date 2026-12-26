use crate::error::{Result, VmafError};

/// Minimum allowed luma frame dimension (matches design spec safety bounds).
pub const MIN_DIM: usize = 16;
/// Maximum allowed luma frame dimension (matches design spec safety bounds).
pub const MAX_DIM: usize = 16_384;

/// Pixel format matching `enum VmafPixelFormat` in `libvmaf/picture.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub enum PixelFormat {
    Unknown = 0,
    Yuv420p = 1,
    Yuv422p = 2,
    Yuv444p = 3,
    Yuv400p = 4,
}

impl PixelFormat {
    pub fn from_c_int(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::Unknown),
            1 => Some(Self::Yuv420p),
            2 => Some(Self::Yuv422p),
            3 => Some(Self::Yuv444p),
            4 => Some(Self::Yuv400p),
            _ => None,
        }
    }

    pub fn chroma_dimensions(self, w: usize, h: usize) -> Option<(usize, usize)> {
        match self {
            Self::Unknown => None,
            Self::Yuv400p => Some((0, 0)),
            Self::Yuv420p => Some((w.div_ceil(2), h.div_ceil(2))),
            Self::Yuv422p => Some((w.div_ceil(2), h)),
            Self::Yuv444p => Some((w, h)),
        }
    }
}

/// Owned planar YUV picture supporting 8-, 10-, 12-, and 16-bit samples.
#[derive(Debug, Clone)]
pub struct Picture {
    pub pix_fmt: PixelFormat,
    pub bpc: u32,
    pub width: usize,
    pub height: usize,
    /// Luma plane stored as `u16` samples in native range `[0, (1 << bpc) - 1]`.
    pub y: Vec<u16>,
    pub u: Vec<u16>,
    pub v: Vec<u16>,
    pub chroma_width: usize,
    pub chroma_height: usize,
}

impl Picture {
    /// Allocate a zero-initialized picture.
    pub fn new(pix_fmt: PixelFormat, width: usize, height: usize, bpc: u32) -> Result<Self> {
        validate_dimensions(width, height)?;
        validate_bpc(bpc)?;
        let (cw, ch) = pix_fmt
            .chroma_dimensions(width, height)
            .ok_or_else(|| VmafError::InvalidArg("unsupported pixel format".into()))?;
        let y_len = width
            .checked_mul(height)
            .ok_or(VmafError::InvalidDimensions { width, height })?;
        let c_len = cw
            .checked_mul(ch)
            .ok_or(VmafError::InvalidDimensions { width: cw, height: ch })?;
        Ok(Self {
            pix_fmt,
            bpc,
            width,
            height,
            y: vec![0u16; y_len],
            u: vec![0u16; c_len],
            v: vec![0u16; c_len],
            chroma_width: cw,
            chroma_height: ch,
        })
    }

    /// Create a picture from an 8-bit luma buffer with row stride (in bytes).
    pub fn from_y_u8(
        pix_fmt: PixelFormat,
        width: usize,
        height: usize,
        data: &[u8],
        stride: usize,
    ) -> Result<Self> {
        validate_dimensions(width, height)?;
        if stride < width {
            return Err(VmafError::InvalidStride {
                stride,
                min_required: width,
            });
        }
        let needed = stride
            .checked_mul(height - 1)
            .and_then(|n| n.checked_add(width))
            .ok_or(VmafError::InvalidDimensions { width, height })?;
        if data.len() < needed {
            return Err(VmafError::InvalidArg(format!(
                "luma buffer too small: {} < {needed}",
                data.len()
            )));
        }
        let mut pic = Self::new(pix_fmt, width, height, 8)?;
        for row in 0..height {
            let src = &data[row * stride..row * stride + width];
            let dst = &mut pic.y[row * width..(row + 1) * width];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s as u16;
            }
        }
        Ok(pic)
    }

    /// Create a picture from a 16-bit (10/12/16 bpc) luma slice with row stride (in samples).
    pub fn from_y_u16(
        pix_fmt: PixelFormat,
        width: usize,
        height: usize,
        bpc: u32,
        data: &[u16],
        stride_samples: usize,
    ) -> Result<Self> {
        validate_dimensions(width, height)?;
        validate_bpc(bpc)?;
        if stride_samples < width {
            return Err(VmafError::InvalidStride {
                stride: stride_samples * 2,
                min_required: width * 2,
            });
        }
        let needed = stride_samples
            .checked_mul(height - 1)
            .and_then(|n| n.checked_add(width))
            .ok_or(VmafError::InvalidDimensions { width, height })?;
        if data.len() < needed {
            return Err(VmafError::InvalidArg(format!(
                "luma u16 buffer too small: {} < {needed}",
                data.len()
            )));
        }
        let max_val = ((1u32 << bpc) - 1) as u16;
        let mut pic = Self::new(pix_fmt, width, height, bpc)?;
        for row in 0..height {
            let src = &data[row * stride_samples..row * stride_samples + width];
            let dst = &mut pic.y[row * width..(row + 1) * width];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s.min(max_val);
            }
        }
        Ok(pic)
    }

    /// Validate that two pictures are compatible for comparison.
    pub fn check_pair(&self, other: &Self) -> Result<()> {
        if self.pix_fmt != other.pix_fmt {
            return Err(VmafError::PictureMismatch(format!(
                "pixel format {:?} vs {:?}",
                self.pix_fmt, other.pix_fmt
            )));
        }
        if self.bpc != other.bpc {
            return Err(VmafError::PictureMismatch(format!(
                "bpc {} vs {}",
                self.bpc, other.bpc
            )));
        }
        if self.width != other.width || self.height != other.height {
            return Err(VmafError::PictureMismatch(format!(
                "dimensions {}x{} vs {}x{}",
                self.width, self.height, other.width, other.height
            )));
        }
        Ok(())
    }

    #[inline]
    pub fn y_row(&self, row: usize) -> &[u16] {
        let start = row * self.width;
        &self.y[start..start + self.width]
    }

    #[inline]
    pub fn peak_value(&self) -> u32 {
        (1u32 << self.bpc) - 1
    }

    /// Maximum legal luma value scaled to 8-bit equivalent float (`0..=255`).
    #[inline]
    pub fn y_as_f64(&self, x: usize, y: usize) -> f64 {
        let sample = self.y[y * self.width + x] as f64;
        if self.bpc == 8 {
            sample
        } else {
            sample / ((1u32 << (self.bpc - 8)) as f64)
        }
    }
}

pub fn validate_dimensions(width: usize, height: usize) -> Result<()> {
    if !(MIN_DIM..=MAX_DIM).contains(&width) || !(MIN_DIM..=MAX_DIM).contains(&height) {
        return Err(VmafError::InvalidDimensions { width, height });
    }
    Ok(())
}

pub fn validate_bpc(bpc: u32) -> Result<()> {
    match bpc {
        8 | 10 | 12 | 16 => Ok(()),
        _ => Err(VmafError::InvalidBitDepth(bpc)),
    }
}

/// Mirror/reflect index matching `libvmaf` convolution padding.
#[inline]
pub fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let mut i = idx;
    let n = len as isize;
    while i < 0 || i >= n {
        if i < 0 {
            i = -i - 1;
        } else {
            i = 2 * n - i - 1;
        }
    }
    i as usize
}
