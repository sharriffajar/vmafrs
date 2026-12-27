use crate::picture::Picture;

/// Exact 5-tap separable Gaussian blur kernel from `Netflix/vmaf` `integer_motion.h`.
pub const MOTION_FILTER: [u32; 5] = [3571, 16004, 26386, 16004, 3571];
const MOTION_RADIUS: isize = 2;

/// Mirror boundary reflection matching `edge_16` in `integer_motion.h`.
#[inline]
fn motion_reflect(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    if idx < 0 {
        (-idx).min((len - 1) as isize) as usize
    } else if idx >= len as isize {
        let len_i = len as isize;
        (len_i - (idx - len_i + 1)).max(0) as usize
    } else {
        idx as usize
    }
}

/// Apply the exact `integer_motion` separable 5-tap Gaussian blur returning a Q8 buffer.
pub fn blur_luma_q8(pic: &Picture, tmp: &mut Vec<u16>, dst: &mut Vec<u16>) {
    let w = pic.width;
    let h = pic.height;
    let n = w * h;
    tmp.resize(n, 0);
    dst.resize(n, 0);

    // Matches `integer_motion.c`: output has 8 fractional bits (Q8 relative to 8-bit luma).
    let shift_var: u32 = pic.bpc;
    let add_before_shift: u64 = 1u64 << (shift_var - 1);

    // Vertical pass (y_convolution)
    for i in 0..h {
        let row_out = &mut tmp[i * w..(i + 1) * w];
        for j in 0..w {
            let mut accum: u64 = 0;
            for (k, &coeff) in MOTION_FILTER.iter().enumerate() {
                let y_tap = motion_reflect(i as isize - MOTION_RADIUS + k as isize, h);
                accum += (coeff as u64) * (pic.y[y_tap * w + j] as u64);
            }
            row_out[j] = ((accum + add_before_shift) >> shift_var) as u16;
        }
    }

    // Horizontal pass (x_convolution)
    let shift_add_round: u64 = 32768;
    for i in 0..h {
        let row_in = &tmp[i * w..(i + 1) * w];
        let row_out = &mut dst[i * w..(i + 1) * w];
        for (j, out_px) in row_out.iter_mut().enumerate().take(w) {
            let mut accum: u64 = 0;
            for (k, &coeff) in MOTION_FILTER.iter().enumerate() {
                let x_tap = motion_reflect(j as isize - MOTION_RADIUS + k as isize, w);
                accum += (coeff as u64) * (row_in[x_tap] as u64);
            }
            *out_px = ((accum + shift_add_round) >> 16) as u16;
        }
    }
}

/// Compute normalized SAD between two Q8 blurred luma planes matching `integer_motion.c`.
#[inline]
pub fn normalized_sad_q8(a: &[u16], b: &[u16], width: usize, height: usize) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sad: u64 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sad += (x as i32 - y as i32).unsigned_abs() as u64;
    }
    (((sad as f64) / 256.0) as f32 / ((width * height) as f32)) as f64
}

/// Streaming `integer_motion` extractor with 1-frame lookahead for `motion2`.
#[derive(Debug, Clone)]
pub struct MotionExtractor {
    blur: [Vec<u16>; 3],
    tmp: Vec<u16>,
    count: usize,
    last_motion: f64,
    pub motion_force_zero: bool,
}

impl Default for MotionExtractor {
    fn default() -> Self {
        Self::new(false)
    }
}

impl MotionExtractor {
    pub fn new(motion_force_zero: bool) -> Self {
        Self {
            blur: [Vec::new(), Vec::new(), Vec::new()],
            tmp: Vec::new(),
            count: 0,
            last_motion: 0.0,
            motion_force_zero,
        }
    }

    /// Push a reference frame and return `(motion_for_curr, optional_motion2_for_prev)`.
    pub fn push_frame(&mut self, ref_pic: &Picture, index: usize) -> (f64, Option<(usize, f64)>) {
        if self.motion_force_zero {
            self.count = self.count.max(index + 1);
            return (0.0, Some((index, 0.0)));
        }

        let b0 = index % 3;
        let b1 = (index + 1) % 3;
        let b2 = (index + 2) % 3;

        blur_luma_q8(ref_pic, &mut self.tmp, &mut self.blur[b0]);
        self.count = index + 1;

        if index == 0 {
            self.last_motion = 0.0;
            return (0.0, Some((0, 0.0)));
        }

        let score = normalized_sad_q8(
            &self.blur[b2],
            &self.blur[b0],
            ref_pic.width,
            ref_pic.height,
        );
        self.last_motion = score;

        if index == 1 {
            return (score, None);
        }

        let score2_prev = normalized_sad_q8(
            &self.blur[b2],
            &self.blur[b1],
            ref_pic.width,
            ref_pic.height,
        );
        let motion2 = score2_prev.min(score);
        (score, Some((index - 1, motion2)))
    }

    /// Flush the pending `motion2` score for the last frame.
    pub fn flush(&self) -> Option<(usize, f64)> {
        if self.motion_force_zero || self.count <= 1 {
            return None;
        }
        Some((self.count - 1, self.last_motion))
    }
}
