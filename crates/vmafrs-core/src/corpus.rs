use crate::picture::{Picture, PixelFormat};

/// Deterministic corpus fixture generator for tests and differential benchmarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixtureKind {
    /// Smooth horizontal/vertical gradient (banding sensitive).
    Gradient,
    /// Checkerboard / high-frequency detail.
    Texture,
    /// Moving diagonal bar across frames.
    Motion,
}

/// Generate a sequence of deterministic `(ref, dist)` picture pairs.
pub fn generate_corpus_pair(
    kind: FixtureKind,
    pix_fmt: PixelFormat,
    width: usize,
    height: usize,
    bpc: u32,
    num_frames: usize,
    distortion_step: i32,
) -> Vec<(Picture, Picture)> {
    let max_val = ((1u32 << bpc) - 1) as i32;
    let scale = 1i32 << (bpc - 8);
    let mut out = Vec::with_capacity(num_frames);

    for t in 0..num_frames {
        let mut ref_pic = Picture::new(pix_fmt, width, height, bpc).expect("valid fixture dims");
        let mut dist_pic = Picture::new(pix_fmt, width, height, bpc).expect("valid fixture dims");

        for y in 0..height {
            for x in 0..width {
                let val8: i32 = match kind {
                    FixtureKind::Gradient => {
                        let gx = (x * 255) / width.max(1);
                        let gy = (y * 255) / height.max(1);
                        (((gx + gy) / 2 + (t * 3)) % 256) as i32
                    }
                    FixtureKind::Texture => {
                        let cx = ((x + t * 2) / 4) & 1;
                        let cy = (y / 4) & 1;
                        let base = if (cx ^ cy) == 0 { 40 } else { 215 };
                        let fine = (((x * 13 + y * 29 + t * 7) % 17) as i32) - 8;
                        (base + fine).clamp(0, 255)
                    }
                    FixtureKind::Motion => {
                        let pos = ((x as i32) - (t as i32) * 5).rem_euclid(width as i32);
                        if pos < (width as i32) / 4 {
                            220
                        } else if (x + y) % 16 < 8 {
                            64
                        } else {
                            120
                        }
                    }
                };
                let r_sample = (val8 * scale).clamp(0, max_val) as u16;
                let noise = (((x * 7 + y * 11 + t * 13) % 5) as i32 - 2) * distortion_step * scale;
                let d_sample = (r_sample as i32 + noise).clamp(0, max_val) as u16;
                ref_pic.y[y * width + x] = r_sample;
                dist_pic.y[y * width + x] = d_sample;
            }
        }
        out.push((ref_pic, dist_pic));
    }
    out
}
