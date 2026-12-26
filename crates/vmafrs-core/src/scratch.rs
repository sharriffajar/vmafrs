/// Reusable scratch buffer pool to avoid repeated per-frame heap allocations.
#[derive(Debug, Default)]
pub struct ScratchPool {
    f64_bufs: Vec<Vec<f64>>,
    u16_bufs: Vec<Vec<u16>>,
}

impl ScratchPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Take a `Vec<f64>` buffer resized to `len` (zero-filled).
    pub fn take_f64(&mut self, len: usize) -> Vec<f64> {
        let mut buf = self.f64_bufs.pop().unwrap_or_default();
        buf.clear();
        buf.resize(len, 0.0);
        buf
    }

    /// Return a `Vec<f64>` buffer to the pool for reuse.
    pub fn put_f64(&mut self, buf: Vec<f64>) {
        if buf.capacity() > 0 && self.f64_bufs.len() < 16 {
            self.f64_bufs.push(buf);
        }
    }

    /// Take a `Vec<u16>` buffer resized to `len` (zero-filled).
    pub fn take_u16(&mut self, len: usize) -> Vec<u16> {
        let mut buf = self.u16_bufs.pop().unwrap_or_default();
        buf.clear();
        buf.resize(len, 0);
        buf
    }

    /// Return a `Vec<u16>` buffer to the pool for reuse.
    pub fn put_u16(&mut self, buf: Vec<u16>) {
        if buf.capacity() > 0 && self.u16_bufs.len() < 16 {
            self.u16_bufs.push(buf);
        }
    }

    pub fn cached_f64_count(&self) -> usize {
        self.f64_bufs.len()
    }

    pub fn cached_u16_count(&self) -> usize {
        self.u16_bufs.len()
    }
}
