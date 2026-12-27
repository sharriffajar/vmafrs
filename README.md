# vmafrs

**Pure-Rust VMAF (*Video Multimethod Assessment Fusion*) video quality engine** with a drop-in `libvmaf.so.3` C ABI layer.

`vmafrs` implements core Netflix `libvmaf` v3.x feature extractors, LibSVM RBF model evaluation, additional quality metrics (CAMBI with per-pixel banding heatmap, SSIM, MS-SSIM, CIEDE2000, PSNR), and deterministic multi-threaded batch processing—without linking any external C/C++ video-quality libraries (`libvmaf`, `libstdc++`, or `libsvm`).

## Workspace Structure

- **`crates/vmafrs`** — Public facade crate (`#![forbid(unsafe_code)]`).
- **`crates/vmafrs-core`** — Pure-Rust engine (`#![forbid(unsafe_code)]`):
  - `picture`: planar YUV (`YUV420P`, `YUV422P`, `YUV444P`, `YUV400P`), 8/10/12/16-bit samples, dimension & stride validation.
  - `motion`: `integer_motion` exact 5-tap separable Gaussian blur (`{3571, 16004, 26386, 16004, 3571}`), Q8 SAD, `motion2` lookahead & flush.
  - `vif`: 4-scale Gaussian pyramid using upstream `integer_vif.h` filter tables, flat-region non-log branch, and `vif_enhn_gain_limit` (NEG support).
  - `adm`: 4-scale DWT2 (`db2`), `dwt_quant_step` CSF weighting, `angle_flag` decoupling, contrast masking (`adm_cm`), and `adm_enhn_gain_limit` (NEG support).
  - `svm` / `model`: official Netflix VMAF JSON model loader (`vmaf_v0.6.1`, `vmaf_v0.6.1neg`, `vmaf_4k_v0.6.1`), LibSVM `nu_svr` RBF evaluator, linear rescale, optional `score_transform`, and clipping.
  - `cambi`: Contrast Aware Multiscale Banding Index + normalized per-pixel banding heatmap export.
  - `ssim`: `float_ssim` and 5-scale `float_ms_ssim` (Wang et al. weights).
  - `ciede2000`: BT.709 YUV → sRGB → CIE L\*a\*b\* → ΔE00.
  - `psnr`, `pool`, `output` (`JSON` / `XML` / `CSV`), `scratch` (`ScratchPool`), and `context` (`VmafContext::push_batch_parallel`).
- **`crates/vmafrs-capi`** — Drop-in `libvmaf.so.3` C ABI layer (`cdylib` + `rlib`, `SONAME libvmaf.so.3`). All `unsafe` code in the workspace is strictly isolated here.
- **`crates/vmafrs-diff-test`** — Differential test & HTML report runner (`report.json` + `report.html` with CAMBI heatmap canvas).

## Quick Start

```bash
# Run unit & ABI tests
cargo test --workspace

# Build and stage drop-in libvmaf.so.3 (release profile)
./scripts/stage_libvmaf.sh

# Verify loaded shared library symbols and /proc/self/maps (no libstdc++/libsvm)
gcc -O2 -Wall -Wextra scripts/dlopen_probe.c -ldl -lm -o target/release/dlopen_probe
./target/release/dlopen_probe ./target/release/libvmaf.so.3

# Run corpus and generate HTML report with CAMBI banding heatmap
cargo run --release --bin vmafrs-diff-test -- --threads 4 --out target/diff \
  --model /path/to/vmaf_v0.6.1.json \
  --model /path/to/vmaf_v0.6.1neg.json \
  --model /path/to/vmaf_4k_v0.6.1.json
```

## Parity vs Netflix `libvmaf` v3.0.0 (C Reference)

Verified on the deterministic 8-bit and 10-bit synthetic corpus (`128×72×4` frames):

| Case | PSNR Δ | Motion2 Δ | VIF0 Δ | ADM2 (C / Rust / Δ) | `vmaf_v0.6.1` (C / Rust / Δ) | `vmaf_v0.6.1neg` (C / Rust / Δ) | `vmaf_4k_v0.6.1` (C / Rust / Δ) |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| Gradient (`dist=0`) | `0.000` | `0.0000` | `0.0000` | `0.9996` / `1.0000` (`+0.0004`) | `99.34` / `99.36` (`+0.02`) | `99.33` / `99.36` (`+0.03`) | `100.00` / `100.00` (**`0.00`**) |
| Texture (`dist=0`) | `0.000` | `0.0000` | `0.0000` | `1.0000` / `1.0000` (**`0.0000`**) | `99.36` / `99.36` (**`0.00`**) | `99.36` / `99.36` (**`0.00`**) | `100.00` / `100.00` (**`0.00`**) |
| Texture (`dist=4`) | `0.000` | `0.0000` | `0.0000` | `0.9835` / `0.9835` (**`0.0000`**) | `98.08` / `98.07` (**`-0.01`**) | `97.85` / `97.86` (**`+0.01`**) | `98.95` / `98.95` (**`0.00`**) |
| Motion (`dist=6`) | `0.000` | `0.0000` | `0.0000` | `0.9829` / `0.9829` (**`0.0000`**) | `98.54` / `98.53` (**`-0.01`**) | `98.29` / `98.29` (**`0.00`**) | `99.33` / `99.33` (**`0.00`**) |

`readelf -d target/release/libvmaf.so.3` reports `SONAME [libvmaf.so.3]` and only standard OS runtime libraries (`libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, `ld-linux-x86-64.so.2`).

Verified end-to-end as a drop-in replacement inside FFmpeg `n6.1.1` (`--enable-libvmaf`, `testsrc 128×72` 4 frames, `vmaf_v0.6.1.json`):

- C `libvmaf.so.3`: `VMAF score: 98.394947`
- `LD_PRELOAD=./target/release/libvmaf.so.3`: `VMAF score: 98.391188` (**`Δ = 0.003759`**)

## Real GPU Benchmarks (Vulkan Tesla T4)

Measured via `./scripts/colab_t4_verify.sh` on a real NVIDIA Tesla T4 (driver `580.82.07`, `wgpu 29.0.4`):

| Workload | CPU | GPU | Speedup vs CPU | Parity |
| --- | ---: | ---: | ---: | --- |
| **4K 8-bit PSNR** (resident) | `16.24 ms` | **`1.15 ms`** *(upload: `8.86 ms`)* | **`14.1×`** | `delta = 0.00000000` |
| **4K 8-bit Motion Blur 5-tap** (resident) | `74.98 ms` | **`2.26 ms`** | **`33.2×`** | `max_diff = 0` (bit-exact) |
| **1080p 8-bit VIF scale 0** | `1170.41 ms` | **`22.09 ms`** | **`53.0×`** | `delta = 0.000001` |
| **1080p 8-bit ADM scale 0** (DWT2 + CSF + `adm_cm`) | `92.10 ms` | **`5.41 ms`** | **`17.0×`** | `delta = 0.000000` |
| **720p CAMBI heatmap** | — | **`2.87 ms`** | — | `921,600` px |

## License

Dual-licensed under [MIT](https://opensource.org/licenses/MIT) or [Apache-2.0](https://opensource.org/licenses/Apache-2.0).
