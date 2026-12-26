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

| Case | PSNR Δ | Motion2 Δ | VIF0 Δ | ADM2 (C / Rust / Δ) | `vmaf_v0.6.1` (C / Rust / Δ) | `vmaf_4k_v0.6.1` (C / Rust / Δ) |
| --- | ---: | ---: | ---: | --- | --- | --- |
| Gradient (`dist=0`) | `0.000` | `0.0000` | `0.0000` | `0.9996` / `1.0000` (`+0.0004`) | `99.34` / `99.36` (`+0.02`) | `100.00` / `100.00` (`0.00`) |
| Texture (`dist=0`) | `0.000` | `0.0000` | `0.0000` | `1.0000` / `1.0000` (`0.0000`) | `99.36` / `99.36` (`0.00`) | `100.00` / `100.00` (`0.00`) |
| Texture (`dist=4`) | `0.000` | `0.0000` | `0.0000` | `0.9835` / `0.9844` (`+0.0009`) | `98.08` / `98.24` (`+0.16`) | `98.95` / `99.09` (`+0.14`) |
| Motion (`dist=6`) | `0.000` | `0.0000` | `0.0000` | `0.9829` / `0.9843` (`+0.0014`) | `98.54` / `98.70` (`+0.16`) | `99.33` / `99.47` (`+0.14`) |

`readelf -d target/release/libvmaf.so.3` reports `SONAME [libvmaf.so.3]` and only standard OS runtime libraries (`libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, `ld-linux-x86-64.so.2`).

## Real GPU Benchmarks (Vulkan Tesla T4)

Measured via `./scripts/colab_t4_verify.sh` on a real NVIDIA Tesla T4 (driver `580.82.07`, `wgpu 29.0.4`):

| Workload (4K `3840×2160` 8-bit) | CPU | GPU (upload) | GPU (resident) | Speedup vs CPU | Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| **PSNR** | `13.37 ms` | `8.69 ms` (`1.5×`) | **`1.02 ms`** | **`13.1×`** | `delta = 0.00000000` |
| **Motion Blur 5-tap separable** | `82.83 ms` | — | **`2.10 ms`** | **`39.5×`** | `max_diff = 0` (bit-exact) |

## License

Dual-licensed under [MIT](https://opensource.org/licenses/MIT) or [Apache-2.0](https://opensource.org/licenses/Apache-2.0).
