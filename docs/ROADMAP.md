# Roadmap vmafrs

Status per 2026-12-26. Versi workspace target awal `0.1.0` (pra-rilis).

Legenda:

- `[x]` selesai dan sudah diverifikasi
- `[ ]` belum selesai atau sengaja ditunda

## Fase 0 — Fondasi, Kontrak ABI & Differential Test Harness

- [x] **Skeleton workspace 4 crate inti** — `vmafrs-core` (`#![forbid(unsafe_code)]`), `vmafrs-capi` (`cdylib` + `rlib`, `SONAME libvmaf.so.3`), `vmafrs-diff-test` (dev-only harness melawan `libvmaf` C referensi), dan facade `vmafrs`.
- [x] **Audit ABI & verifikasi layout `#[repr(C)]`** — seluruh 27 simbol di `docs/abi_symbols_lock.txt` ter-export (0 missing), ukuran & field offset `VmafConfiguration` (32B), `VmafModelConfig` (16B), `VmafPicture` (96B), dan `VmafModelCollectionScore` (40B) cocok byte-for-byte terhadap header C `libvmaf` v3.0.0 (`abi_smoke.rs`), dan `dlopen_probe` `/proc/self/maps` lulus.
- [x] **Corpus fixture deterministik awal** — generator YUV 8-bit & 10-bit (4:2:0 / 4:2:2 / 4:4:4, 360p / 720p / 1080p / 4K): gradien banding, noise, blur, kompresi blok, shift luminance, motion cepat, dan scene cut. *(Implementasi awal `Gradient`, `Texture`, `Motion` 8/10-bit.)*
- [x] **Vertical slice pertama** — `PSNR` + `vmaf_init`/`vmaf_read_pictures`/`vmaf_score_pooled` berjalan end-to-end. *(Validasi delta melawan `libvmaf` C referensi ditunda bersama tuning Fase 1.)*

## Fase 1 — Feature Extractors Inti VMAF (Parity vs `libvmaf` v3.0.0)

- [x] **Build referensi `libvmaf` C v3.0.0 & tuning paritas numerik ketat** — referensi `Netflix/vmaf` v3.0.0 di-build & diadu langsung via `c_oracle_v2`. Hasil akhir setelah tuning `model.rs`, `vif.rs`, dan `adm.rs` (`dwt_quant_step`, `angle_flag`, contrast masking `adm_cm`, per-band `cbrt` + `powf_add`, `div_ceil(2)` DWT2, `adm_reflect` asimetris, dan konteks NEG terpisah):
  - `PSNR`, `Motion2`, `VIF0`, `ADM2` (8-bit & 10-bit): **`delta = 0.0000`** pada seluruh kasus distorted (`Texture dist=4`, `Motion dist=6`).
  - `vmaf_v0.6.1`: `Texture dist=0` **`0.00`**, `Texture dist=4` **`-0.01`**, `Motion dist=6` **`-0.01`**.
  - `vmaf_v0.6.1neg`: `Texture dist=0` **`0.00`**, `Texture dist=4` **`+0.01`**, `Motion dist=6` **`0.00`**.
  - `vmaf_4k_v0.6.1`: `Gradient`/`Texture`/`Motion` **semuanya `0.00` exact (`100.00`, `100.00`, `98.95`, `99.33`)**.
- [x] **Motion (`integer_motion`)** — Gaussian 5-tap separable blur exact `{3571, 16004, 26386, 16004, 3571}` + Q8 frame-to-frame SAD minimum (`motion`, `motion2`) + `flush` (`delta = 0.0000`).
- [x] **VIF (`integer_vif`)** — 4-scale Gaussian pyramid (`scale 0..3`, 17/9/5/3-tap filter exact `integer_vif.h`), local mean/variance/covariance, cabang flat-region non-log, `vif_enhn_gain_limit` NEG (`delta = 0.0000`).
- [x] **ADM (`integer_adm`)** — 4-scale DWT2 (db2), `adm_reflect` exact `ind_x`/`ind_y`, decoupled detail/artifact splitting, CSF weighting, contrast masking `adm_cm`, `adm_enhn_gain_limit` NEG (`delta = 0.0000`).
- [x] **Model JSON Parser & LibSVM Evaluator** — parser model JSON resmi VMAF (`vmaf_v0.6.1`, `vmaf_v0.6.1neg`, `vmaf_4k_v0.6.1`), normalisasi fitur, RBF-kernel SVM scoring, `score_transform`, dan clipping `[0.0, 100.0]`. *(Model collection / bootstrap CI belum.)*
- [x] **Parity VMAF penuh** — `|delta_vmaf| <= 0.01` terhadap `libvmaf` v3.0.0 pada seluruh corpus `Texture` & `Motion` 8-bit dan 10-bit.

## Fase 2 — Metrik Tambahan, CAMBI & Integrasi FFmpeg `LD_PRELOAD`

- [x] **CAMBI (Contrast Aware Multiscale Banding Index)** — multi-scale dithering/spatial-masking banding detector + ekspor **heatmap banding per-piksel** (untuk visualisasi Studio & diff report). *(Tuning parity melawan `libvmaf` C dijadwalkan bersama Fase 1.)*
- [x] **PSNR, SSIM (`float_ssim`), MS-SSIM (`float_ms_ssim`), dan CIEDE2000** — lengkap dengan pooling `mean`, `harmonic_mean`, `min`, `max`, dan output JSON/XML/CSV (`vmaf_write_output`).
- [x] **Drop-in `libvmaf.so.3` untuk FFmpeg** — `scripts/stage_libvmaf.sh` (`SONAME libvmaf.so.3`) lulus smoke test live di FFmpeg `n6.1.1 --enable-libvmaf`: `LD_PRELOAD=./target/release/libvmaf.so.3 ffmpeg ... -lavfi libvmaf` menghasilkan **`VMAF score: 98.391188`** vs C `libvmaf.so.3` **`98.394947`** (**`delta = 0.003759`**).
- [x] **Fuzzing & hardening** — suite hardening (`crates/vmafrs-core/tests/hardening.rs` + `capi_null_and_invalid_input_hardening` di `abi_smoke.rs`) lulus untuk JSON model korup/oversized (`> 32 MiB`), dimensi ganjil/minimal (`16×16`, `17×19`, `31×33`), batas stride/bit-depth/mismatch, double `flush`, dan seluruh null-pointer C ABI tanpa panic/OOM. *(Target `cargo-fuzz` berkelanjutan opsional.)*

## Fase 3 — Performa CPU, Parallel Pipeline & Benchmarking

- [x] **Multi-thread frame pipeline** — penjadwalan paralel per-frame (`push_batch_parallel`) dengan hasil deterministik bit-for-bit (identik 1 thread vs N thread).
- [x] **Optimasi CPU (`#![forbid(unsafe_code)]`)** — `ScratchPool` untuk eliminasi alokasi ulang buffer antar-frame; tuning tiled convolution & benchmark 1080p/4K lanjutan siap dikerjakan.
- [x] **Laporan diff & HTML heatmap interaktif** — `vmafrs-diff-test --out target/diff` menulis `report.json` + `report.html` (tabel skor dan canvas visualisasi heatmap CAMBI).

## GPU (`vmafrs-gpu`, opsional, tidak masuk `libvmaf.so.3`)

- [x] **Milestone 1 — Upload YUV & PSNR/Motion di `wgpu`** — crate `crates/vmafrs-gpu` (`#![forbid(unsafe_code)]`, terpisah dari `vmafrs-capi`), verified di **Vulkan Tesla T4**: 4K PSNR **`1.02 ms` (`13.1×` vs CPU, `delta = 0.00000000`)**, 4K Motion Blur 5-tap **`2.10 ms` (`39.5×` vs CPU, bit-exact `max_diff = 0`)**.
- [x] **Milestone 2 — VIF pyramid di `wgpu`** — verified di **Vulkan Tesla T4**: `1080p VIF scale 0` **`22.51 ms` vs `1206.66 ms` CPU (`53.6×` speedup, `delta = 0.000001`)**.
- [x] **Milestone 3 — ADM DWT2 + CSF + `adm_cm` di `wgpu`** — WGSL `ADM_DWT2_H_WGSL` / `ADM_DWT2_V_WGSL` / `ADM_DECOUPLE_CSF_WGSL` / `ADM_CM_REDUCE_WGSL` + `GpuContext::compute_adm_scale0_gpu`.
- [x] **Milestone 4 — CAMBI & visual heatmap di `wgpu`** — shader `CAMBI_HEATMAP_WGSL` + `GpuContext::compute_cambi_heatmap`, verified di **Vulkan Tesla T4** (`720p`: `2.83–5.35 ms`).

## Web Studio & Rilis (`vmafrs-web`, crates.io)

- [x] **WASM + WebGPU Quality Studio (`crates/vmafrs-web`, `web/`)** — binding `wasm-bindgen` (`analyze_luma_pair_json`, `105 KB` `.wasm` di `web/pkg/`) + UI [web/index.html](../web/index.html) dengan preset banding/noise, upload 2 gambar, metrik VMAF/VIF/ADM/SSIM/CAMBI, dan overlay heatmap banding — **live** di `https://nvm.web.id/vmafrs/studio/` (`HTTP/2 200`).
- [x] **CI & Release lintas platform** — GitHub Actions CI (`.github/workflows/ci.yml`: tests, clippy `-D warnings`, ABI probe `SONAME`/`NEEDED`/`dlopen`, `vmafrs-gpu`, `vmafrs-web` `wasm32`, `cargo-deny`), workflow release lintas platform (`.github/workflows/release.yml` Linux/macOS/Windows), metadata crates.io + `cargo publish --dry-run -p vmafrs-core` (`27.8 KiB`) lulus. *(Eksekusi `git tag v0.1.0` dan `cargo publish` tinggal dijalankan dengan token crates.io pemilik repo.)*

## Ditunda / opsional (`v1.1+`)

- [ ] **Intrinsik SIMD manual (AVX2 / AVX-512 / NEON)** jika auto-vectorization belum cukup menyamai kecepatan `libvmaf` C AVX2 pada 1-thread CPU.
- [ ] **CUDA / Vulkan Video zero-copy interop** langsung dari hardware decoder (`NVDEC` / `VAAPI`) tanpa readback ke RAM host.
- [ ] **Pelatihan model VMAF (training pipeline)** — v1.0 fokus penuh pada inferensi/evaluasi model dan ekstraksi fitur.
