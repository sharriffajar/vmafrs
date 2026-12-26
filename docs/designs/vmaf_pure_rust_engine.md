# Pure-Rust VMAF Video Quality Engine (v1.0 Architecture & Roadmap)

*   **Author:** Project Author
*   **Status:** Proposed (v1.0 Blueprint)
*   **Date:** 2026-12-26

--------------------------------------------------------------------------------

## Overview

Dokumen ini menetapkan arsitektur, kontrak API, batas ruang lingkup (*scope*), dan rencana implementasi untuk membangun engine evaluasi kualitas video **VMAF (*Video Multimethod Assessment Fusion*)** **pure Rust** (**`vmafrs`**) sebagai target pengganti *drop-in* **`libvmaf.so.3`** (Netflix `libvmaf` v3.x) yang dapat dimuat melalui `LD_PRELOAD` pada FFmpeg (`-lavfi libvmaf`), dipanggil langsung dari aplikasi Rust (`vmafrs` / `vmafrs-core`), diakselerasi di GPU melalui **`vmafrs-gpu` (`wgpu`)**, dan dijalankan di browser melalui **`vmafrs-web` (WASM + WebGPU)**.

Dalam dokumen ini, *pure Rust* berarti artefak rilis `libvmaf.so.3` tidak melakukan *link* (`DT_NEEDED` maupun statis) atau `dlopen` terhadap implementasi C/C++ `libvmaf`, `libsvm`, maupun library pemrosesan citra C eksternal; hanya runtime OS standar (`libc`, `libm`, `libgcc_s`, `libpthread`, `libdl` bila diperlukan Rust `std`) dan blok `unsafe` yang terisolasi ketat pada lapisan C ABI (`vmafrs-capi`) yang diizinkan.

Mengikuti pola eksekusi teruji dari `subrs`, rancangan ini memakai **vertical slice** sejak Fase 0 (oracle differential test melawan `libvmaf` C asli dibangun lebih dulu sebelum seluruh fitur kompleks), batas `#![forbid(unsafe_code)]` pada crate inti & GPU, pemisahan total `vmafrs-gpu` dari dependency graph `vmafrs-capi`, dan target paritas numerik objektif per-fitur serta per-frame.

## The Problem

1. **Monopoli C/C++ dan Risiko Memory Safety di Pipeline Media:** Netflix `libvmaf` adalah standar industri global untuk mengukur kualitas kompresi video (dipakai FFmpeg, transcoder cloud, CDN, dan riset codec), tetapi diimplementasikan dalam C/C++ dengan pointer aritmetika manual, buffer stride raw, parser JSON/model custom, dan rakitan intrinsik x86/ARM. Di ekosistem Rust, belum ada implementasi pure-Rust setara produksi maupun drop-in ABI `libvmaf.so.3` (nama `vmafrs`, `vmafrs-core`, `vmafrs-capi`, `vmafrs-gpu` masih kosong di crates.io).
2. **Bottleneck CPU pada Evaluasi 4K / High-Bit-Depth:** Menghitung VMAF + CAMBI pada video 4K 10-bit 60fps sangat berat di CPU (`integer_vif` 4-skala + `integer_adm` 4-skala DWT2 + `cambi` multi-skala). Jalur GPU resmi `libvmaf` terikat pada CUDA (eksklusif NVIDIA); belum ada akselerasi GPU lintas-vendor (Vulkan/Metal/DX12/WebGPU) berbasis `wgpu`.
3. **Kurangnya Visualisasi Interaktif Client-Side:** Engineer video sering harus menjalankan FFmpeg CLI untuk mengetahui *skor* VMAF, tanpa peta spasial (*heatmap*) di area frame mana kualitas jatuh (blur VIF, artefak ADM, atau *color banding* CAMBI).

## Goals

*   **G1 — Nol Dependensi C/C++ Eksternal:** Artefak rilis `libvmaf.so.3` (di-stage dari `libvmafrs_capi.so`) tidak menautkan maupun memuat `libvmaf` hulu, `libstdc++`, atau library pemrosesan gambar C. Diverifikasi lewat `readelf -d`, `nm`, dan probe C `dlopen` yang memeriksa `/proc/self/maps`.
*   **G2 — Kompatibilitas ABI Subset `libvmaf.so.3` untuk FFmpeg (`vf_libvmaf`):** `vmafrs-capi` mengekspos simbol dan layout `#[repr(C)]` sesuai header `include/libvmaf/*.h` (`libvmaf` v3.0.0) sebagaimana tercatat di [abi_symbols_lock.txt](../abi_symbols_lock.txt), diverifikasi lewat uji `abi_layout` dan smoke test `LD_PRELOAD` pada FFmpeg.
*   **G3 — Paritas Numerik Ketat Terhadap `libvmaf` C v3.0.0:** Diverifikasi melalui harness dev-only `vmafrs-diff-test` pada corpus deterministik 8-bit dan 10-bit (`4:2:0`, `4:2:2`, `4:4:4`, dari `320×240` sampai `3840×2160`):
    *   Fitur individual (`motion`, `motion2`, `vif_scale0..3`, `adm2`, `adm_scale0..3`, `psnr_y`, `ssim`, `ms_ssim`, `cambi`): `|delta| <= 1e-4` (atau `<= 1e-3` untuk fitur ber-scale nonlinear ekstrem).
    *   Skor gabungan VMAF (`vmaf_v0.6.1`, `vmaf_v0.6.1neg`, `vmaf_4k_v0.6.1`, termasuk bootstrap model collection): `|delta_vmaf| <= 0.01` per frame dan pada nilai pooled (`mean`, `harmonic_mean`, `min`, `max`).
*   **G4 — Memory Safety & Ketahanan Input:** `vmafrs-core`, `vmafrs-gpu`, `vmafrs-web`, dan facade `vmafrs` memasang `#![forbid(unsafe_code)]`; seluruh `unsafe` terisolasi pada `vmafrs-capi`. Input rusak (JSON model korup, dimensi `0` / ganjil / `> 16384`, stride `< width * bpc`, mismatch `VmafPixelFormat` antara ref dan dist, urutan panggilan C ABI tidak valid) mengembalikan kode error `VMAF` yang tepat tanpa panic melewati batas FFI atau OOM.
*   **G5 — Akselerasi GPU Lintas-Vendor (`vmafrs-gpu`):** Crate opsional berbasis `wgpu` (terpisah total dari `vmafrs-capi`) dengan target paritas `|delta_vmaf| <= 0.02` terhadap referensi CPU dan percepatan **>= 10× dibanding CPU single-thread pada 4K** (diverifikasi di Vulkan Tesla T4).
*   **G6 — Demo Browser Interaktif (`vmafrs-web`):** Kompilasi `vmafrs-core` + `vmafrs-gpu` ke `wasm32-unknown-unknown` + WebGPU untuk membandingkan 2 video/frame langsung di browser lengkap dengan heatmap spasial CAMBI/ADM/VIF.

## Non-Goals

Item berikut berada di luar cakupan v1.0 dan ditunda ke v1.1+:

*   **Pelatihan model SVM / VMAF (`vmafossexec` training / `run_vmaf_training`):** v1.0 fokus pada inferensi model, ekstraksi fitur, dan scoring.
*   **Decode/demux kontainer video di dalam `vmafrs-core`:** Input `vmafrs-core` adalah frame mentah (plane Y/U/V 8/10/12-bit seperti `VmafPicture`); decoding `.mp4`/`.mkv` ditangani konsumen (FFmpeg, player, atau WebCodecs/`<video>` di browser).
*   **Intrinsik SIMD manual (AVX2 / AVX-512 / NEON) sebagai syarat v1.0:** Jalur CPU v1.0 mengutamakan kode `#![forbid(unsafe_code)]` yang ramah auto-vectorization + paralelisme multi-thread, baru mempertimbangkan SIMD eksplisit setelah profiling.
*   **CUDA-only interop:** Jalur GPU menggunakan `wgpu` portabel agar berjalan di Vulkan, Metal, DX12, dan WebGPU.
*   **Backward-compatibility ABI `libvmaf` v1.x / `compute_vmaf()` legacy:** Target ABI adalah `libvmaf` v2/v3 modern (`libvmaf.so.3` dengan `VmafContext` dan `VmafPicture`).

## Critical User Journeys (CUJs)

### CUJ 1: Evaluasi Kualitas Video via FFmpeg `LD_PRELOAD`

*   **Given**: Video referensi `ref.mp4`, video hasil encode `dist.mp4`, dan `target/release/libvmaf.so.3` yang di-stage lewat `scripts/stage_libvmaf.sh`.
*   **When**: Pengguna menjalankan `LD_PRELOAD=./target/release/libvmaf.so.3 ffmpeg -i dist.mp4 -i ref.mp4 -lavfi libvmaf="log_fmt=json:log_path=out.json" -f null -`.
*   **Then**: FFmpeg memuat `libvmaf.so.3` tanpa error simbol/ABI, memproses seluruh frame, menulis `out.json` dengan skor VMAF yang cocok `<= 0.01` terhadap `libvmaf` C asli, dan probe `dlopen` memastikan tidak ada library `libvmaf` C hulu di `/proc/self/maps`.

### CUJ 2: Penggunaan Sebagai Library Pure-Rust (`vmafrs`)

*   **Given**: Aplikasi transcoder atau encoder Rust yang menambahkan `vmafrs = "0.1"` (atau `features = ["gpu"]`).
*   **When**: Aplikasi menyalurkan pasangan frame plane Y 8/10-bit ke `VmafContext::push_frame(ref_pic, dist_pic, idx)` lalu memanggil `score_pooled(...)`.
*   **Then**: Engine menghitung skor VMAF (model `v0.6.1`, `v0.6.1neg`, atau `4k_v0.6.1` yang tertanam opsional atau dimuat dari JSON) secara thread-safe tanpa dependensi C/C++ build-time.

### CUJ 3: Pengujian Regresi Numerik Otomatis (`vmafrs-diff-test`)

*   **Given**: Lingkungan Linux dev-only dengan `libvmaf` v3.0.0 referensi dan corpus fixture deterministik (8-bit & 10-bit, 360p–4K).
*   **When**: Pengembang menjalankan `./target/release/vmafrs-diff-test --out target/diff/`.
*   **Then**: Harness membandingkan setiap skor fitur & VMAF frame-per-frame melawan `libvmaf` C asli, menulis `report.json` + `report.html` interaktif (termasuk delta maksimum dan heatmap spasial untuk kasus gagal), dan keluar non-zero jika ada metrik melewati ambang G3.

### CUJ 4: Analisis Kualitas & Banding Interaktif di Browser (`vmafrs-web`)

*   **Given**: Pengguna membuka `https://nvm.web.id/vmafrs/studio/` di browser desktop.
*   **When**: Pengguna memilih preset atau men-drop dua video/gambar (referensi vs hasil kompresi).
*   **Then**: Engine WASM + WebGPU menghitung skor VMAF/VIF/ADM/CAMBI secara client-side dan merender overlay heatmap area banding/artefak secara real-time di atas frame.

## Technical Plan (Architecture)

### 1. Istilah Domain Ringkas

*   **`VIF` (*Visual Information Fidelity*):** Mengukur rasio informasi mutual citra terdistorsi terhadap referensi pada 4 skala Gaussian pyramid (`scale 0..3`, filter 17/9/5/3-tap) dalam domain luminance (`Y`).
*   **`ADM` (*Additive Detail Metric* / DLM):** Memisahkan citra ke 4 skala transformasi wavelet diskrit (`DWT2`) untuk membedakan hilangnya detail (*detail loss*) dan penambahan artefak (*additive impairment*), dibobot dengan *Contrast Sensitivity Function* (CSF).
*   **`Motion` (`motion` & `motion2`):** Rata-rata selisih absolut (*SAD*) antara frame referensi yang telah di-blur 5-tap Gaussian terhadap frame sebelumnya (`t - 1`) dan sesudahnya (`t + 1`) untuk memodelkan *temporal masking*.
*   **`NEG` (*No Enhancement Gain*):** Varian model (`vmaf_v0.6.1neg`) yang membatasi penguatan kontras/sharpening buatan (`vif_enhn_gain_limit = 1.0`, `adm_enhn_gain_limit = 1.0`) agar sharpening tidak memanipulasi skor VMAF secara artifisial.
*   **`CAMBI` (*Contrast Aware Multiscale Banding Index*):** Detektor *color banding* / kontur kuantisasi multi-skala milik Netflix yang juga menghasilkan peta intensitas banding spasial.
*   **`VmafPicture`:** Struktur C ABI yang memegang pointer 3 plane (`Y`, `U`, `V`), `linesize[3]`, `w[3]`, `h[3]`, `pix_fmt` (`YUV400P`/`YUV420P`/`YUV422P`/`YUV444P`), dan `bpc` (`8`, `10`, `12`, `16`).

### 2. Arsitektur Workspace

Memisahkan isolasi `unsafe` (C ABI), dependensi `wgpu` (GPU), target `wasm32` (Web), dan referensi `libvmaf` C (dev-only) secara tegas:

```text
vmafrs/
├── Cargo.toml
├── deny.toml
├── docs/
│   ├── ROADMAP.md
│   ├── abi_symbols_lock.txt
│   └── designs/
│       ├── README.md
│       └── vmaf_pure_rust_engine.md
├── crates/
│   ├── vmafrs/            # Facade publik crates.io (#![forbid(unsafe_code)], feature "gpu")
│   ├── vmafrs-core/       # Engine pure Rust (#![forbid(unsafe_code)]):
│   │                      #   picture, motion, vif, adm, cambi, psnr, ssim,
│   │                      #   model (JSON + LibSVM RBF + NEG + bootstrap), pool, report
│   │   └── fuzz/          # cargo-fuzz targets (exclude workspace)
│   ├── vmafrs-capi/       # Drop-in libvmaf.so.3 C ABI (cdylib + rlib; unsafe terisolasi)
│   ├── vmafrs-gpu/        # Opsional wgpu compute pipeline & heatmap texture export (nol unsafe)
│   ├── vmafrs-diff-test/  # Dev-only CLI parity melawan libvmaf C asli + benchmark + report.html
│   └── vmafrs-web/        # Experimental WASM + WebGPU bindings (exclude workspace)
├── scripts/
│   ├── stage_libvmaf.sh
│   └── colab_t4_verify.sh
└── web/                   # Live Quality & Banding Studio (nvm.web.id/vmafrs/studio/)
```

### 3. Alur Data & Komponen `vmafrs-core`

```text
  (Ref Plane Y [8/10/12-bit], Dist Plane Y [8/10/12-bit], frame_idx)
                                │
                                ▼
  ┌───────────────────────────────────────────────────────────────┐
  │  Frame Validator & Buffer Pool (stride/bpc normalize, zero    │
  │  per-frame heap churn via ScratchPool)                        │
  └───────────────────────────────┬───────────────────────────────┘
                                  │
        ┌──────────────┬──────────┴──────────┬──────────────┐
        ▼              ▼                     ▼              ▼
  ┌───────────┐  ┌───────────┐         ┌───────────┐  ┌───────────┐
  │  Motion   │  │    VIF    │         │    ADM    │  │   CAMBI   │
  │ 5-tap blur│  │ 4-scale   │         │ 4-scale   │  │ Multiscale│
  │ prev/next │  │ Gaussian  │         │ DWT2+CSF  │  │  banding  │
  │    SAD    │  │  pyramid  │         │ +NEG clip │  │ +heatmap  │
  └─────┬─────┘  └─────┬─────┘         └─────┬─────┘  └─────┬─────┘
        │              │                     │              │
        └──────────────┴──────────┬──────────┴──────────────┘
                                  ▼
  ┌───────────────────────────────────────────────────────────────┐
  │  Feature Collector (per-frame atomic/ordered store)           │
  │  + Optional PSNR / SSIM / MS-SSIM / CIEDE2000                 │
  └───────────────────────────────┬───────────────────────────────┘
                                  ▼
  ┌───────────────────────────────────────────────────────────────┐
  │  Model Evaluator (JSON loader -> feature scaling -> LibSVM    │
  │  RBF kernel dot-product -> slope/intercept -> [0, 100] clamp) │
  │  + Bootstrap Model Collection (bagging mean/stddev/CI95)      │
  └───────────────────────────────┬───────────────────────────────┘
                                  ▼
  ┌───────────────────────────────────────────────────────────────┐
  │  Pooling & Output (Mean, HarmonicMean, Min, Max -> JSON/CSV/  │
  │  XML atau C ABI vmaf_score_at_index / vmaf_score_pooled)      │
  └───────────────────────────────────────────────────────────────┘
```

### 4. Detail Numerik & Jebakan Paritas `libvmaf` v3.x

Seperti "VSFilter quirks" pada `subrs`, kunci menembus `|delta_vmaf| <= 0.01` terhadap `libvmaf` v3.0.0 adalah mencocokkan detail implementasi **integer feature extractors** hulu:

1. **`integer_motion` memakai `min(sad_prev, sad_next)` untuk `motion2`:** Frame terakhir tidak punya `t + 1` (nilai `motion2` memakai `motion` saja), dan frame `0` memiliki `motion = 0.0`. Buffer pipeline wajib menyimpan minimal 1 frame lookahead (`prev_blur`, `curr_blur`, `next_blur`) dan mem-flush frame tertunda saat `vmaf_read_pictures(ctx, NULL, NULL, 0)` dipanggil.
2. **Boundary reflection pada konvolusi:** Filter Gaussian `integer_vif`, `integer_motion`, dan DWT2 `integer_adm` memakai **mirror/reflect padding** spesifik `libvmaf` (bukan zero-padding maupun edge-clamp!). Selisih padding pinggir di frame kecil langsung menggeser skor `> 0.05`.
3. **Fixed-point scaling 8-bit vs 10-bit/12-bit:** `integer_vif` dan `integer_adm` menormalisasi presisi bit (`bpc`) dengan shift bit & konstanta `sigma_nsq` (`2.0` pada domain `0..255`) yang presisi; pembulatan integer intermediate harus diikuti cermat agar parity tidak meleset di area datar (*flat regions*).
4. **Built-in Models & Lisensi:** Model resmi `vmaf_v0.6.1`, `vmaf_v0.6.1neg`, dan `vmaf_4k_v0.6.1` dirilis Netflix di bawah **BSD-2-Clause-Patent** (kompatibel dengan dual-license kode `MIT OR Apache-2.0` selama pemberitahuan lisensi model disertakan jelas, atau dapat dimuat eksternal via `vmaf_model_load_from_path` agar dependency/lisensi kode inti tetap bersih).
5. **Konvensi `vmaf_read_pictures` Flush:** Konsumen C seperti FFmpeg mengirim `(NULL, NULL, 0)` di akhir stream untuk memicu penyelesaian frame tertunda (`motion2` lookahead + worker threads). `vmafrs-capi` wajib menangani sinyal flush ini secara idempoten.

### 5. Arsitektur GPU (`vmafrs-gpu`, Opsional)

*   Tetap berada di luar dependency graph `vmafrs-capi` (`libvmaf.so.3` tidak pernah menarik `wgpu`).
*   Menggunakan **compute shader WGSL** (`var<workgroup>` tiled separable convolution + hierarchical parallel reduction) sehingga pass konvolusi 17-tap / 9-tap / 5-tap tidak mengulang texture fetch global dan berjalan di Vulkan, Metal, DX12, serta WebGPU browser.
*   Ekspor peta spasial (*ADM detail loss map*, *VIF map*, *CAMBI banding heatmap*) langsung sebagai `wgpu::Texture` untuk visualisasi zero-copy di player maupun `vmafrs-web`.

### 6. Non-Functional Requirements & Batas Keamanan

*   **Batas dimensi frame:** `width`, `height` dalam `[16, 16384]` (menolak alokasi berlebih atau integer overflow `w * h`).
*   **Batas ukuran model JSON:** maksimal `32 MiB`, batas jumlah support vector tervalidasi saat load.
*   **Batas antrean frame (`n_threads`):** bounded channel/queue untuk mencegah pertumbuhan RAM tak terbatas bila produsen lebih cepat dari worker.
*   **Determinisme:** hasil skor untuk `n_threads = 1` dan `n_threads = N` harus identik bit-for-bit (urutan reduksi spasial dan indeks frame tetap deterministik).
*   **Supply chain:** `cargo audit` dan `cargo deny check` bersih sejak Fase 0; nol `unsafe` di luar `vmafrs-capi`.

## Implementation Plan (Vertical Slices)

| Fase | Target Utama | Gate Keluar (Exit Criteria) |
| --- | --- | --- |
| **Fase 0** | Workspace, `abi_symbols_lock.txt`, `abi_layout`, `dlopen_probe`, corpus generator, vertical slice `PSNR` + `VmafContext`. | `cargo test` hijau, `abi_layout` lulus melawan `libvmaf` v3.0.0, `dlopen_probe` nol link C, `PSNR` `\|delta\| <= 1e-4`. |
| **Fase 1** | `integer_motion`, `integer_vif` (4 skala + NEG), `integer_adm` (4 skala DWT2 + CSF + NEG), JSON model + LibSVM RBF evaluator. | `vmaf_v0.6.1`, `vmaf_v0.6.1neg`, `vmaf_4k_v0.6.1` lulus `\|delta_vmaf\| <= 0.01` pada seluruh corpus 8-bit & 10-bit. |
| **Fase 2** | `CAMBI` (+ heatmap spasial), `SSIM`, `MS-SSIM`, `CIEDE2000`, `vmaf_write_output`, `stage_libvmaf.sh`, smoke test FFmpeg `LD_PRELOAD`, fuzzing. | `LD_PRELOAD=./target/release/libvmaf.so.3 ffmpeg ... -lavfi libvmaf` lulus identik; fuzzing berbatas 0 crash/OOM. |
| **Fase 3** | Multi-thread pipeline deterministik, optimasi CPU `ScratchPool`, `report.html` interaktif, benchmark 1080p/4K, rilis `v0.1.0`. | Benchmark 1080p/4K tercatat; `cargo audit` & `cargo deny` bersih; siap crates.io. |
| **GPU & Web** | `vmafrs-gpu` (`wgpu` compute VIF/ADM/Motion/CAMBI + T4 bench >= 10× CPU 4K) & `vmafrs-web` (`nvm.web.id/vmafrs/studio/`). | Parity GPU `\|delta_vmaf\| <= 0.02`; T4 4K >= 10× CPU; Web Studio live & terverifikasi. |

## Verification Strategy

1. **Differential Oracle (`vmafrs-diff-test`):** membandingkan setiap fitur dan skor model frame-by-frame melawan `libvmaf` C v3.0.0 referensi.
2. **ABI & Zero-C Proof:** `abi_layout` (layout struct/enum/offset `#[repr(C)]`), `readelf -d` (`SONAME libvmaf.so.3`), `nm` (bebas simbol C eksternal), dan `dlopen_probe.c` (`/proc/self/maps`).
3. **Real Consumer Smoke Test:** `LD_PRELOAD=./target/release/libvmaf.so.3 ffmpeg -i dist.mp4 -i ref.mp4 -lavfi libvmaf -f null -`.
4. **Property & Invariant Tests:** simetri/identitas (`ref == dist` → `VMAF >= 97+`, `PSNR = inf/clamp`, `SSIM = 1.0`, `Motion` invariansi, determinisme 1 vs N thread).
5. **Hardware GPU Parity:** eksekusi `scripts/colab_t4_verify.sh` pada Vulkan Tesla T4 nyata.
