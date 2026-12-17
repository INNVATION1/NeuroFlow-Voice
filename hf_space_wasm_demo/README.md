---
title: NeuroFlow-Voice Live Demo (v5 · v5.1 Clinical iEEG · v6–v7)
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
models:
  - TYTYZhu/NeuroFlow-Voice-v5
  - TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG
  - TYTYZhu/NeuroFlow-Voice-v6-v7
short_description: "In-browser neural-to-voice WASM: Micro & Clinical ECoG"
---

# NeuroFlow-Voice (`v5` · `v5.1 Clinical iEEG` · `v6–v7`) — Zero-Cost Multi-Modality Live Browser WASM Space

Interactive, zero-cold-start, **`$0.00` permanent server cost** live inference demo for **[NeuroFlow-Voice](https://github.com/INNVATION1/NeuroFlow-Voice)** powered by **ONNX Runtime Web (WASM SIMD)** loading quantized `Q8` ONNX graphs directly from **[`TYTYZhu/NeuroFlow-Voice-v5`](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5)** and **[`TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG`](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG)**.

## What Runs Live in Your Browser (`100%` Client-Side WASM SIMD)

1. **🧠 3-Modality Live Cortical Switcher (`Utah Microelectrode` + `Clinical ALS ECoG` + `High-Density vSMC ECoG`)**:
   - **Utah Microelectrode (`T15` `256-ch` Spikes + SBP — `9.98%` Whisper WER)**: Decodes real held-out `T15` intracortical motor-cortex test trials through our Stage 3B causal neural frontend (`fe_pre50_q8` + `fe_patch12_q8` + `fe_post50_q8`) → `FrameSyncSAPPIStream` → `DysarthricRefractoryPacer` → `1-Step / 2-Step MeanFlow` → `StreamingVocos` (`24 kHz`).
   - **Clinical ALS ECoG (`Angrick 2025` CortiCom `128-ch` `4 mm` — `UBM-Distilled v5.1.1`)**: Streams held-out `50-word` ALS chronic subdural ECoG test trials (`378D` causal High-Gamma + LMP @ `50 Hz`, 126 zero-row-wrap 2D local bipolar pairs) through the `0.0 ms` lookahead `CausalDistilledIEEGStudent` Q8 ONNX (`13.87 MiB` / `14.54 MB`, `4.60 ms` Colab Xeon / `0.66 ms` Apple Silicon single-core native C++ ONNX Runtime CPU P50 for the student step only, `val`-calibrated `|ΔCalPER| = 0.12 pp`, distilled offline from Meta `Universal Brain` on `train` ONLY) into the shared `v5` `160-speaker` `2-Step MeanFlow` voice stack.
   - **High-Density vSMC ECoG (`UCSF Bouchard` `EC2` `256-ch` `4 mm` — `UBM-Distilled v5.1.1`)**: Streams held-out `57`-class English consonant-vowel (`CV`) syllable trials (`765D` causal multi-band @ `50 Hz`, 255 zero-row-wrap 2D local bipolar pairs, `13.91 MiB` / `14.59 MB` Q8, `|ΔRawPER| = |ΔCalPER| = 0.13 pp`, `|ΔWER| = 0.00 pp`) with live **`C→V` articulatory transition boundary localization (`ms` MAE)** and live **`From-Scratch` vs. `UBM-Distilled v5.1.1`** AB toggling.
2. **🌐 Interactive 50 FPS 3D Cortical Grid / Stereotactic Heatmap (Template & AC-PC mm)**:
   - Renders each modality in its honest anatomical coordinate frame (rather than claiming a single unified MNI152 space across cohorts):
     - **CortiCom ALS `128-ch` ECoG**: `Canonical Left-vSMC Planar 2x8x8 Grid Template (mm, 4 mm 2D local bipolar)` (`coordinate_space: "planar_2x8x8_cortical_template_mm"`, 56 horizontal + 7 vertical col-0 pairs per 8×8 grid = 126 pairs, zero cross-row wraps).
     - **UCSF Bouchard `256-ch` ECoG**: `NWB Cortical Surface / Planar 16x16 vSMC Grid (mm, 4 mm 2D local bipolar)` (`coordinate_space: "nwb_cortical_or_planar_16x16_template_mm"`, 240 horizontal + 15 vertical col-0 pairs = 255 pairs, zero cross-row wraps).
     - **Dutch-iBIDS `3D-sEEG`** (evaluated in Stage M2A): `Subject-Native AC-PC Stereotactic Coordinates (mm)` (`coordinate_space: "subject_native_acpc_mm"`).
   - Drag to rotate in 3D, hover any contact for 2D bipolar channel ID + coordinate `(x, y, z) mm` + live High-Gamma (`70–150 Hz`) z-score, and scrub the synchronized `20 ms` (`50 Hz`) timeline cursor & `C→V` transition markers during inference or audio playback.
3. **🔬 Traceable Scientific Iteration & Cumulative Ablation Audit Drawer (`v5.1` & `v5.1.1` Plan B)**:
   - Inspects `v51_web_manifest.json` (`Stage M1` cumulative rungs `A0 → A1 → A2 → A3`, `Stage M2B` `4 mm / 8 mm / 12 mm` physical electrode pitch scaling law, `Stage M2A` `15`-brain cross-subject transfer across template & subject-native AC-PC mm `B0 → B1 → B2`, and `Stage M3` `FP32 → INT8 Q8` parity & `0.000000` future-shock leak gate), with 100% backward compatibility for `v5.1.0` single-seed manifests and automatic rendering of `v5.1.1` Plan B `5-seed (mean ± std)`, attribution controls (`gru_ctc_2layer_scratch`, `from_scratch_plus_mel_viterbi`, `A0_plus_mel_viterbi_no_a1`), `blank_calibrated_per`, `blind_cv_boundary_mae_ms`, `top1_sequence_collapse_rate`, `bootstrap_ci95`, and `paired_permutation_p_value` rows when present (plus graceful embedded `v1` baseline fallback).
4. **🎙️ Live 160-Speaker `2-Step MeanFlow` Studio (Custom Text → 24 kHz Voice)**:
   - Synthesize any English sentence in any of **160 real `LibriTTS-R` voices** (`noise_scale ≥ 0.15`) directly in your browser.

## Latency Semantics (`Native C++ CPU ONNX` vs. `Live Browser WASM SIMD`)
- **`4.59–5.71 ms` (Colab 2-vCPU Xeon) / `0.66–0.70 ms` (Apple Silicon) P50 (Native C++ CPU ONNX Runtime, Student-Only)**: Measured on single-core native C++ ONNX Runtime (`ort_threads=1`) executing the `INT8 Q8` `CausalDistilledIEEGStudent` step alone on pre-extracted `50 Hz` causal multi-band features.
- **Live Browser WASM SIMD Telemetry**: Measured live in your browser's single-thread WASM SIMD sandbox across the **full client-side end-to-end step** (causal neural student + `2-Step MeanFlow` acoustic generator + `StreamingVocos` OLA vocoder wall-clock step time on your device).

## Related Links
- **Open Weights**: [`TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG`](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG) · [`TYTYZhu/NeuroFlow-Voice-v5`](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5) · [`TYTYZhu/NeuroFlow-Voice-v6-v7`](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v6-v7)
- **Full Audio Showcase Pages**: [innvation1.github.io/NeuroFlow-Voice](https://innvation1.github.io/NeuroFlow-Voice/#v5-ubm-ieeg-demo)
- **Source Code & Whitepapers**: [10 v5.1 Technical Whitepaper](https://github.com/INNVATION1/NeuroFlow-Voice/blob/main/10_V5_1_TimeDecoupled_MultiCohort_iEEG_Report.md) · [INNVATION1/NeuroFlow-Voice](https://github.com/INNVATION1/NeuroFlow-Voice) · [INNVATION1/BCI-Research](https://github.com/INNVATION1/BCI-Research)
