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
short_description: In-browser neural-to-voice WASM: Micro & Clinical ECoG
---

# NeuroFlow-Voice (`v5` · `v5.1 Clinical iEEG` · `v6–v7`) — Zero-Cost Multi-Modality Live Browser WASM Space

Interactive, zero-cold-start, **`$0.00` permanent server cost** live inference demo for **[NeuroFlow-Voice](https://github.com/INNVATION1/NeuroFlow-Voice)** powered by **ONNX Runtime Web (WASM SIMD)** loading quantized `Q8` ONNX graphs directly from **[`TYTYZhu/NeuroFlow-Voice-v5`](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5)** and **[`TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG`](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG)**.

## What Runs Live in Your Browser (`100%` Client-Side WASM SIMD)

1. **🧠 3-Modality Live Cortical Switcher (`Utah Microelectrode` + `Clinical ALS ECoG` + `High-Density vSMC ECoG`)**:
   - **Utah Microelectrode (`T15` `256-ch` Spikes + SBP — `9.98%` Whisper WER)**: Decodes real held-out `T15` intracortical motor-cortex test trials through our Stage 3B causal neural frontend (`fe_pre50_q8` + `fe_patch12_q8` + `fe_post50_q8`) → `FrameSyncSAPPIStream` → `DysarthricRefractoryPacer` → `1-Step / 2-Step MeanFlow` → `StreamingVocos` (`24 kHz`).
   - **Clinical ALS ECoG (`Angrick 2025` CortiCom `128-ch` `4 mm` — `UBM-Distilled v5.1`)**: Streams held-out `50-word` ALS chronic subdural ECoG test trials (`378D` causal High-Gamma + LMP @ `50 Hz`) through the `0.0 ms` lookahead `CausalDistilledIEEGStudent` Q8 ONNX (`13.87 MB`, `2.74 ms` 1-core CPU P50, distilled offline from Meta `Universal Brain` on `train` ONLY) into the shared `v5` `160-speaker` `2-Step MeanFlow` voice stack.
   - **High-Density vSMC ECoG (`UCSF Bouchard` `EC2` `256-ch` `4 mm` — `UBM-Distilled v5.1`)**: Streams held-out `57`-class English consonant-vowel (`CV`) syllable trials (`765D` causal multi-band @ `50 Hz`) with live **`C→V` articulatory transition boundary localization (`ms` MAE)** and live **`From-Scratch` vs. `UBM-Distilled v5.1`** AB toggling.
2. **🌐 Interactive 50 FPS 3D MNI Cortical Electrode Heatmap Canvas**:
   - Projects actual 3D MNI `(x, y, z)` millimeter electrode coordinates onto a rotatable left-hemisphere lateral sensorimotor cortex (`vSMC / Central Sulcus / Sylvian Fissure`) silhouette.
   - Drag to rotate in 3D, hover any contact for channel ID + MNI `(x, y, z) mm` + live High-Gamma (`70–150 Hz`) z-score, and scrub the synchronized `20 ms` (`50 Hz`) timeline cursor & `C→V` transition markers during inference or audio playback.
3. **🔬 Traceable Scientific Iteration & Cumulative Ablation Audit Drawer**:
   - Inspects `v51_web_manifest.json` (`Stage M1` cumulative rungs `A0 → A1 → A2 → A3`, `Stage M2B` `4 mm / 8 mm / 12 mm` physical electrode pitch scaling law, `Stage M2A` `15`-brain `3D-MNI` cross-subject transfer `B0 → B1 → B2`, and `Stage M3` `FP32 → INT8 Q8` WASM parity & `0.000000` future-shock leak gate), with graceful embedded `v1` baseline fallback whenever a new `onnx_web/` bundle upload is in progress.
4. **🎙️ Live 160-Speaker `2-Step MeanFlow` Studio (Custom Text → 24 kHz Voice)**:
   - Synthesize any English sentence in any of **160 real `LibriTTS-R` voices** (`noise_scale ≥ 0.15`) directly in your browser.

## Related Links
- **Open Weights**: [`TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG`](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG) · [`TYTYZhu/NeuroFlow-Voice-v5`](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5) · [`TYTYZhu/NeuroFlow-Voice-v6-v7`](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v6-v7)
- **Full Audio Showcase Pages**: [innvation1.github.io/NeuroFlow-Voice](https://innvation1.github.io/NeuroFlow-Voice/#v5-ubm-ieeg-demo)
- **Source Code & Whitepapers**: [10 v5.1 Technical Whitepaper](https://github.com/INNVATION1/NeuroFlow-Voice/blob/main/10_V5_1_TimeDecoupled_MultiCohort_iEEG_Report.md) · [INNVATION1/NeuroFlow-Voice](https://github.com/INNVATION1/NeuroFlow-Voice) · [INNVATION1/BCI-Research](https://github.com/INNVATION1/BCI-Research)
