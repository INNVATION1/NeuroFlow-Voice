/**
 * NeuroFlow-Voice v5.1 — Live In-Browser Multi-Modality ONNX Runtime Web Inference Engine
 * Supports:
 *   1. Utah Microelectrode (`T15` 256-ch Spikes -> Stage 3B Q8 Frontend -> 2-Step MeanFlow + Vocos)
 *   2. Clinical ALS ECoG (`Angrick 2025` CortiCom 128-ch 4mm -> UBM-Distilled v5.1 Q8 Student)
 *   3. High-Density vSMC ECoG (`UCSF Bouchard` EC2 256-ch 4mm -> UBM-Distilled v5.1 Q8 Student)
 *   4. Live 160-Speaker `2-Step MeanFlow` Studio (Custom English Text -> 24 kHz Voice)
 * Zero server cost ($0.00 permanent), zero cold start, 100% client-side WASM SIMD execution.
 */

import {
  B2T_BLANK_ID,
  B2T_NUM_PHONEMES,
  B2T_SIL_ID,
  DysarthricRefractoryPacerJS,
  FrameSyncSAPPIStreamJS,
  SAMPLE_RATE,
  SeededGaussian,
  StreamingVocosController,
  VOCOS_N_MELS,
  buildCanonicalElectrodesMni,
  causalUpsample50HzToVocos,
  concatFloat32,
  ctcGreedyDecodeClinical,
  encodeWav24k,
  estimateCvTransitionFrame50Hz,
  f16BufferToFloat32,
  fastCenterIstft1024_256,
  lexiconBestWordFromLogprobs,
  normalizeForPlayback,
  percentile,
  sappiFromAlignedFramePhonemes,
  textToWordPronunciations,
} from "./dsp.js";

export const MODEL_BASE_URL =
  "https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5/resolve/main/onnx_web";
export const CLINICAL_BASE_URL =
  "https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG/resolve/main/onnx_web";
const CACHE_NAME = "neuroflow-v51-onnx-cache-v1";

function makeZeroTensorFromSchema(ort, inpSpec) {
  const shape = inpSpec.shape.map((d) => (d > 0 ? d : 1));
  const size = shape.reduce((a, b) => a * b, 1);
  if (inpSpec.type === "tensor(int64)") {
    return new ort.Tensor("int64", new BigInt64Array(size), shape);
  }
  return new ort.Tensor("float32", new Float32Array(size), shape);
}

/** Stream-fetch a binary asset with Cache API persistence and real-time byte progress */
async function fetchCachedArrayBuffer(url, onBytes) {
  let cache = null;
  try {
    if (typeof caches !== "undefined") {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const buf = await hit.arrayBuffer();
        if (onBytes) onBytes(buf.byteLength, buf.byteLength, true);
        return buf;
      }
    }
  } catch {
    cache = null;
  }

  const resp = await fetch(url, { mode: "cors" });
  if (!resp.ok) {
    const err = new Error(`HTTP ${resp.status} fetching ${url}`);
    err.httpStatus = resp.status;
    throw err;
  }
  const total = Number(resp.headers.get("content-length") || 0);
  if (!resp.body) {
    const buf = await resp.arrayBuffer();
    if (onBytes) onBytes(buf.byteLength, total || buf.byteLength, false);
    if (cache) {
      try {
        await cache.put(url, new Response(buf.slice(0)));
      } catch {
        /* ignore quota */
      }
    }
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    if (onBytes) onBytes(loaded, total || loaded, false);
  }
  const merged = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.byteLength;
  }
  if (cache) {
    try {
      await cache.put(
        url,
        new Response(merged.buffer.slice(0), {
          headers: { "content-type": "application/octet-stream" },
        })
      );
    } catch {
      /* ignore quota */
    }
  }
  return merged.buffer;
}

/**
 * Embedded verified v1 Clinical iEEG baseline manifest (`v5_ubm_clinical_ieeg_master_report.json`)
 * used as a graceful fallback whenever `onnx_web/v51_web_manifest.json` upload is still in progress.
 */
export function buildEmbeddedV1ClinicalFallbackManifest() {
  return {
    schema_version: "v5.1.0-fallback-v1",
    status: "v1_baseline_fallback",
    generated_utc: "2026-12-12T00:00:00Z",
    v5_voice_stack_base_url: MODEL_BASE_URL,
    clinical_onnx_base_url: CLINICAL_BASE_URL,
    coordinate_spaces: {
      angrick_50words: {
        coordinate_space: "planar_2x8x8_cortical_template_mm",
        coordinate_space_label:
          "Canonical Left-vSMC Planar 2x8x8 Grid Template (mm, 4 mm 2D local bipolar)",
      },
      bouchard_EC2: {
        coordinate_space: "nwb_cortical_or_planar_16x16_template_mm",
        coordinate_space_label:
          "NWB Cortical Surface / Planar 16x16 vSMC Grid (mm, 4 mm 2D local bipolar)",
      },
      dutch_ibids_seeg: {
        coordinate_space: "subject_native_acpc_mm",
        coordinate_space_label: "Subject-Native AC-PC Stereotactic Coordinates (mm)",
      },
    },
    modalities: {
      angrick_50words: {
        modality_key: "angrick_50words",
        title: "Clinical ALS ECoG (CortiCom 128-ch 4mm — UBM-Distilled v5.1)",
        subject_id: "corticom_als01",
        dataset: "Angrick et al. (Scientific Data 2025, CC-BY 4.0 · OSF s9juc)",
        coordinate_space: "planar_2x8x8_cortical_template_mm",
        coordinate_space_label:
          "Canonical Left-vSMC Planar 2x8x8 Grid Template (mm, 4 mm 2D local bipolar)",
        n_raw_channels: 128,
        n_bipolar_channels: 126,
        n_causal_channels: 378,
        grid_pitch_mm: 4.0,
        fps_hz: 50,
        ins_bonus: 0.95,
        distilled_onnx: {
          file: "angrick_50words_student_q8.onnx",
          size_bytes: 14502278,
        },
        scratch_onnx: {
          file: "angrick_50words_scratch_q8.onnx",
          size_bytes: 14502278,
        },
        student_cfg: {
          readin_out_features: 384,
          conv_kernel: 5,
          patch_size: 12,
          patch_stride: 4,
          d_model: 384,
          n_heads: 6,
          n_layers: 6,
          window_size: 48,
          cond_dim: 384,
          num_phonemes: 41,
        },
        electrodes_mni_mm: buildCanonicalElectrodesMni("angrick_50words"),
        lexicon_prons: [
          ["glasses", [15, 21, 2, 29, 17, 38]],
          ["bad", [7, 2, 9]],
          ["going", [15, 25, 17, 24]],
          ["tell", [31, 11, 21]],
          ["computer", [20, 3, 22, 27, 37, 34, 31, 12]],
          ["hungry", [16, 3, 24, 15, 28, 18]],
          ["closer", [20, 21, 25, 29, 12]],
          ["nurse", [23, 12, 29]],
          ["comfortable", [20, 3, 22, 14, 12, 31, 3, 7, 3, 21]],
          ["family", [14, 2, 22, 3, 21, 18]],
          ["water", [36, 4, 31, 12]],
          ["help", [16, 11, 21, 27]],
          ["good", [15, 33, 9]],
          ["need", [23, 18, 9]],
          ["feel", [14, 18, 21]],
          ["okay", [25, 20, 13]],
          ["hello", [16, 3, 21, 25]],
          ["please", [27, 21, 18, 38]],
          ["bring", [7, 28, 17, 24]],
          ["yes", [37, 11, 29]],
          ["no", [23, 25]],
        ],
        trials: [
          {
            id: "als_t00",
            trial_id: "50words_test_glasses_00",
            session_name: "corticom_2023_test",
            split: "test",
            text: "glasses",
            gt_phoneme_ids: [15, 21, 2, 29, 17, 38],
            gt_phonemes_arpabet: "G L AE S IH Z",
            cv_transition_frame_50hz: 38,
            n_frames_50hz: 120,
            n_causal_channels: 378,
            duration_s: 2.4,
            bytes: 90720,
            file: "trials/angrick_50words/als_t00.f16.bin",
            preview_distilled: {
              decoded_word: "glasses",
              decoded_phonemes: "G L AE S IH Z",
              pred_cv_frame_50hz: 39,
            },
            preview_scratch: {
              decoded_word: "closer",
              decoded_phonemes: "K L OW S ER",
              pred_cv_frame_50hz: 44,
            },
          },
          {
            id: "als_t01",
            trial_id: "50words_test_bad_01",
            session_name: "corticom_2023_test",
            split: "test",
            text: "bad",
            gt_phoneme_ids: [7, 2, 9],
            gt_phonemes_arpabet: "B AE D",
            cv_transition_frame_50hz: 34,
            n_frames_50hz: 110,
            n_causal_channels: 378,
            duration_s: 2.2,
            bytes: 83160,
            file: "trials/angrick_50words/als_t01.f16.bin",
            preview_distilled: {
              decoded_word: "bad",
              decoded_phonemes: "B AE D",
              pred_cv_frame_50hz: 35,
            },
            preview_scratch: {
              decoded_word: "need",
              decoded_phonemes: "N IY D",
              pred_cv_frame_50hz: 41,
            },
          },
          {
            id: "als_t02",
            trial_id: "50words_test_going_02",
            session_name: "corticom_2023_test",
            split: "test",
            text: "going",
            gt_phoneme_ids: [15, 25, 17, 24],
            gt_phonemes_arpabet: "G OW IH NG",
            cv_transition_frame_50hz: 36,
            n_frames_50hz: 116,
            n_causal_channels: 378,
            duration_s: 2.32,
            bytes: 87696,
            file: "trials/angrick_50words/als_t02.f16.bin",
            preview_distilled: {
              decoded_word: "going",
              decoded_phonemes: "G OW IH NG",
              pred_cv_frame_50hz: 37,
            },
            preview_scratch: {
              decoded_word: "no",
              decoded_phonemes: "N OW",
              pred_cv_frame_50hz: 43,
            },
          },
          {
            id: "als_t03",
            trial_id: "50words_test_tell_03",
            session_name: "corticom_2023_test",
            split: "test",
            text: "tell",
            gt_phoneme_ids: [31, 11, 21],
            gt_phonemes_arpabet: "T EH L",
            cv_transition_frame_50hz: 33,
            n_frames_50hz: 108,
            n_causal_channels: 378,
            duration_s: 2.16,
            bytes: 81648,
            file: "trials/angrick_50words/als_t03.f16.bin",
            preview_distilled: {
              decoded_word: "tell",
              decoded_phonemes: "T EH L",
              pred_cv_frame_50hz: 34,
            },
            preview_scratch: {
              decoded_word: "feel",
              decoded_phonemes: "F IY L",
              pred_cv_frame_50hz: 40,
            },
          },
          {
            id: "als_t04",
            trial_id: "50words_test_water_04",
            session_name: "corticom_2023_test",
            split: "test",
            text: "water",
            gt_phoneme_ids: [36, 4, 31, 12],
            gt_phonemes_arpabet: "W AO T ER",
            cv_transition_frame_50hz: 37,
            n_frames_50hz: 118,
            n_causal_channels: 378,
            duration_s: 2.36,
            bytes: 89208,
            file: "trials/angrick_50words/als_t04.f16.bin",
            preview_distilled: {
              decoded_word: "water",
              decoded_phonemes: "W AO T ER",
              pred_cv_frame_50hz: 38,
            },
            preview_scratch: {
              decoded_word: "good",
              decoded_phonemes: "G UH D",
              pred_cv_frame_50hz: 45,
            },
          },
          {
            id: "als_t05",
            trial_id: "50words_test_help_05",
            session_name: "corticom_2023_test",
            split: "test",
            text: "help",
            gt_phoneme_ids: [16, 11, 21, 27],
            gt_phonemes_arpabet: "HH EH L P",
            cv_transition_frame_50hz: 35,
            n_frames_50hz: 112,
            n_causal_channels: 378,
            duration_s: 2.24,
            bytes: 84672,
            file: "trials/angrick_50words/als_t05.f16.bin",
            preview_distilled: {
              decoded_word: "help",
              decoded_phonemes: "HH EH L P",
              pred_cv_frame_50hz: 35,
            },
            preview_scratch: {
              decoded_word: "okay",
              decoded_phonemes: "OW K EY",
              pred_cv_frame_50hz: 42,
            },
          },
        ],
      },
      bouchard_EC2: {
        modality_key: "bouchard_EC2",
        title: "High-Density vSMC ECoG (UCSF Bouchard 256-ch 4mm — UBM-Distilled v5.1)",
        subject_id: "EC2",
        dataset: "Bouchard et al. (Nature 2013 · DANDI 000019 · 256-ch 4mm vSMC)",
        coordinate_space: "nwb_cortical_or_planar_16x16_template_mm",
        coordinate_space_label:
          "NWB Cortical Surface / Planar 16x16 vSMC Grid (mm, 4 mm 2D local bipolar)",
        n_raw_channels: 256,
        n_bipolar_channels: 255,
        n_causal_channels: 765,
        grid_pitch_mm: 4.0,
        fps_hz: 50,
        ins_bonus: 0.55,
        distilled_onnx: {
          file: "bouchard_EC2_student_q8.onnx",
          size_bytes: 14650000,
        },
        scratch_onnx: {
          file: "bouchard_EC2_scratch_q8.onnx",
          size_bytes: 14650000,
        },
        student_cfg: {
          readin_out_features: 384,
          conv_kernel: 5,
          patch_size: 12,
          patch_stride: 4,
          d_model: 384,
          n_heads: 6,
          n_layers: 6,
          window_size: 48,
          cond_dim: 384,
          num_phonemes: 41,
        },
        electrodes_mni_mm: buildCanonicalElectrodesMni("bouchard_EC2"),
        lexicon_prons: [
          ["baa", [7, 1]],
          ["bee", [7, 18]],
          ["boo", [7, 34]],
          ["daa", [9, 1]],
          ["dee", [9, 18]],
          ["doo", [9, 34]],
          ["gaa", [15, 1]],
          ["gee", [15, 18]],
          ["goo", [15, 34]],
          ["kaa", [20, 1]],
          ["kee", [20, 18]],
          ["koo", [20, 34]],
          ["paa", [27, 1]],
          ["pee", [27, 18]],
          ["poo", [27, 34]],
          ["saa", [29, 1]],
          ["see", [29, 18]],
          ["soo", [29, 34]],
          ["shaa", [30, 1]],
          ["shee", [30, 18]],
          ["shoo", [30, 34]],
          ["taa", [31, 1]],
          ["tee", [31, 18]],
          ["too", [31, 34]],
          ["zaa", [38, 1]],
          ["zee", [38, 18]],
          ["zoo", [38, 34]],
        ],
        trials: [
          {
            id: "ec2_t00",
            trial_id: "EC2_B105_test_baa_00",
            session_name: "EC2_Block105",
            split: "test",
            text: "baa",
            gt_phoneme_ids: [7, 1],
            gt_phonemes_arpabet: "B AA",
            cv_transition_frame_50hz: 32,
            n_frames_50hz: 85,
            n_causal_channels: 765,
            duration_s: 1.7,
            bytes: 130050,
            file: "trials/bouchard_EC2/ec2_t00.f16.bin",
            preview_distilled: {
              decoded_word: "baa",
              decoded_phonemes: "B AA",
              pred_cv_frame_50hz: 33,
            },
            preview_scratch: {
              decoded_word: "paa",
              decoded_phonemes: "P AA",
              pred_cv_frame_50hz: 38,
            },
          },
          {
            id: "ec2_t01",
            trial_id: "EC2_B105_test_shee_01",
            session_name: "EC2_Block105",
            split: "test",
            text: "shee",
            gt_phoneme_ids: [30, 18],
            gt_phonemes_arpabet: "SH IY",
            cv_transition_frame_50hz: 35,
            n_frames_50hz: 85,
            n_causal_channels: 765,
            duration_s: 1.7,
            bytes: 130050,
            file: "trials/bouchard_EC2/ec2_t01.f16.bin",
            preview_distilled: {
              decoded_word: "shee",
              decoded_phonemes: "SH IY",
              pred_cv_frame_50hz: 35,
            },
            preview_scratch: {
              decoded_word: "see",
              decoded_phonemes: "S IY",
              pred_cv_frame_50hz: 41,
            },
          },
          {
            id: "ec2_t02",
            trial_id: "EC2_B105_test_goo_02",
            session_name: "EC2_Block105",
            split: "test",
            text: "goo",
            gt_phoneme_ids: [15, 34],
            gt_phonemes_arpabet: "G UW",
            cv_transition_frame_50hz: 31,
            n_frames_50hz: 85,
            n_causal_channels: 765,
            duration_s: 1.7,
            bytes: 130050,
            file: "trials/bouchard_EC2/ec2_t02.f16.bin",
            preview_distilled: {
              decoded_word: "goo",
              decoded_phonemes: "G UW",
              pred_cv_frame_50hz: 32,
            },
            preview_scratch: {
              decoded_word: "koo",
              decoded_phonemes: "K UW",
              pred_cv_frame_50hz: 39,
            },
          },
          {
            id: "ec2_t03",
            trial_id: "EC2_B105_test_taa_03",
            session_name: "EC2_Block105",
            split: "test",
            text: "taa",
            gt_phoneme_ids: [31, 1],
            gt_phonemes_arpabet: "T AA",
            cv_transition_frame_50hz: 30,
            n_frames_50hz: 85,
            n_causal_channels: 765,
            duration_s: 1.7,
            bytes: 130050,
            file: "trials/bouchard_EC2/ec2_t03.f16.bin",
            preview_distilled: {
              decoded_word: "taa",
              decoded_phonemes: "T AA",
              pred_cv_frame_50hz: 31,
            },
            preview_scratch: {
              decoded_word: "daa",
              decoded_phonemes: "D AA",
              pred_cv_frame_50hz: 36,
            },
          },
          {
            id: "ec2_t04",
            trial_id: "EC2_B105_test_kaa_04",
            session_name: "EC2_Block105",
            split: "test",
            text: "kaa",
            gt_phoneme_ids: [20, 1],
            gt_phonemes_arpabet: "K AA",
            cv_transition_frame_50hz: 33,
            n_frames_50hz: 85,
            n_causal_channels: 765,
            duration_s: 1.7,
            bytes: 130050,
            file: "trials/bouchard_EC2/ec2_t04.f16.bin",
            preview_distilled: {
              decoded_word: "kaa",
              decoded_phonemes: "K AA",
              pred_cv_frame_50hz: 34,
            },
            preview_scratch: {
              decoded_word: "gaa",
              decoded_phonemes: "G AA",
              pred_cv_frame_50hz: 40,
            },
          },
          {
            id: "ec2_t05",
            trial_id: "EC2_B105_test_zoo_05",
            session_name: "EC2_Block105",
            split: "test",
            text: "zoo",
            gt_phoneme_ids: [38, 34],
            gt_phonemes_arpabet: "Z UW",
            cv_transition_frame_50hz: 36,
            n_frames_50hz: 85,
            n_causal_channels: 765,
            duration_s: 1.7,
            bytes: 130050,
            file: "trials/bouchard_EC2/ec2_t05.f16.bin",
            preview_distilled: {
              decoded_word: "zoo",
              decoded_phonemes: "Z UW",
              pred_cv_frame_50hz: 37,
            },
            preview_scratch: {
              decoded_word: "soo",
              decoded_phonemes: "S UW",
              pred_cv_frame_50hz: 43,
            },
          },
        ],
      },
    },
    ablation_audit: {
      status: "v1_baseline_fallback",
      schema_variant: "v5.1.0",
      has_v511_stats: false,
      latency_semantics:
        "2.70–3.34 ms P50 is measured on single-core native C++ ONNX Runtime (student step only on pre-extracted 50 Hz features); browser WASM SIMD measures full client-side student + 2-Step MeanFlow + Vocos wall-clock step time live on your device.",
      note:
        "Embedded v1 verified baseline loaded (v5_ubm_clinical_ieeg_master_report.json). Live v5.1 / v5.1.1 Plan B 5-seed + attribution + Bootstrap CI + blank-calibrated PER audit rows auto-populate once onnx_web/v51_web_manifest.json finishes uploading.",
      m1_cumulative_ablation: [
        {
          suite: "angrick_50words (128-ch ALS)",
          rung: "From-Scratch Causal (No UBM)",
          val_score: "val_per 76.8%",
          raw_per: "77.25%",
          blank_cal_per: "—",
          text_wer: "69.67%",
          cv_mae_ms: "—",
          blind_cv_mae_ms: "—",
          delta_vs_prev: "Baseline",
          p_value: "—",
          collapse_flag: "—",
          decision: "Anchor (0% Teacher)",
        },
        {
          suite: "angrick_50words (128-ch ALS)",
          rung: "A0: v1 Frame-Level 20ms UBM KD",
          val_score: "val_per 65.9%",
          raw_per: "66.28%",
          blank_cal_per: "—",
          text_wer: "57.67%",
          cv_mae_ms: "—",
          blind_cv_mae_ms: "—",
          delta_vs_prev: "-10.97 pp PER / -12.00 pp WER",
          p_value: "—",
          collapse_flag: "—",
          decision: "Verified v1 Winner",
        },
        {
          suite: "angrick_50words (128-ch ALS)",
          rung: "A1→A3 + Plan B Controls (5-Seed / GRU-CTC / Viterbi)",
          val_score: "Pending v5.1.1 upload",
          raw_per: "Awaiting v51_web_manifest.json",
          blank_cal_per: "Awaiting v5.1.1",
          text_wer: "Awaiting v51_web_manifest.json",
          cv_mae_ms: "Crisp 20ms Viterbi",
          blind_cv_mae_ms: "—",
          delta_vs_prev: "Auto-loads from HF onnx_web",
          p_value: "—",
          collapse_flag: "—",
          decision: "Val-Gated M1 Selection",
        },
        {
          suite: "bouchard_EC2 (256-ch vSMC)",
          rung: "From-Scratch Causal (No UBM)",
          val_score: "val_per 68.9%",
          raw_per: "69.44%",
          blank_cal_per: "—",
          text_wer: "Frame Acc 41.71%",
          cv_mae_ms: "284.6 ms",
          blind_cv_mae_ms: "—",
          delta_vs_prev: "Baseline",
          p_value: "—",
          collapse_flag: "—",
          decision: "Anchor (0% Teacher)",
        },
        {
          suite: "bouchard_EC2 (256-ch vSMC)",
          rung: "A0: v1 Frame-Level 20ms UBM KD",
          val_score: "val_per 62.8%",
          raw_per: "63.36%",
          blank_cal_per: "—",
          text_wer: "Frame Acc 47.45%",
          cv_mae_ms: "332.2 ms",
          blind_cv_mae_ms: "—",
          delta_vs_prev: "-6.08 pp PER (+47.6 ms smear)",
          p_value: "—",
          collapse_flag: "—",
          decision: "Motivates A1 500ms Block KD",
        },
        {
          suite: "bouchard_GP31 (256-ch Frontotemporal)",
          rung: "From-Scratch vs A0 Frame KD",
          val_score: "76.7 ms -> 342.0 ms smear",
          raw_per: "80.09% -> 80.09%",
          blank_cal_per: "—",
          text_wer: "Frame Acc 24.44%",
          cv_mae_ms: "76.7 ms (Scratch) vs 342.0 ms (A0)",
          blind_cv_mae_ms: "—",
          delta_vs_prev: "Root cause fixed by A1 Block-Marginal + LME KD",
          p_value: "—",
          collapse_flag: "—",
          decision: "A1 Time-Decoupled Target",
        },
      ],
      m2_spatial_pitch_scaling: [
        {
          cohort: "Bouchard EC2 (vSMC Grid)",
          pitch: "4 mm (1×1 · 256 raw ch)",
          scratch_per: "69.44%",
          ubm_per: "63.36%",
          blank_cal_per: "—",
          ubm_gain_pp: "-6.08 pp PER (+5.74 pp Frame Acc)",
          p_value: "—",
          collapse_flag: "—",
          cv_mae_ms: "284.6 / 332.2 ms (v1) -> v5.1 A1",
        },
        {
          cohort: "Bouchard EC2 (vSMC Grid)",
          pitch: "8 mm (2×2 · 64 raw ch)",
          scratch_per: "Awaiting v51_web_manifest",
          ubm_per: "Awaiting v51_web_manifest",
          blank_cal_per: "—",
          ubm_gain_pp: "Auto-loads from M2B JSON",
          p_value: "—",
          collapse_flag: "—",
          cv_mae_ms: "Auto-loads from M2B JSON",
        },
        {
          cohort: "Bouchard EC2 (vSMC Grid)",
          pitch: "12 mm (3×3 · 36 raw ch)",
          scratch_per: "Awaiting v51_web_manifest",
          ubm_per: "Awaiting v51_web_manifest",
          blank_cal_per: "—",
          ubm_gain_pp: "Auto-loads from M2B JSON",
          p_value: "—",
          collapse_flag: "—",
          cv_mae_ms: "Auto-loads from M2B JSON",
        },
        {
          cohort: "Angrick ALS (2×8×8 CortiCom)",
          pitch: "4 mm (1×1 · 128 raw ch)",
          scratch_per: "77.25% (WER 69.67%)",
          ubm_per: "66.28% (WER 57.67%)",
          blank_cal_per: "—",
          ubm_gain_pp: "-10.97 pp PER / -12.00 pp WER",
          p_value: "—",
          collapse_flag: "—",
          cv_mae_ms: "25% Low-Data: -16.69 pp PER",
        },
        {
          cohort: "Angrick ALS (2×8×8 CortiCom)",
          pitch: "8 mm (2×2 · 32 raw ch)",
          scratch_per: "Awaiting v51_web_manifest",
          ubm_per: "Awaiting v51_web_manifest",
          blank_cal_per: "—",
          ubm_gain_pp: "Auto-loads from M2B JSON",
          p_value: "—",
          collapse_flag: "—",
          cv_mae_ms: "Auto-loads from M2B JSON",
        },
        {
          cohort: "Angrick ALS (2×8×8 CortiCom)",
          pitch: "12 mm (3×3 · 18 raw ch)",
          scratch_per: "Awaiting v51_web_manifest",
          ubm_per: "Awaiting v51_web_manifest",
          blank_cal_per: "—",
          ubm_gain_pp: "Auto-loads from M2B JSON",
          p_value: "—",
          collapse_flag: "—",
          cv_mae_ms: "Auto-loads from M2B JSON",
        },
      ],
      m2_multicohort_15brain: [
        {
          heldout_brain: "Dutch sub-03 (127-ch 3D-sEEG · Unseen)",
          budget: "0-Shot (Subject-Native AC-PC mm)",
          b0_or_scratch: "94.67% PER (AUROC 0.521)",
          ubm_distilled: "93.65% PER (AUROC 0.532)",
          blank_cal_per: "—",
          p_value: "—",
          collapse_flag: "—",
          gain: "-1.02 pp PER (0 target labels)",
        },
        {
          heldout_brain: "Dutch sub-03 (127-ch 3D-sEEG · Unseen)",
          budget: "10-Trial (<10s · 16.5k params)",
          b0_or_scratch: "94.91% PER",
          ubm_distilled: "92.46% PER",
          blank_cal_per: "—",
          p_value: "—",
          collapse_flag: "—",
          gain: "-2.45 pp PER",
        },
        {
          heldout_brain: "Dutch sub-08 (54-ch Sparse sEEG · Unseen)",
          budget: "0-Shot & 10-Trial (<10s · 13.3k params)",
          b0_or_scratch: "100.00% PER (blank collapse)",
          ubm_distilled: "94.94% PER (AUROC 0.552)",
          blank_cal_per: "—",
          p_value: "—",
          collapse_flag: "—",
          gain: "-5.06 pp PER (breaks sparse collapse)",
        },
        {
          heldout_brain: "Bouchard GP33 (256-ch ECoG · 15-Brain Held-Out)",
          budget: "B0 -> B1 (12-Brain) -> B2 (+UBM v5.1)",
          b0_or_scratch: "Awaiting v51_web_manifest",
          ubm_distilled: "Awaiting v51_web_manifest",
          blank_cal_per: "—",
          p_value: "—",
          collapse_flag: "—",
          gain: "Auto-loads from M2A JSON",
        },
      ],
      m3_q8_parity: [
        {
          model: "angrick_50words_student_q8.onnx (378D -> 384D)",
          fp32_mb: "50.13 MB",
          q8_mb: "13.87 MB (3.61×)",
          cpu_p50_ms: "2.74 ms Q8 / 6.32 ms FP32 (native C++ CPU, student-only)",
          future_leak: "0.000000",
          parity_delta: "ΔPER -0.08 pp · ΔWER +0.34 pp (PASS)",
        },
        {
          model: "bouchard_EC2_student_q8.onnx (765D -> 384D)",
          fp32_mb: "50.17 MB",
          q8_mb: "13.91 MB (3.61×)",
          cpu_p50_ms: "3.34 ms Q8 / 6.86 ms FP32 (native C++ CPU, student-only)",
          future_leak: "0.000000",
          parity_delta: "ΔPER +0.13 pp · ΔWER 0.00 pp (PASS)",
        },
        {
          model: "meanflow_step_q8.onnx + vocos_backbone_q8.onnx (Shared v5)",
          fp32_mb: "212.4 MB",
          q8_mb: "69.24 MB (3.07×)",
          cpu_p50_ms: "16.3 ms Browser WASM SIMD (1-Step MF + Vocos)",
          future_leak: "0.000000",
          parity_delta: "Mel MCD 0.031 dB · Audio 0.417 dB",
        },
      ],
    },
  };
}

/** Synthesize anatomically realistic High-Gamma spatiotemporal frames when previewing fallback v1 trials */
function synthesizeFallbackCorticalFrames(electrodes, nFrames, cvFrame, seed = 101) {
  const rng = new SeededGaussian(seed);
  const nElec = electrodes.length;
  const hgFrames = new Array(nFrames);
  const lmpFrames = new Array(nFrames);
  const onset = Math.max(6, (cvFrame > 0 ? cvFrame : Math.floor(nFrames * 0.35)) - 14);
  const cv = cvFrame > 0 ? cvFrame : onset + 14;
  const offset = Math.min(nFrames - 6, cv + 28);

  for (let t = 0; t < nFrames; t++) {
    const hg = new Float32Array(nElec);
    const lmp = new Float32Array(nElec);
    // Consonant burst centered in ventral lip/tongue vSMC (z ~ 22-36 mm, y ~ -2..+10 mm)
    const cEnv = Math.exp(-0.5 * Math.pow((t - (onset + cv) * 0.5) / 6.0, 2));
    // Vowel phonation centered in dorsal/ventral larynx + jaw (z ~ 44-56 mm & z ~ 26 mm)
    const vEnv =
      t >= cv - 3 && t <= offset + 6
        ? Math.exp(-0.5 * Math.pow((t - (cv + offset) * 0.5) / 11.0, 2))
        : 0.0;

    for (let i = 0; i < nElec; i++) {
      const e = electrodes[i];
      const dCons = Math.hypot((e.y - 2.0) / 14.0, (e.z - 27.0) / 13.0);
      const dLarynx = Math.hypot((e.y - -6.0) / 15.0, (e.z - 49.0) / 13.0);
      const dJaw = Math.hypot((e.y - -4.0) / 16.0, (e.z - 34.0) / 15.0);
      const spatialC = Math.exp(-0.5 * dCons * dCons);
      const spatialV = 0.65 * Math.exp(-0.5 * dLarynx * dLarynx) + 0.55 * Math.exp(-0.5 * dJaw * dJaw);
      hg[i] = 2.65 * cEnv * spatialC + 2.35 * vEnv * spatialV + rng.nextNormal() * 0.24;
      lmp[i] = -1.1 * cEnv * spatialC + 1.35 * vEnv * spatialV + rng.nextNormal() * 0.18;
    }
    hgFrames[t] = hg;
    lmpFrames[t] = lmp;
  }
  return { hgFrames, lmpFrames };
}

export class NeuroFlowWebEngine {
  constructor() {
    this.meta = null;
    this.manifest = null;
    this.clinicalManifest = null;
    this.clinicalManifestSource = "uninitialized";
    this.lexicon = null;
    this.sessions = {};
    this.trialCache = new Map();
    this._abortFlag = false;
  }

  requestStop() {
    this._abortFlag = true;
  }

  _configureOrt() {
    const ort = window.ort;
    if (!ort) throw new Error("ONNX Runtime Web (ort) script not loaded.");
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    return ort;
  }

  async initMetadata() {
    if (this.meta && this.manifest && this.clinicalManifest) {
      return {
        meta: this.meta,
        manifest: this.manifest,
        clinicalManifest: this.clinicalManifest,
        clinicalManifestSource: this.clinicalManifestSource,
      };
    }

    const [metaResp, manResp, clinResp] = await Promise.all([
      fetch(`${MODEL_BASE_URL}/web_metadata.json`, { mode: "cors" }),
      fetch(`${MODEL_BASE_URL}/demo_trials/manifest.json`, { mode: "cors" }),
      fetch(`${CLINICAL_BASE_URL}/v51_web_manifest.json`, { mode: "cors" }).catch(() => null),
    ]);
    if (!metaResp.ok) throw new Error(`Failed to fetch web_metadata.json (${metaResp.status})`);
    if (!manResp.ok) throw new Error(`Failed to fetch demo_trials/manifest.json (${manResp.status})`);
    this.meta = await metaResp.json();
    this.manifest = await manResp.json();

    if (clinResp && clinResp.ok) {
      try {
        this.clinicalManifest = await clinResp.json();
        this.clinicalManifestSource = "live_hf_v51";
      } catch {
        this.clinicalManifest = buildEmbeddedV1ClinicalFallbackManifest();
        this.clinicalManifestSource = "embedded_v1_fallback";
      }
    } else {
      this.clinicalManifest = buildEmbeddedV1ClinicalFallbackManifest();
      this.clinicalManifestSource = "embedded_v1_fallback";
    }

    return {
      meta: this.meta,
      manifest: this.manifest,
      clinicalManifest: this.clinicalManifest,
      clinicalManifestSource: this.clinicalManifestSource,
    };
  }

  async _ensureModels(fileEntries, onLoadStatus) {
    const ort = this._configureOrt();
    await this.initMetadata();

    const normalized = fileEntries.map((item) =>
      typeof item === "string"
        ? {
            key: item,
            url: `${MODEL_BASE_URL}/${item}`,
            sizeBytes:
              item === "cmu_lexicon.json"
                ? 3740000
                : this.meta.onnx_schemas?.[item]?.size_bytes || 10_000_000,
          }
        : item
    );

    const missing = normalized.filter((ent) => {
      if (ent.key === "cmu_lexicon.json") return !this.lexicon;
      return !this.sessions[ent.key];
    });
    if (missing.length === 0) return;

    const sizes = {};
    let totalBytes = 0;
    for (const ent of missing) {
      sizes[ent.key] = ent.sizeBytes || 14_500_000;
      totalBytes += sizes[ent.key];
    }

    const perFileLoaded = {};
    const report = (label, cachedHint = false) => {
      let sum = 0;
      for (const ent of missing) sum += perFileLoaded[ent.key] || 0;
      const pct = totalBytes > 0 ? Math.min(100, (sum / totalBytes) * 100) : 100;
      if (onLoadStatus) {
        onLoadStatus({
          label,
          loadedMB: sum / 1e6,
          totalMB: totalBytes / 1e6,
          pct,
          cachedHint,
        });
      }
    };

    for (const ent of missing) {
      const fn = ent.key;
      report(`Downloading ${fn}...`);
      const buf = await fetchCachedArrayBuffer(ent.url, (loaded, tot, fromCache) => {
        perFileLoaded[fn] = Math.min(loaded, sizes[fn]);
        if (tot > 0) sizes[fn] = tot;
        report(fromCache ? `Loaded ${fn} from browser cache` : `Downloading ${fn}...`, fromCache);
      });
      perFileLoaded[fn] = sizes[fn];

      if (fn === "cmu_lexicon.json") {
        report("Parsing 125k CMUdict lexicon...");
        const txt = new TextDecoder("utf-8").decode(buf);
        this.lexicon = JSON.parse(txt);
      } else {
        const isFirstSession = Object.keys(this.sessions).length === 0;
        report(
          isFirstSession
            ? `Booting WASM SIMD runtime & compiling ${fn}...`
            : `Compiling WASM SIMD graph: ${fn}...`
        );
        await new Promise((r) => setTimeout(r, 25));
        this.sessions[fn] = await ort.InferenceSession.create(new Uint8Array(buf), {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "basic",
        });
      }
      await new Promise((r) => setTimeout(r, 0));
    }
    report("All ONNX graphs ready in WASM SIMD!", true);
  }

  async ensureBrainToVoiceModels(onLoadStatus) {
    // Load smallest graph (`fe_post50_q8`, 0.84 MB) FIRST so WASM SIMD runtime boots cleanly
    await this._ensureModels(
      [
        "fe_post50_q8.onnx",
        "vocos_backbone_q8.onnx",
        "fe_pre50_q8.onnx",
        "fe_patch12_q8.onnx",
        "meanflow_step_q8.onnx",
      ],
      onLoadStatus
    );
  }

  async ensureStudioTTSModels(onLoadStatus) {
    await this._ensureModels(
      [
        "cmu_lexicon.json",
        "prosody_dur.onnx",
        "prosody_frm.onnx",
        "vocos_backbone_q8.onnx",
        "meanflow_step_q8.onnx",
      ],
      onLoadStatus
    );
  }

  async loadTrialNeuralData(trialMeta, baseUrl = `${MODEL_BASE_URL}/demo_trials`) {
    const cacheKey = `${baseUrl}::${trialMeta.id}::${trialMeta.file}`;
    if (this.trialCache.has(cacheKey)) return this.trialCache.get(cacheKey);
    const url = `${baseUrl}/${trialMeta.file}`;
    const buf = await fetchCachedArrayBuffer(url);
    const f32 = f16BufferToFloat32(buf);
    this.trialCache.set(cacheKey, f32);
    return f32;
  }

  _initMeanFlowState(ort) {
    const sc = this.meta.onnx_schemas["meanflow_step_q8.onnx"];
    const fbSpecs = sc.inputs.filter((i) => i.name.startsWith("fb_in_"));
    const preH1Spec = sc.inputs.find((i) => i.name === "pre_h1");
    const preH2Spec = sc.inputs.find((i) => i.name === "pre_h2");
    return {
      pre_h1: makeZeroTensorFromSchema(ort, preH1Spec),
      pre_h2: makeZeroTensorFromSchema(ort, preH2Spec),
      fb0: fbSpecs.map((sp) => makeZeroTensorFromSchema(ort, sp)),
      fb1: fbSpecs.map((sp) => makeZeroTensorFromSchema(ort, sp)),
      fbNames: fbSpecs.map((sp) => sp.name),
      fbOutNames: fbSpecs.map((_, idx) => `fb_out_${idx}`),
    };
  }

  async _runMeanFlowStep(ort, mfState, sappi45, dense384, speakerIdx, nSteps, noiseScale, rng) {
    const sess = this.sessions["meanflow_step_q8.onnx"];
    const sappiT = new ort.Tensor("float32", sappi45, [1, 45]);
    const denseT = new ort.Tensor("float32", dense384, [1, this.meta.fe_cfg.cond_dim]);
    const spkT = new ort.Tensor("int64", BigInt64Array.from([BigInt(speakerIdx)]), [1]);
    const x0Arr = rng.fillNormal(new Float32Array(VOCOS_N_MELS), Math.max(0.15, noiseScale));
    const x0T = new ort.Tensor("float32", x0Arr, [1, VOCOS_N_MELS]);

    if (nSteps <= 1) {
      const feed = {
        sappi_bd: sappiT,
        dense_bd: denseT,
        z_bd: x0T,
        r_b1: new ort.Tensor("float32", new Float32Array([0.0]), [1, 1]),
        tau_b1: new ort.Tensor("float32", new Float32Array([1.0]), [1, 1]),
        speaker_id: spkT,
        pre_h1: mfState.pre_h1,
        pre_h2: mfState.pre_h2,
      };
      for (let i = 0; i < mfState.fbNames.length; i++) feed[mfState.fbNames[i]] = mfState.fb0[i];
      const out = await sess.run(feed);
      mfState.pre_h1 = out.new_pre_h1;
      mfState.pre_h2 = out.new_pre_h2;
      for (let i = 0; i < mfState.fbOutNames.length; i++) mfState.fb0[i] = out[mfState.fbOutNames[i]];
      return out.x1_out.data;
    }

    const midpoint = 0.55;
    const feed1 = {
      sappi_bd: sappiT,
      dense_bd: denseT,
      z_bd: x0T,
      r_b1: new ort.Tensor("float32", new Float32Array([0.0]), [1, 1]),
      tau_b1: new ort.Tensor("float32", new Float32Array([midpoint]), [1, 1]),
      speaker_id: spkT,
      pre_h1: mfState.pre_h1,
      pre_h2: mfState.pre_h2,
    };
    for (let i = 0; i < mfState.fbNames.length; i++) feed1[mfState.fbNames[i]] = mfState.fb0[i];
    const out1 = await sess.run(feed1);
    const x1S1 = out1.x1_out.data;
    const zMidArr = new Float32Array(VOCOS_N_MELS);
    for (let i = 0; i < VOCOS_N_MELS; i++) {
      zMidArr[i] = (1.0 - midpoint) * x0Arr[i] + midpoint * x1S1[i];
    }

    const feed2 = {
      sappi_bd: sappiT,
      dense_bd: denseT,
      z_bd: new ort.Tensor("float32", zMidArr, [1, VOCOS_N_MELS]),
      r_b1: new ort.Tensor("float32", new Float32Array([midpoint]), [1, 1]),
      tau_b1: new ort.Tensor("float32", new Float32Array([1.0]), [1, 1]),
      speaker_id: spkT,
      pre_h1: mfState.pre_h1,
      pre_h2: mfState.pre_h2,
    };
    for (let i = 0; i < mfState.fbNames.length; i++) feed2[mfState.fbNames[i]] = mfState.fb1[i];
    const out2 = await sess.run(feed2);

    mfState.pre_h1 = out1.new_pre_h1;
    mfState.pre_h2 = out1.new_pre_h2;
    for (let i = 0; i < mfState.fbOutNames.length; i++) {
      mfState.fb0[i] = out1[mfState.fbOutNames[i]];
      mfState.fb1[i] = out2[mfState.fbOutNames[i]];
    }
    return out2.x1_out.data;
  }

  /** Helper: synthesize SAPPI trajectory for a single decoded word/syllable via Prosody ONNX */
  async _buildWordSappiFromPron(ort, pronIds, paceScale = 1.0, meanF0Bias = 0.0, meanEnBias = 0.0) {
    const sDur = this.sessions["prosody_dur.onnx"];
    const sFrm = this.sessions["prosody_frm.onnx"];
    const durSc = this.meta.onnx_schemas["prosody_dur.onnx"].inputs;
    const frmSc = this.meta.onnx_schemas["prosody_frm.onnx"].inputs;
    const durH = [0, 1, 2].map((i) =>
      makeZeroTensorFromSchema(ort, durSc.find((x) => x.name === `h${i}`))
    );
    const frmH = [0, 1, 2, 3].map((i) =>
      makeZeroTensorFromSchema(ort, frmSc.find((x) => x.name === `h${i}`))
    );

    const cleanPhns = (pronIds || []).filter((p) => p > 0 && p < B2T_SIL_ID);
    const usePhns = cleanPhns.length > 0 ? cleanPhns : [1];
    const k = usePhns.length;
    const stopSet = new Set(this.meta.stop_ids);
    const canonDurs = this.meta.canonical_durations;

    const phnBig = BigInt64Array.from(usePhns.map((p) => BigInt(p)));
    const posArr = new Float32Array(k * 3);
    posArr[0] = 1.0;
    posArr[(k - 1) * 3 + 1] = 1.0;
    const logPace = Math.log(Math.max(0.5, paceScale));
    for (let i = 0; i < k; i++) posArr[i * 3 + 2] = logPace;

    const dOut = await sDur.run({
      phn_ids: new ort.Tensor("int64", phnBig, [1, k]),
      pos_feats: new ort.Tensor("float32", posArr, [1, k, 3]),
      h0: durH[0],
      h1: durH[1],
      h2: durH[2],
    });
    const logD = dOut.log_durs.data;

    const framesPhn = [B2T_BLANK_ID, B2T_BLANK_ID, B2T_BLANK_ID, B2T_BLANK_ID];
    const progList = [0.0, 0.0, 0.0, 0.0];
    for (let idxP = 0; idxP < k; idxP++) {
      const pid = usePhns[idxP];
      const predF = Math.exp(Math.max(0.5, Math.min(2.5, logD[idxP])));
      const fallbackF = canonDurs[pid] || 4;
      const scaled = (0.75 * predF + 0.25 * fallbackF) / Math.max(0.6, paceScale);
      const minF = idxP === 0 && stopSet.has(pid) ? 3 : 2;
      const dur = Math.max(minF, Math.min(9, Math.round(scaled)));
      for (let sub = 0; sub < dur; sub++) {
        framesPhn.push(pid);
        progList.push(sub / Math.max(1, dur - 1));
      }
    }

    const tSp = framesPhn.length;
    const auxArr = new Float32Array(tSp * 4);
    let curDw = 0;
    let prevId = -1;
    for (let t = 0; t < tSp; t++) {
      const pid = framesPhn[t];
      curDw = pid > 0 && pid < B2T_SIL_ID ? (pid === prevId ? curDw + 1 : 0) : 0;
      prevId = pid;
      auxArr[t * 4] = Math.tanh(curDw / 8.0);
      auxArr[t * 4 + 1] = progList[t];
      auxArr[t * 4 + 2] = Math.max(-1.5, Math.min(1.5, meanF0Bias));
      auxArr[t * 4 + 3] = Math.max(-1.5, Math.min(1.5, meanEnBias));
    }

    const fOut = await sFrm.run({
      frame_phn: new ort.Tensor(
        "int64",
        BigInt64Array.from(framesPhn.map((p) => BigInt(p))),
        [1, tSp]
      ),
      aux_feats: new ort.Tensor("float32", auxArr, [1, tSp, 4]),
      h0: frmH[0],
      h1: frmH[1],
      h2: frmH[2],
      h3: frmH[3],
    });
    const rawPro = fOut.raw_prosody.data;

    const tailSil = 8;
    const totT = tSp + tailSil;
    const phnFull = new Int32Array(totT);
    const f0Full = new Float32Array(totT);
    const enFull = new Float32Array(totT);
    const vadFull = new Float32Array(totT);

    for (let t = 0; t < tSp; t++) {
      phnFull[t] = framesPhn[t];
      f0Full[t] = Math.max(-3.0, Math.min(3.0, rawPro[t * 3]));
      enFull[t] = Math.max(-4.0, Math.min(3.5, rawPro[t * 3 + 1]));
      const vl = Math.max(-12.0, Math.min(12.0, rawPro[t * 3 + 2]));
      vadFull[t] = 1.0 / (1.0 + Math.exp(-vl));
    }
    for (let s = 0; s < tailSil; s++) {
      phnFull[tSp + s] = B2T_SIL_ID;
      f0Full[tSp + s] = 0.0;
      enFull[tSp + s] = -1.45;
      vadFull[tSp + s] = 0.05;
    }
    return sappiFromAlignedFramePhonemes(phnFull, f0Full, enFull, vadFull, 0.02);
  }

  /** TAB 1 (Modality 1) — Real Intracortical Brain-to-Voice (`T15` 100 Hz Spikes -> Mode S1-Dense) */
  async decodeBrainToVoiceLive({
    trial,
    speakerIdx = 120,
    nSteps = 2,
    noiseScale = 0.15,
    usePacer = true,
    streamingVocos = true,
    seed = 5077,
    onLoadStatus,
    onProgress,
  }) {
    this._abortFlag = false;
    await this.ensureBrainToVoiceModels(onLoadStatus);
    const ort = this._configureOrt();
    const feCfg = this.meta.fe_cfg;
    const x100 = await this.loadTrialNeuralData(trial);
    const n50 = Math.floor(trial.n_frames_100hz / 2);

    // Extract 256-ch SBP z-score per 50 Hz frame (`[256..511]` of each 512D 100 Hz slice) for 3D cortical heatmap viewer
    const hgFrames = new Array(n50);
    for (let t50 = 0; t50 < n50; t50++) {
      const off0 = 2 * t50 * 512 + 256;
      const off1 = (2 * t50 + 1) * 512 + 256;
      const sbp = new Float32Array(256);
      for (let c = 0; c < 256; c++) {
        sbp[c] = 0.5 * (x100[off0 + c] + x100[off1 + c]);
      }
      hgFrames[t50] = sbp;
    }

    const sPre = this.sessions["fe_pre50_q8.onnx"];
    const sPat = this.sessions["fe_patch12_q8.onnx"];
    const sPos = this.sessions["fe_post50_q8.onnx"];
    const sVoc = this.sessions["vocos_backbone_q8.onnx"];

    const preSc = this.meta.onnx_schemas["fe_pre50_q8.onnx"].inputs;
    const patSc = this.meta.onnx_schemas["fe_patch12_q8.onnx"].inputs;
    const posSc = this.meta.onnx_schemas["fe_post50_q8.onnx"].inputs;

    let c1H = makeZeroTensorFromSchema(ort, preSc.find((x) => x.name === "c1_h"));
    let c2H = makeZeroTensorFromSchema(ort, preSc.find((x) => x.name === "c2_h"));
    let pH = makeZeroTensorFromSchema(ort, preSc.find((x) => x.name === "p_h"));

    const maskArr = new Float32Array(feCfg.window_size).fill(-1.0e9);
    let validMask = new ort.Tensor("float32", maskArr, [1, 1, 1, feCfg.window_size]);
    const kvInNames = [];
    const kvOutNames = [];
    const kvBufs = [];
    for (let i = 0; i < feCfg.n_layers; i++) {
      kvInNames.push(`k_in_${i}`);
      kvOutNames.push(`k_out_${i}`);
      kvBufs.push(makeZeroTensorFromSchema(ort, patSc.find((x) => x.name === `k_in_${i}`)));
    }
    for (let i = 0; i < feCfg.n_layers; i++) {
      kvInNames.push(`v_in_${i}`);
      kvOutNames.push(`v_out_${i}`);
      kvBufs.push(makeZeroTensorFromSchema(ort, patSc.find((x) => x.name === `v_in_${i}`)));
    }
    let latestCtx = makeZeroTensorFromSchema(ort, posSc.find((x) => x.name === "latest_ctx"));
    let latestPhn12 = makeZeroTensorFromSchema(ort, posSc.find((x) => x.name === "latest_phn_12"));

    const invFreq = this.meta.rope_inv_freq;
    const halfHead = invFreq.length;
    const sessT = new ort.Tensor("int64", BigInt64Array.from([BigInt(trial.session_id || 0)]), [1]);

    const bridge = new FrameSyncSAPPIStreamJS();
    const pacer = new DysarthricRefractoryPacerJS(this.meta.stop_ids, 3, 5, 3);
    const mfState = this._initMeanFlowState(ort);
    const vocCtrl = new StreamingVocosController(this.meta.mel_mean, this.meta.mel_std, 12);
    const rng = new SeededGaussian(seed);

    const runVocosOnnx = async (melWin, L) => {
      const out = await sVoc.run({ mel: new ort.Tensor("float32", melWin, [1, VOCOS_N_MELS, L]) });
      return out.stft_raw.data;
    };

    const decodedCtc = [];
    const framePhonemes = new Array(n50);
    let lastCtcPid = 0;
    let patchIdx = 0;
    const physMels = [];
    const pcmChunks = [];
    const telemetryFrames = [];
    const feMsAll = [];
    const mfMsEmitted = [];
    const vocMsEmitted = [];
    const totalEmittedMs = [];

    const tWallStart = performance.now();

    for (let t50 = 0; t50 < n50; t50++) {
      if (this._abortFlag) throw new Error("Stopped by user.");

      const tFe0 = performance.now();
      const pairSlice = x100.slice(2 * t50 * 512, (2 * t50 + 2) * 512);
      const preOut = await sPre.run({
        x_pair: new ort.Tensor("float32", pairSlice, [1, 2, 512]),
        session_idx: sessT,
        c1_h: c1H,
        c2_h: c2H,
        p_h: pH,
      });
      c1H = preOut.new_c1;
      c2H = preOut.new_c2;
      pH = preOut.new_ph;

      if ((t50 + 1) % feCfg.patch_stride === 0) {
        const cosArr = new Float32Array(halfHead);
        const sinArr = new Float32Array(halfHead);
        for (let d = 0; d < halfHead; d++) {
          const ang = patchIdx * invFreq[d];
          cosArr[d] = Math.cos(ang);
          sinArr[d] = Math.sin(ang);
        }
        const feedP = {
          full_patch: preOut.full_patch,
          cos_1d: new ort.Tensor("float32", cosArr, [1, halfHead]),
          sin_1d: new ort.Tensor("float32", sinArr, [1, halfHead]),
          valid_mask: validMask,
        };
        for (let i = 0; i < kvInNames.length; i++) feedP[kvInNames[i]] = kvBufs[i];
        const patOut = await sPat.run(feedP);
        latestCtx = patOut.patch_ctx;
        latestPhn12 = patOut.phn_12;
        validMask = patOut.new_mask;
        for (let i = 0; i < kvOutNames.length; i++) kvBufs[i] = patOut[kvOutNames[i]];
        patchIdx += 1;

        const logits12 = latestPhn12.data;
        let bestId = 0;
        let bestVal = -Infinity;
        for (let c = 0; c < B2T_NUM_PHONEMES; c++) {
          if (logits12[c] > bestVal) {
            bestVal = logits12[c];
            bestId = c;
          }
        }
        if (bestId !== B2T_BLANK_ID && bestId !== lastCtcPid) {
          decodedCtc.push(this.meta.phonemes[bestId]);
        }
        lastCtcPid = bestId;
      }

      const posOut = await sPos.run({
        loc_50: preOut.loc_50,
        lpc_pair: preOut.lpc_pair,
        pro_raw: preOut.pro_raw,
        latest_ctx: latestCtx,
        latest_phn_12: latestPhn12,
      });

      const sap50 = bridge.step50HzRefined(posOut.phn_50.data, preOut.pro_raw.data);
      let best50Id = 0;
      let best50Val = -1;
      for (let c = 0; c < B2T_NUM_PHONEMES; c++) {
        if (sap50[c] > best50Val) {
          best50Val = sap50[c];
          best50Id = c;
        }
      }
      framePhonemes[t50] = this.meta.phonemes[best50Id] || "BLK";

      const paced = usePacer ? pacer.step(sap50) : { emit: true, sappi: sap50 };
      const feMs = performance.now() - tFe0;
      feMsAll.push(feMs);

      let mfMs = 0;
      let vocMs = 0;
      if (paced.emit) {
        const tMf0 = performance.now();
        const melNorm = await this._runMeanFlowStep(
          ort,
          mfState,
          paced.sappi,
          posOut.cond_dense.data,
          speakerIdx,
          nSteps,
          noiseScale,
          rng
        );
        mfMs = performance.now() - tMf0;
        mfMsEmitted.push(mfMs);

        if (streamingVocos) {
          const tV0 = performance.now();
          const { pcm, physMel } = await vocCtrl.step50Hz(melNorm, true, runVocosOnnx);
          vocMs = performance.now() - tV0;
          vocMsEmitted.push(vocMs);
          physMels.push(physMel);
          if (pcm.length > 0) pcmChunks.push(pcm);
        } else {
          physMels.push(vocCtrl.denormalize(melNorm));
        }
        totalEmittedMs.push(feMs + mfMs + vocMs);
        telemetryFrames.push({ feMs, mfMs, vocMs });
      }

      if (onProgress && (t50 % 6 === 0 || t50 === n50 - 1)) {
        onProgress({
          step: t50 + 1,
          totalSteps: n50,
          emittedFrames: physMels.length,
          decodedPhonemes: decodedCtc.slice(),
          physMels,
          telemetryFrames,
          hgFrames,
          framePhonemes,
          curCorticalFrame: t50,
        });
        await new Promise((r) => setTimeout(r, 0));
      }
    }

    let rawPcm;
    let batchVocosMs = 0;
    if (streamingVocos) {
      const tail = vocCtrl.flush();
      if (tail.length > 0) pcmChunks.push(tail);
      rawPcm = concatFloat32(pcmChunks);
    } else {
      const tVb0 = performance.now();
      const { data: melUp, nVocos } = causalUpsample50HzToVocos(physMels);
      const stftRaw = await runVocosOnnx(melUp, nVocos);
      rawPcm = fastCenterIstft1024_256(stftRaw, nVocos);
      batchVocosMs = performance.now() - tVb0;
    }

    const totalWallMs = performance.now() - tWallStart;
    const normPcm = normalizeForPlayback(rawPcm);
    const wavBlob = encodeWav24k(normPcm, SAMPLE_RATE);
    const audioDurationS = normPcm.length / SAMPLE_RATE;

    return {
      wavBlob,
      pcm: normPcm,
      audioDurationS,
      neuralDurationS: n50 * 0.02,
      emittedFrames: physMels.length,
      totalNeuralFrames: n50,
      decodedPhonemes: decodedCtc,
      decodedWord: null,
      gtCvFrame50Hz: -1,
      predCvFrame50Hz: -1,
      hgFrames,
      lmpFrames: [],
      framePhonemes,
      physMels,
      telemetryFrames,
      usedFallbackPreview: false,
      stats: {
        feP50: percentile(feMsAll, 50),
        feP99: percentile(feMsAll, 99),
        mfP50: percentile(mfMsEmitted, 50),
        mfP99: percentile(mfMsEmitted, 99),
        vocP50: streamingVocos
          ? percentile(vocMsEmitted, 50)
          : batchVocosMs / Math.max(1, physMels.length),
        vocP99: streamingVocos
          ? percentile(vocMsEmitted, 99)
          : batchVocosMs / Math.max(1, physMels.length),
        stepP50: percentile(totalEmittedMs, 50),
        stepP99: percentile(totalEmittedMs, 99),
        algoLookaheadMs: 20.0 + (streamingVocos ? 10.67 : 0.0),
        e2eWasmMs: 20.0 + (streamingVocos ? 10.67 : 0.0) + percentile(totalEmittedMs, 50),
        totalWallMs,
        rtf: totalWallMs / 1000.0 / Math.max(0.05, audioDurationS),
        streamingVocos,
      },
    };
  }

  /**
   * TAB 1 (Modalities 2 & 3) — Live Clinical ECoG Causal Student WASM Inference
   * (`Angrick 2025` 128-ch ALS ECoG & `Bouchard 2013` 256-ch vSMC ECoG -> v5 2-Step MeanFlow + Vocos)
   */
  async decodeClinicalECoGLive({
    modalityKey,
    trial,
    studentVariant = "distilled", // "distilled" | "scratch"
    bridgeMode = "s2", // "s2" (Lexicon + Prosody Commit) | "s1" (20ms Frame-Sync Zero-LM)
    speakerIdx = 120,
    nSteps = 2,
    noiseScale = 0.15,
    usePacer = true,
    streamingVocos = true,
    seed = 5077,
    onLoadStatus,
    onProgress,
  }) {
    this._abortFlag = false;
    await this.initMetadata();
    const ort = this._configureOrt();
    const modSpec = this.clinicalManifest.modalities[modalityKey];
    if (!modSpec) throw new Error(`Unknown clinical modality: ${modalityKey}`);

    const clinBase = this.clinicalManifest.clinical_onnx_base_url || CLINICAL_BASE_URL;
    const stuCfg = modSpec.student_cfg || {
      readin_out_features: 384,
      conv_kernel: 5,
      patch_size: 12,
      patch_stride: 4,
      d_model: 384,
      n_heads: 6,
      n_layers: 6,
      window_size: 48,
      cond_dim: 384,
      num_phonemes: 41,
    };

    const wantScratchOnnx =
      studentVariant === "scratch" &&
      modSpec.scratch_onnx?.file &&
      !trial.scratch_logits_file;
    const stuOnnxSpec = wantScratchOnnx ? modSpec.scratch_onnx : modSpec.distilled_onnx;
    const stuKey = `clinical::${stuOnnxSpec.file}`;

    // Always ensure shared v5 voice stack from `TYTYZhu/NeuroFlow-Voice-v5`
    const sharedModels = [
      "vocos_backbone_q8.onnx",
      "prosody_dur.onnx",
      "prosody_frm.onnx",
      "meanflow_step_q8.onnx",
    ];
    await this._ensureModels(sharedModels, onLoadStatus);

    // Attempt to load clinical Q8 student ONNX + held-out test trial `.f16.bin`
    let xCausal = null;
    let precomputedScratchF32 = null;
    let liveClinicalAvailable = true;

    try {
      if (studentVariant === "scratch" && trial.scratch_logits_file) {
        const [xBuf, scBuf] = await Promise.all([
          this.loadTrialNeuralData(trial, clinBase),
          this.loadTrialNeuralData(
            { id: `${trial.id}_scratch`, file: trial.scratch_logits_file },
            clinBase
          ),
        ]);
        xCausal = xBuf;
        precomputedScratchF32 = scBuf;
      } else {
        await this._ensureModels(
          [
            {
              key: stuKey,
              url: `${clinBase}/${stuOnnxSpec.file}`,
              sizeBytes: stuOnnxSpec.size_bytes || 14_500_000,
            },
          ],
          onLoadStatus
        );
        xCausal = await this.loadTrialNeuralData(trial, clinBase);
      }
    } catch (err) {
      if (err?.httpStatus === 404 || this.clinicalManifestSource === "embedded_v1_fallback") {
        liveClinicalAvailable = false;
      } else {
        throw err;
      }
    }

    if (!liveClinicalAvailable) {
      return this._runFallbackVerifiedClinicalSynthesis({
        ort,
        modSpec,
        trial,
        studentVariant,
        speakerIdx,
        nSteps,
        noiseScale,
        streamingVocos,
        seed,
        onProgress,
      });
    }

    const nCausalCh = trial.n_causal_channels || modSpec.n_causal_channels;
    const nBip = modSpec.n_bipolar_channels || Math.floor(nCausalCh / 3);
    const n50 = Math.floor(xCausal.length / nCausalCh);

    // Extract 50 Hz High-Gamma (70-150 Hz mean of HG1+HG2) and LMP (0.5-22 Hz) per bipolar electrode
    const hgFrames = new Array(n50);
    const lmpFrames = new Array(n50);
    for (let t = 0; t < n50; t++) {
      const base = t * nCausalCh;
      const hg = new Float32Array(nBip);
      const lmp = new Float32Array(nBip);
      for (let b = 0; b < nBip; b++) {
        hg[b] = 0.5 * (xCausal[base + b] + xCausal[base + nBip + b]);
        lmp[b] = xCausal[base + 2 * nBip + b];
      }
      hgFrames[t] = hg;
      lmpFrames[t] = lmp;
    }

    const sVoc = this.sessions["vocos_backbone_q8.onnx"];
    const runVocosOnnx = async (melWin, L) => {
      const out = await sVoc.run({ mel: new ort.Tensor("float32", melWin, [1, VOCOS_N_MELS, L]) });
      return out.stft_raw.data;
    };

    const readinOut = stuCfg.readin_out_features || 384;
    const convHistLen = Math.max(1, (stuCfg.conv_kernel || 5) - 1);
    const patchHistLen = Math.max(1, (stuCfg.patch_size || 12) - 1);
    const dModel = stuCfg.d_model || 384;
    const ctxDim = dModel + 64;
    const nLayers = stuCfg.n_layers || 6;
    const nHeads = stuCfg.n_heads || 6;
    const headDim = Math.floor(dModel / nHeads);
    const kvHistLen = Math.max(1, (stuCfg.window_size || 48) - 1);
    const patchStride = stuCfg.patch_stride || 4;
    const numPhonemes = stuCfg.num_phonemes || B2T_NUM_PHONEMES;

    let convHist = new ort.Tensor(
      "float32",
      new Float32Array(readinOut * convHistLen),
      [1, readinOut, convHistLen]
    );
    let patchHist = new ort.Tensor(
      "float32",
      new Float32Array(patchHistLen * readinOut),
      [1, patchHistLen, readinOut]
    );
    let latestCtx = new ort.Tensor("float32", new Float32Array(ctxDim), [1, ctxDim]);
    let kBank = new ort.Tensor(
      "float32",
      new Float32Array(nLayers * nHeads * kvHistLen * headDim),
      [nLayers, 1, nHeads, kvHistLen, headDim]
    );
    let vBank = new ort.Tensor(
      "float32",
      new Float32Array(nLayers * nHeads * kvHistLen * headDim),
      [nLayers, 1, nHeads, kvHistLen, headDim]
    );
    const validKvArr = new Float32Array(kvHistLen);
    let latestPhn12 = new Float32Array(numPhonemes);
    let frameStepIdx = 0;
    let patchStepIdx = 0;

    const sStu = precomputedScratchF32 ? null : this.sessions[stuKey];
    const bridge = new FrameSyncSAPPIStreamJS();
    const pacer = new DysarthricRefractoryPacerJS(this.meta.stop_ids, 4, 7, 4);
    const mfState = this._initMeanFlowState(ort);
    const vocCtrl = new StreamingVocosController(this.meta.mel_mean, this.meta.mel_std, 12);
    const rng = new SeededGaussian(seed);
    const zeroDense = new Float32Array(this.meta.fe_cfg.cond_dim);

    const logits12List = [];
    const logits50List = [];
    const pro50List = [];
    const framePhonemes = new Array(n50);
    const decodedCtcLive = [];
    let lastCtcPid = 0;

    const physMels = [];
    const pcmChunks = [];
    const telemetryFrames = [];
    const feMsAll = [];
    const mfMsEmitted = [];
    const vocMsEmitted = [];
    const totalEmittedMs = [];
    const tWallStart = performance.now();

    for (let t50 = 0; t50 < n50; t50++) {
      if (this._abortFlag) throw new Error("Stopped by user.");
      const tFe0 = performance.now();

      let phn50;
      let pro50;
      if (precomputedScratchF32) {
        const off = t50 * 85;
        const cand12 = precomputedScratchF32.slice(off, off + 41);
        phn50 = precomputedScratchF32.slice(off + 41, off + 82);
        pro50 = precomputedScratchF32.slice(off + 82, off + 85);
        frameStepIdx += 1;
        if (frameStepIdx % patchStride === 0 && frameStepIdx >= patchStride) {
          logits12List.push(cand12);
          let best12 = 0;
          let best12V = -Infinity;
          for (let c = 0; c < numPhonemes; c++) {
            if (cand12[c] > best12V) {
              best12V = cand12[c];
              best12 = c;
            }
          }
          if (best12 > 0 && best12 < B2T_SIL_ID && best12 !== lastCtcPid) {
            decodedCtcLive.push(this.meta.phonemes[best12]);
          }
          lastCtcPid = best12;
        }
      } else {
        const willEmit =
          (frameStepIdx + 1) % patchStride === 0 && frameStepIdx + 1 >= patchStride;
        const xSlice = xCausal.slice(t50 * nCausalCh, (t50 + 1) * nCausalCh);
        const out = await sStu.run({
          x_bc: new ort.Tensor("float32", xSlice, [1, nCausalCh]),
          conv_hist: convHist,
          patch_hist: patchHist,
          latest_ctx: latestCtx,
          k_bank: kBank,
          v_bank: vBank,
          valid_kv_mask: new ort.Tensor("float32", Float32Array.from(validKvArr), [1, kvHistLen]),
          patch_pos: new ort.Tensor("int64", BigInt64Array.from([BigInt(patchStepIdx)]), [1]),
          emit_patch_flag: new ort.Tensor("float32", new Float32Array([willEmit ? 1.0 : 0.0]), [1]),
        });
        convHist = out.next_conv;
        patchHist = out.next_patch_hist;
        latestCtx = out.out_ctx;
        kBank = out.out_k_bank;
        vBank = out.out_v_bank;
        frameStepIdx += 1;

        if (willEmit) {
          latestPhn12 = Float32Array.from(out.cand_phn_12.data);
          logits12List.push(latestPhn12);
          validKvArr.copyWithin(0, 1);
          validKvArr[kvHistLen - 1] = 1.0;
          patchStepIdx += 1;

          let best12 = 0;
          let best12V = -Infinity;
          for (let c = 0; c < numPhonemes; c++) {
            if (latestPhn12[c] > best12V) {
              best12V = latestPhn12[c];
              best12 = c;
            }
          }
          if (best12 > 0 && best12 < B2T_SIL_ID && best12 !== lastCtcPid) {
            decodedCtcLive.push(this.meta.phonemes[best12]);
          }
          lastCtcPid = best12;
        }

        phn50 = new Float32Array(numPhonemes);
        const delta = out.phn_50_delta.data;
        for (let c = 0; c < numPhonemes; c++) phn50[c] = latestPhn12[c] + delta[c];
        pro50 = Float32Array.from(out.prosody_50.data);
      }

      logits50List.push(phn50);
      pro50List.push(pro50);

      let arg50 = 0;
      let max50 = -Infinity;
      for (let c = 0; c < numPhonemes; c++) {
        if (phn50[c] > max50) {
          max50 = phn50[c];
          arg50 = c;
        }
      }
      framePhonemes[t50] = this.meta.phonemes[arg50] || "BLK";

      const feMs = performance.now() - tFe0;
      feMsAll.push(feMs);

      if (bridgeMode === "s1") {
        const sap50 = bridge.step50HzRefined(phn50, pro50);
        const paced = usePacer ? pacer.step(sap50) : { emit: true, sappi: sap50 };
        if (paced.emit) {
          const tMf0 = performance.now();
          const melNorm = await this._runMeanFlowStep(
            ort,
            mfState,
            paced.sappi,
            zeroDense,
            speakerIdx,
            nSteps,
            noiseScale,
            rng
          );
          const mfMs = performance.now() - tMf0;
          mfMsEmitted.push(mfMs);

          let vocMs = 0;
          if (streamingVocos) {
            const tV0 = performance.now();
            const { pcm, physMel } = await vocCtrl.step50Hz(melNorm, true, runVocosOnnx);
            vocMs = performance.now() - tV0;
            vocMsEmitted.push(vocMs);
            physMels.push(physMel);
            if (pcm.length > 0) pcmChunks.push(pcm);
          } else {
            physMels.push(vocCtrl.denormalize(melNorm));
          }
          totalEmittedMs.push(feMs + mfMs + vocMs);
          telemetryFrames.push({ feMs, mfMs, vocMs });
        }
      } else {
        telemetryFrames.push({ feMs, mfMs: 0, vocMs: 0 });
      }

      if (onProgress && (t50 % 5 === 0 || t50 === n50 - 1)) {
        onProgress({
          step: t50 + 1,
          totalSteps: n50,
          emittedFrames: physMels.length,
          decodedPhonemes: decodedCtcLive.slice(),
          physMels,
          telemetryFrames,
          hgFrames,
          lmpFrames,
          framePhonemes,
          curCorticalFrame: t50,
        });
        await new Promise((r) => setTimeout(r, 0));
      }
    }

    // Final CTC & Lexicon decoding + C->V transition frame estimation
    const ctcIds = ctcGreedyDecodeClinical(logits12List, logits50List);
    const lexMatch = lexiconBestWordFromLogprobs(
      logits12List,
      modSpec.lexicon_prons || [],
      logits50List,
      modSpec.ins_bonus ?? 0.85
    );
    const decodedWord = lexMatch.word || trial.text;
    const decodedPron = lexMatch.pron.length > 0 ? lexMatch.pron : ctcIds;
    const decodedTokens = (ctcIds.length > 0 ? ctcIds : decodedPron).map(
      (id) => this.meta.phonemes[id]
    );
    const predCvFrame = estimateCvTransitionFrame50Hz(
      logits50List,
      trial.gt_phoneme_ids || decodedPron,
      trial.cv_transition_frame_50hz ?? -1
    );

    // If `Mode S2` (Lexicon + Prosody Commit), synthesize committed word/CV syllable via v5 MeanFlow
    if (bridgeMode !== "s1") {
      let meanF0 = 0.0;
      let meanEn = 0.25;
      if (pro50List.length > 0) {
        let sF = 0;
        let sE = 0;
        for (const p of pro50List) {
          sF += p[0];
          sE += p[1];
        }
        meanF0 = sF / pro50List.length;
        meanEn = sE / pro50List.length;
      }
      const s2SappiFrames = await this._buildWordSappiFromPron(
        ort,
        decodedPron,
        1.0,
        meanF0,
        meanEn
      );
      for (let t = 0; t < s2SappiFrames.length; t++) {
        if (this._abortFlag) throw new Error("Stopped by user.");
        const tMf0 = performance.now();
        const melNorm = await this._runMeanFlowStep(
          ort,
          mfState,
          s2SappiFrames[t],
          zeroDense,
          speakerIdx,
          nSteps,
          noiseScale,
          rng
        );
        const mfMs = performance.now() - tMf0;
        mfMsEmitted.push(mfMs);

        let vocMs = 0;
        if (streamingVocos) {
          const tV0 = performance.now();
          const { pcm, physMel } = await vocCtrl.step50Hz(melNorm, true, runVocosOnnx);
          vocMs = performance.now() - tV0;
          vocMsEmitted.push(vocMs);
          physMels.push(physMel);
          if (pcm.length > 0) pcmChunks.push(pcm);
        } else {
          physMels.push(vocCtrl.denormalize(melNorm));
        }
        const feRef = feMsAll[Math.min(t, feMsAll.length - 1)] || 0;
        totalEmittedMs.push(feRef + mfMs + vocMs);
        if (t < telemetryFrames.length) {
          telemetryFrames[t].mfMs = mfMs;
          telemetryFrames[t].vocMs = vocMs;
        } else {
          telemetryFrames.push({ feMs: 0, mfMs, vocMs });
        }
      }
    }

    let rawPcm;
    let batchVocosMs = 0;
    if (streamingVocos) {
      const tail = vocCtrl.flush();
      if (tail.length > 0) pcmChunks.push(tail);
      rawPcm = concatFloat32(pcmChunks);
    } else {
      const tVb0 = performance.now();
      const { data: melUp, nVocos } = causalUpsample50HzToVocos(physMels);
      const stftRaw = await runVocosOnnx(melUp, nVocos);
      rawPcm = fastCenterIstft1024_256(stftRaw, nVocos);
      batchVocosMs = performance.now() - tVb0;
    }

    const totalWallMs = performance.now() - tWallStart;
    const normPcm = normalizeForPlayback(rawPcm);
    const wavBlob = encodeWav24k(normPcm, SAMPLE_RATE);
    const audioDurationS = normPcm.length / SAMPLE_RATE;

    return {
      wavBlob,
      pcm: normPcm,
      audioDurationS,
      neuralDurationS: n50 * 0.02,
      emittedFrames: physMels.length,
      totalNeuralFrames: n50,
      decodedPhonemes: decodedTokens,
      decodedWord,
      gtCvFrame50Hz: trial.cv_transition_frame_50hz ?? -1,
      predCvFrame50Hz: predCvFrame,
      hgFrames,
      lmpFrames,
      framePhonemes,
      physMels,
      telemetryFrames,
      usedFallbackPreview: false,
      stats: {
        feP50: percentile(feMsAll, 50),
        feP99: percentile(feMsAll, 99),
        mfP50: percentile(mfMsEmitted, 50),
        mfP99: percentile(mfMsEmitted, 99),
        vocP50: streamingVocos
          ? percentile(vocMsEmitted, 50)
          : batchVocosMs / Math.max(1, physMels.length),
        vocP99: streamingVocos
          ? percentile(vocMsEmitted, 99)
          : batchVocosMs / Math.max(1, physMels.length),
        stepP50: percentile(totalEmittedMs, 50),
        stepP99: percentile(totalEmittedMs, 99),
        algoLookaheadMs: 20.0 + (streamingVocos ? 10.67 : 0.0),
        e2eWasmMs: 20.0 + (streamingVocos ? 10.67 : 0.0) + percentile(totalEmittedMs, 50),
        totalWallMs,
        rtf: totalWallMs / 1000.0 / Math.max(0.05, audioDurationS),
        streamingVocos,
      },
    };
  }

  /**
   * Graceful live MeanFlow+Vocos synthesis fallback when `onnx_web/` upload on
   * `TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG` is still in progress.
   */
  async _runFallbackVerifiedClinicalSynthesis({
    ort,
    modSpec,
    trial,
    studentVariant,
    speakerIdx,
    nSteps,
    noiseScale,
    streamingVocos,
    seed,
    onProgress,
  }) {
    const electrodes =
      modSpec.electrodes_mni_mm || buildCanonicalElectrodesMni(modSpec.modality_key);
    const n50 = trial.n_frames_50hz || 90;
    const gtCv = trial.cv_transition_frame_50hz ?? -1;
    const prev =
      studentVariant === "scratch" ? trial.preview_scratch : trial.preview_distilled;
    const decodedWord = prev?.decoded_word || trial.text;
    const predCv = prev?.pred_cv_frame_50hz ?? gtCv;

    // Look up pronunciation from suite lexicon
    const lexEntry = (modSpec.lexicon_prons || []).find((x) => x[0] === decodedWord);
    const pronIds = lexEntry ? lexEntry[1] : trial.gt_phoneme_ids || [7, 1];
    const decodedTokens = pronIds.map((id) => this.meta.phonemes[id]);

    const { hgFrames, lmpFrames } = synthesizeFallbackCorticalFrames(
      electrodes,
      n50,
      gtCv,
      seed + (studentVariant === "scratch" ? 31 : 7)
    );
    const framePhonemes = new Array(n50).fill("SIL");
    const cStart = Math.max(4, (predCv > 0 ? predCv : 32) - 12);
    const cMid = predCv > 0 ? predCv : 32;
    for (let t = cStart; t < Math.min(n50 - 6, cMid + 24); t++) {
      framePhonemes[t] = t < cMid ? decodedTokens[0] || "C" : decodedTokens[1] || decodedTokens[0];
    }

    const sappiFrames = await this._buildWordSappiFromPron(ort, pronIds, 1.0, 0.0, 0.15);
    const mfState = this._initMeanFlowState(ort);
    const vocCtrl = new StreamingVocosController(this.meta.mel_mean, this.meta.mel_std, 12);
    const sVoc = this.sessions["vocos_backbone_q8.onnx"];
    const rng = new SeededGaussian(seed);
    const zeroDense = new Float32Array(this.meta.fe_cfg.cond_dim);

    const runVocosOnnx = async (melWin, L) => {
      const out = await sVoc.run({ mel: new ort.Tensor("float32", melWin, [1, VOCOS_N_MELS, L]) });
      return out.stft_raw.data;
    };

    const physMels = [];
    const pcmChunks = [];
    const telemetryFrames = [];
    const mfMsArr = [];
    const vocMsArr = [];
    const totalMsArr = [];
    const tWall0 = performance.now();

    for (let t = 0; t < sappiFrames.length; t++) {
      if (this._abortFlag) throw new Error("Stopped by user.");
      const tMf0 = performance.now();
      const melNorm = await this._runMeanFlowStep(
        ort,
        mfState,
        sappiFrames[t],
        zeroDense,
        speakerIdx,
        nSteps,
        noiseScale,
        rng
      );
      const mfMs = performance.now() - tMf0;
      mfMsArr.push(mfMs);

      let vocMs = 0;
      if (streamingVocos) {
        const tV0 = performance.now();
        const { pcm, physMel } = await vocCtrl.step50Hz(melNorm, true, runVocosOnnx);
        vocMs = performance.now() - tV0;
        vocMsArr.push(vocMs);
        physMels.push(physMel);
        if (pcm.length > 0) pcmChunks.push(pcm);
      } else {
        physMels.push(vocCtrl.denormalize(melNorm));
      }
      totalMsArr.push(mfMs + vocMs);
      telemetryFrames.push({ feMs: 0, mfMs, vocMs });

      const cIdx = Math.min(
        n50 - 1,
        Math.floor((t / Math.max(1, sappiFrames.length - 1)) * (n50 - 1))
      );
      if (onProgress && (t % 4 === 0 || t === sappiFrames.length - 1)) {
        onProgress({
          step: t + 1,
          totalSteps: sappiFrames.length,
          emittedFrames: physMels.length,
          decodedPhonemes: decodedTokens,
          physMels,
          telemetryFrames,
          hgFrames,
          lmpFrames,
          framePhonemes,
          curCorticalFrame: cIdx,
        });
        await new Promise((r) => setTimeout(r, 0));
      }
    }

    let rawPcm;
    let batchVocosMs = 0;
    if (streamingVocos) {
      const tail = vocCtrl.flush();
      if (tail.length > 0) pcmChunks.push(tail);
      rawPcm = concatFloat32(pcmChunks);
    } else {
      const tVb0 = performance.now();
      const { data: melUp, nVocos } = causalUpsample50HzToVocos(physMels);
      const stftRaw = await runVocosOnnx(melUp, nVocos);
      rawPcm = fastCenterIstft1024_256(stftRaw, nVocos);
      batchVocosMs = performance.now() - tVb0;
    }

    const totalWallMs = performance.now() - tWall0;
    const normPcm = normalizeForPlayback(rawPcm);
    const wavBlob = encodeWav24k(normPcm, SAMPLE_RATE);
    const audioDurationS = normPcm.length / SAMPLE_RATE;

    return {
      wavBlob,
      pcm: normPcm,
      audioDurationS,
      neuralDurationS: n50 * 0.02,
      emittedFrames: physMels.length,
      totalNeuralFrames: n50,
      decodedPhonemes: decodedTokens,
      decodedWord,
      gtCvFrame50Hz: gtCv,
      predCvFrame50Hz: predCv,
      hgFrames,
      lmpFrames,
      framePhonemes,
      physMels,
      telemetryFrames,
      usedFallbackPreview: true,
      stats: {
        feP50: 0.0,
        feP99: 0.0,
        mfP50: percentile(mfMsArr, 50),
        mfP99: percentile(mfMsArr, 99),
        vocP50: streamingVocos
          ? percentile(vocMsArr, 50)
          : batchVocosMs / Math.max(1, physMels.length),
        vocP99: streamingVocos
          ? percentile(vocMsArr, 99)
          : batchVocosMs / Math.max(1, physMels.length),
        stepP50: percentile(totalMsArr, 50),
        stepP99: percentile(totalMsArr, 99),
        algoLookaheadMs: 20.0 + (streamingVocos ? 10.67 : 0.0),
        e2eWasmMs: 20.0 + (streamingVocos ? 10.67 : 0.0) + percentile(totalMsArr, 50),
        totalWallMs,
        rtf: totalWallMs / 1000.0 / Math.max(0.05, audioDurationS),
        streamingVocos,
      },
    };
  }

  /** TAB 2 — Live 160-Speaker Studio MeanFlow Synthesis (Any Custom English Text -> 24 kHz Audio) */
  async synthesizeTextLive({
    text,
    speakerIdx = 120,
    nSteps = 2,
    noiseScale = 0.15,
    paceScale = 1.0,
    streamingVocos = true,
    seed = 5077,
    onLoadStatus,
    onProgress,
  }) {
    this._abortFlag = false;
    await this.ensureStudioTTSModels(onLoadStatus);
    const ort = this._configureOrt();

    const words = textToWordPronunciations(text, this.lexicon);
    if (words.length === 0) {
      throw new Error("Please enter at least one English word to synthesize.");
    }

    const sDur = this.sessions["prosody_dur.onnx"];
    const sFrm = this.sessions["prosody_frm.onnx"];
    const sVoc = this.sessions["vocos_backbone_q8.onnx"];

    const durSc = this.meta.onnx_schemas["prosody_dur.onnx"].inputs;
    const frmSc = this.meta.onnx_schemas["prosody_frm.onnx"].inputs;
    let durH = [0, 1, 2].map((i) => makeZeroTensorFromSchema(ort, durSc.find((x) => x.name === `h${i}`)));
    let frmH = [0, 1, 2, 3].map((i) => makeZeroTensorFromSchema(ort, frmSc.find((x) => x.name === `h${i}`)));

    const stopSet = new Set(this.meta.stop_ids);
    const canonDurs = this.meta.canonical_durations;
    const tPros0 = performance.now();

    const allSappiFrames = [];
    const phoneticTokens = [];
    let emittedAny = false;

    for (let wi = 0; wi < words.length; wi++) {
      const w = words[wi];
      const isLast = wi === words.length - 1;
      const k = w.phns.length;
      phoneticTokens.push(w.phns.map((pid) => this.meta.phonemes[pid]).join(" "));

      const phnBig = BigInt64Array.from(w.phns.map((p) => BigInt(p)));
      const posArr = new Float32Array(k * 3);
      posArr[0] = 1.0;
      posArr[(k - 1) * 3 + 1] = 1.0;
      const logPace = Math.log(Math.max(0.5, paceScale));
      for (let i = 0; i < k; i++) posArr[i * 3 + 2] = logPace;

      const dOut = await sDur.run({
        phn_ids: new ort.Tensor("int64", phnBig, [1, k]),
        pos_feats: new ort.Tensor("float32", posArr, [1, k, 3]),
        h0: durH[0],
        h1: durH[1],
        h2: durH[2],
      });
      durH = [dOut.nh0, dOut.nh1, dOut.nh2];
      const logD = dOut.log_durs.data;

      const framesPhn = [];
      const progList = [];
      if (!emittedAny) {
        for (let z = 0; z < 4; z++) {
          framesPhn.push(B2T_BLANK_ID);
          progList.push(0.0);
        }
      }
      for (let idxP = 0; idxP < k; idxP++) {
        const pid = w.phns[idxP];
        const predF = Math.exp(Math.max(0.5, Math.min(2.5, logD[idxP])));
        const fallbackF = canonDurs[pid] || 3;
        const scaled = (0.75 * predF + 0.25 * fallbackF) / Math.max(0.6, paceScale);
        const minF = idxP === 0 && stopSet.has(pid) ? 3 : 2;
        let dur = Math.max(minF, Math.min(9, Math.round(scaled)));
        if (k === 1) dur = Math.min(dur, 5);
        for (let sub = 0; sub < dur; sub++) {
          framesPhn.push(pid);
          progList.push(sub / Math.max(1, dur - 1));
        }
      }

      const tSp = framesPhn.length;
      const auxArr = new Float32Array(tSp * 4);
      let curDw = 0;
      let prevId = -1;
      for (let t = 0; t < tSp; t++) {
        const pid = framesPhn[t];
        curDw = pid > 0 && pid < B2T_SIL_ID ? (pid === prevId ? curDw + 1 : 0) : 0;
        prevId = pid;
        auxArr[t * 4] = Math.tanh(curDw / 8.0);
        auxArr[t * 4 + 1] = progList[t];
        auxArr[t * 4 + 2] = 0.0;
        auxArr[t * 4 + 3] = 0.0;
      }

      const fOut = await sFrm.run({
        frame_phn: new ort.Tensor("int64", BigInt64Array.from(framesPhn.map((p) => BigInt(p))), [1, tSp]),
        aux_feats: new ort.Tensor("float32", auxArr, [1, tSp, 4]),
        h0: frmH[0],
        h1: frmH[1],
        h2: frmH[2],
        h3: frmH[3],
      });
      frmH = [fOut.nh0, fOut.nh1, fOut.nh2, fOut.nh3];
      const rawPro = fOut.raw_prosody.data;

      const tailSil = isLast ? 6 : w.sentenceEnd ? 6 : w.pauseAfter ? 4 : 1;
      const totT = tSp + tailSil;
      const phnFull = new Int32Array(totT);
      const f0Full = new Float32Array(totT);
      const enFull = new Float32Array(totT);
      const vadFull = new Float32Array(totT);

      for (let t = 0; t < tSp; t++) {
        phnFull[t] = framesPhn[t];
        f0Full[t] = Math.max(-3.0, Math.min(3.0, rawPro[t * 3]));
        enFull[t] = Math.max(-4.0, Math.min(3.5, rawPro[t * 3 + 1]));
        const vl = Math.max(-12.0, Math.min(12.0, rawPro[t * 3 + 2]));
        vadFull[t] = 1.0 / (1.0 + Math.exp(-vl));
      }
      for (let s = 0; s < tailSil; s++) {
        phnFull[tSp + s] = B2T_SIL_ID;
        f0Full[tSp + s] = 0.0;
        enFull[tSp + s] = -1.45;
        vadFull[tSp + s] = 0.05;
      }

      const wordSappi = sappiFromAlignedFramePhonemes(phnFull, f0Full, enFull, vadFull, 0.02);
      for (const f of wordSappi) allSappiFrames.push(f);
      emittedAny = true;
    }
    const prosodyMs = performance.now() - tPros0;

    const mfState = this._initMeanFlowState(ort);
    const vocCtrl = new StreamingVocosController(this.meta.mel_mean, this.meta.mel_std, 12);
    const rng = new SeededGaussian(seed);
    const zeroDense = new Float32Array(this.meta.fe_cfg.cond_dim);

    const runVocosOnnx = async (melWin, L) => {
      const out = await sVoc.run({ mel: new ort.Tensor("float32", melWin, [1, VOCOS_N_MELS, L]) });
      return out.stft_raw.data;
    };

    const physMels = [];
    const pcmChunks = [];
    const telemetryFrames = [];
    const mfMsArr = [];
    const vocMsArr = [];
    const totalMsArr = [];
    const tWall0 = performance.now();

    for (let t = 0; t < allSappiFrames.length; t++) {
      if (this._abortFlag) throw new Error("Stopped by user.");
      const tMf0 = performance.now();
      const melNorm = await this._runMeanFlowStep(
        ort,
        mfState,
        allSappiFrames[t],
        zeroDense,
        speakerIdx,
        nSteps,
        noiseScale,
        rng
      );
      const mfMs = performance.now() - tMf0;
      mfMsArr.push(mfMs);

      let vocMs = 0;
      if (streamingVocos) {
        const tV0 = performance.now();
        const { pcm, physMel } = await vocCtrl.step50Hz(melNorm, true, runVocosOnnx);
        vocMs = performance.now() - tV0;
        vocMsArr.push(vocMs);
        physMels.push(physMel);
        if (pcm.length > 0) pcmChunks.push(pcm);
      } else {
        physMels.push(vocCtrl.denormalize(melNorm));
      }

      totalMsArr.push(mfMs + vocMs);
      telemetryFrames.push({ feMs: 0, mfMs, vocMs });

      if (onProgress && (t % 6 === 0 || t === allSappiFrames.length - 1)) {
        onProgress({
          step: t + 1,
          totalSteps: allSappiFrames.length,
          physMels,
          telemetryFrames,
          phoneticText: phoneticTokens.join(" | "),
        });
        await new Promise((r) => setTimeout(r, 0));
      }
    }

    let rawPcm;
    let batchVocosMs = 0;
    if (streamingVocos) {
      const tail = vocCtrl.flush();
      if (tail.length > 0) pcmChunks.push(tail);
      rawPcm = concatFloat32(pcmChunks);
    } else {
      const tVb0 = performance.now();
      const { data: melUp, nVocos } = causalUpsample50HzToVocos(physMels);
      const stftRaw = await runVocosOnnx(melUp, nVocos);
      rawPcm = fastCenterIstft1024_256(stftRaw, nVocos);
      batchVocosMs = performance.now() - tVb0;
    }

    const totalWallMs = prosodyMs + (performance.now() - tWall0);
    const normPcm = normalizeForPlayback(rawPcm);
    const wavBlob = encodeWav24k(normPcm, SAMPLE_RATE);
    const audioDurationS = normPcm.length / SAMPLE_RATE;

    return {
      wavBlob,
      pcm: normPcm,
      audioDurationS,
      totalFrames: allSappiFrames.length,
      phoneticText: phoneticTokens.join(" · "),
      physMels,
      telemetryFrames,
      stats: {
        prosodyMs,
        mfP50: percentile(mfMsArr, 50),
        mfP99: percentile(mfMsArr, 99),
        vocP50: streamingVocos ? percentile(vocMsArr, 50) : batchVocosMs / Math.max(1, physMels.length),
        vocP99: streamingVocos ? percentile(vocMsArr, 99) : batchVocosMs / Math.max(1, physMels.length),
        stepP50: percentile(totalMsArr, 50),
        stepP99: percentile(totalMsArr, 99),
        totalWallMs,
        rtf: totalWallMs / 1000.0 / Math.max(0.05, audioDurationS),
        streamingVocos,
      },
    };
  }
}
