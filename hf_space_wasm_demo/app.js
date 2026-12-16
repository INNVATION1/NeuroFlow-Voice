/**
 * NeuroFlow-Voice v5.1 — Interactive 3-Modality Static Space Controller
 */
import { CorticalMni3DViewer, renderLatencyChart, renderSpectrogram } from "./dsp.js";
import { NeuroFlowWebEngine } from "./engine.js";

const engine = new NeuroFlowWebEngine();
let activeModality = "t15_utah"; // "t15_utah" | "angrick_50words" | "bouchard_EC2"
let studentVariant = "distilled"; // "distilled" | "scratch"
let bridgeMode = "s2"; // "s2" | "s1"
let selectedTrialIdx = 0;
let b2vSteps = 2;
let studioSteps = 2;
let isRunning = false;
let b2vAudioUrl = null;
let studioAudioUrl = null;
let corticalViewer = null;
let lastTotalNeuralFrames = 0;
let animFrameId = null;

const $ = (id) => document.getElementById(id);

function showError(msg) {
  const el = $("global-error");
  if (!msg) {
    el.style.display = "none";
    el.textContent = "";
  } else {
    el.style.display = "block";
    el.textContent = `Error: ${msg}`;
  }
}

function setRunningState(active, prefix) {
  isRunning = active;
  $("b2v-run").disabled = active;
  $("studio-run").disabled = active;
  $("b2v-stop").disabled = !(active && prefix === "b2v");
  $("studio-stop").disabled = !(active && prefix === "studio");
}

function updateProgress(prefix, text, pct) {
  $(`${prefix}-status`).textContent = text;
  const clamped = Math.max(0, Math.min(100, pct));
  $(`${prefix}-pct`).textContent = `${Math.round(clamped)}%`;
  $(`${prefix}-bar`).style.width = `${clamped.toFixed(1)}%`;
}

function populateSpeakers(meta) {
  const spkIds = meta.speaker_ids || [];
  const f0Map = meta.speaker_median_f0_hz || {};
  const goldenF = meta.golden_female_idx ?? meta.golden_female_spk_idx ?? 120;
  const goldenM = meta.golden_male_idx ?? meta.golden_male_spk_idx ?? 142;

  const curated = [
    { idx: goldenF, label: `Female #${spkIds[goldenF]} (Golden)` },
    { idx: goldenM, label: `Male #${spkIds[goldenM]} (Golden)` },
    { idx: 141, label: `Female #${spkIds[141] || "8123"} (Prior)` },
    { idx: 154, label: `Male #${spkIds[154] || "8630"} (Prior)` },
  ].filter((c) => c.idx >= 0 && c.idx < spkIds.length);

  for (const prefix of ["b2v", "studio"]) {
    const sel = $(`${prefix}-speaker`);
    sel.innerHTML = "";
    spkIds.forEach((sid, idx) => {
      const f0 = f0Map[String(idx)];
      const f0Tag = f0 ? ` · ${Math.round(f0)} Hz (${f0 >= 165 ? "F" : "M"})` : "";
      const goldenTag =
        idx === goldenF ? " ★ Golden Female" : idx === goldenM ? " ★ Golden Male" : "";
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = `[${String(idx).padStart(3, "0")}] Speaker #${sid}${f0Tag}${goldenTag}`;
      sel.appendChild(opt);
    });
    sel.value = String(goldenF);

    const presetRow = $(`${prefix}-spk-presets`);
    presetRow.innerHTML = "";
    curated.forEach((c) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip" + (c.idx === goldenF ? " active" : "");
      btn.textContent = c.label;
      btn.dataset.idx = String(c.idx);
      btn.addEventListener("click", () => {
        sel.value = String(c.idx);
        presetRow.querySelectorAll(".chip").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
      });
      presetRow.appendChild(btn);
    });

    sel.addEventListener("change", () => {
      const cur = sel.value;
      presetRow.querySelectorAll(".chip").forEach((b) => {
        b.classList.toggle("active", b.dataset.idx === cur);
      });
    });
  }
}

function getActiveTrials() {
  if (activeModality === "t15_utah") {
    return engine.manifest?.trials || [];
  }
  return engine.clinicalManifest?.modalities?.[activeModality]?.trials || [];
}

function updateModePill() {
  if (activeModality === "t15_utah") {
    const usePacer = $("b2v-pacer").checked;
    $("b2v-mode-pill").textContent =
      `T15 Utah · Mode S1-Dense · ${b2vSteps}-Step · ${usePacer ? "Pacer ON" : "Raw"}`;
  } else {
    const varLbl = studentVariant === "distilled" ? "UBM-Distilled v5.1" : "From-Scratch";
    const brLbl = bridgeMode === "s2" ? "Mode S2 Lexicon" : "Mode S1-Dense Zero-LM";
    $("b2v-mode-pill").textContent = `${varLbl} · ${brLbl} · ${b2vSteps}-Step`;
  }
}

function populateTrialsForActiveModality() {
  const listEl = $("b2v-trial-list");
  listEl.innerHTML = "";
  const trials = getActiveTrials();
  selectedTrialIdx = 0;

  if (activeModality === "t15_utah") {
    $("b2v-card-heading").textContent = "1. Unseen T15 Intracortical Trials";
    $("b2v-ch-badge").textContent = "256-ch · 100 Hz";
    $("b2v-trial-label").textContent = "Select real held-out test trial (Dryad CC0)";
    $("b2v-clinical-controls").style.display = "none";
    $("b2v-decoded-word-row").style.display = "none";
    $("cortical-sub-pill").textContent =
      "Canonical Left Precentral Gyrus Template (v6v / M1 / 55b / d6v) · 256 Utah Contacts";
    $("cortical-cv-badge").textContent = "";
    corticalViewer.setModality("t15_utah");
  } else {
    const modSpec = engine.clinicalManifest?.modalities?.[activeModality];
    const isAls = activeModality === "angrick_50words";
    $("b2v-card-heading").textContent = isAls
      ? "1. CortiCom ALS 128-ch ECoG Trials"
      : "1. UCSF Bouchard 256-ch vSMC Trials";
    $("b2v-ch-badge").textContent = isAls ? "128-ch 4mm · 50 Hz" : "256-ch 4mm · 50 Hz";
    $("b2v-trial-label").textContent = isAls
      ? "Held-out ALS 50-word test trials (OSF s9juc · CC-BY 4.0)"
      : "Held-out vSMC CV syllable test trials (DANDI 000019 · C→V annotated)";
    $("b2v-clinical-controls").style.display = "block";
    $("b2v-decoded-word-row").style.display = "flex";
    $("b2v-decoded-word").textContent = "—";
    $("cortical-sub-pill").textContent =
      modSpec?.coordinate_space_label ||
      (isAls
        ? "Canonical Left-vSMC Planar 2x8x8 Grid Template (mm, 4 mm 2D local bipolar)"
        : "NWB Cortical Surface / Planar 16x16 vSMC Grid (mm, 4 mm 2D local bipolar)");
    $("cortical-cv-badge").textContent = "";
    corticalViewer.setModality(activeModality, modSpec?.electrodes_mni_mm || null, {
      coordinate_space: modSpec?.coordinate_space,
      coordinate_space_label: modSpec?.coordinate_space_label,
    });
  }

  trials.forEach((tr, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "trial-item" + (idx === 0 ? " selected" : "");
    const cvTag =
      tr.cv_transition_frame_50hz > 0
        ? ` · C→V @ ${tr.cv_transition_frame_50hz * 20}ms`
        : "";
    const kbOrMb =
      tr.bytes >= 400_000
        ? `${(tr.bytes / 1e6).toFixed(2)} MB`
        : `${Math.round((tr.bytes || 90000) / 1024)} KB`;
    btn.innerHTML = `
      <div class="t-head">
        <span>${tr.id.toUpperCase()} · ${tr.session_name}</span>
        <span>${tr.duration_s.toFixed(2)}s · ${kbOrMb}${cvTag}</span>
      </div>
      <div class="t-text">"${tr.text}"${tr.gt_phonemes_arpabet ? ` <span style="color:#94a3b8; font-size:0.75rem; font-family:var(--mono);">/${tr.gt_phonemes_arpabet}/</span>` : ""}</div>
    `;
    btn.addEventListener("click", () => {
      selectedTrialIdx = idx;
      listEl.querySelectorAll(".trial-item").forEach((b) => b.classList.remove("selected"));
      btn.classList.add("selected");
      $("b2v-gt-text").textContent = tr.gt_phonemes_arpabet
        ? `"${tr.text}"  /${tr.gt_phonemes_arpabet}/`
        : `"${tr.text}"`;
      if (tr.cv_transition_frame_50hz > 0) {
        $("cortical-cv-badge").textContent = `GT C→V: ${tr.cv_transition_frame_50hz * 20} ms`;
      } else {
        $("cortical-cv-badge").textContent = "";
      }
    });
    listEl.appendChild(btn);
  });

  if (trials.length > 0) {
    const t0 = trials[0];
    $("b2v-gt-text").textContent = t0.gt_phonemes_arpabet
      ? `"${t0.text}"  /${t0.gt_phonemes_arpabet}/`
      : `"${t0.text}"`;
    if (t0.cv_transition_frame_50hz > 0) {
      $("cortical-cv-badge").textContent = `GT C→V: ${t0.cv_transition_frame_50hz * 20} ms`;
    }
  }
  updateModePill();
}

function appendAuditRow(tbody, cells, hiIndices = [], warnIndices = []) {
  const tr = document.createElement("tr");
  cells.forEach((val, idx) => {
    const td = document.createElement("td");
    const txt = val ?? "—";
    td.textContent = txt;
    if (warnIndices.includes(idx) && String(txt).includes("COLLAPSED")) {
      td.className = "num";
      td.style.color = "#fb7185";
      td.style.fontWeight = "700";
    } else if (hiIndices.includes(idx)) {
      td.className = "hi";
    } else if (idx >= 2) {
      td.className = "num";
    }
    tr.appendChild(td);
  });
  tbody.appendChild(tr);
}

function populateAblationAuditDrawer(clinManifest, sourceKind) {
  const audit = clinManifest?.ablation_audit;
  if (!audit) return;

  const badge = $("audit-source-badge");
  const pill = $("audit-manifest-pill");
  const isVerified =
    audit.status === "v5.1_verified" || audit.status === "v5.1.1_verified";
  const isPlanB =
    Boolean(audit.has_v511_stats) ||
    audit.schema_variant === "v5.1.1_plan_b" ||
    clinManifest?.schema_version === "v5.1.1";

  if (sourceKind === "live_hf_v51" && isVerified) {
    badge.className = "badge emerald";
    badge.textContent = isPlanB
      ? "LIVE HF MANIFEST · v5.1.1 Plan B (5-Seed)"
      : "LIVE HF MANIFEST · v51_web_manifest.json";
    pill.textContent = isPlanB ? "Live v5.1.1 Plan B JSON" : "Live v5.1 Verified JSON";
  } else {
    badge.className = "badge amber";
    badge.textContent =
      sourceKind === "live_hf_v51"
        ? isPlanB
          ? "HF MANIFEST LOADED · v5.1.1"
          : "HF MANIFEST LOADED · v5.1"
        : "EMBEDDED v1 BASELINE · v5.1 upload pending";
    pill.textContent =
      sourceKind === "live_hf_v51" ? "HF Manifest Active" : "v1 Baseline (v5.1 fallback)";
  }
  $("audit-note").textContent = audit.note || "";

  const tbM1 = $("audit-tbody-m1");
  tbM1.innerHTML = "";
  for (const r of audit.m1_cumulative_ablation || []) {
    const deltaCell =
      r.p_value && r.p_value !== "—" && !String(r.delta_vs_prev || "").includes(r.p_value)
        ? `${r.delta_vs_prev ?? "—"} (${r.p_value})`
        : (r.delta_vs_prev ?? "—");
    appendAuditRow(
      tbM1,
      [
        r.suite,
        r.rung,
        r.val_score,
        r.raw_per,
        r.blank_cal_per ?? "—",
        r.text_wer,
        r.cv_mae_ms,
        deltaCell,
        r.collapse_flag ?? "—",
        r.decision,
      ],
      [3, 4, 7],
      [8]
    );
  }

  const tbSp = $("audit-tbody-spatial");
  tbSp.innerHTML = "";
  for (const r of audit.m2_spatial_pitch_scaling || []) {
    const gainCell =
      r.p_value && r.p_value !== "—" && !String(r.ubm_gain_pp || "").includes(r.p_value)
        ? `${r.ubm_gain_pp ?? "—"} (${r.p_value})`
        : (r.ubm_gain_pp ?? "—");
    const noteCell =
      r.collapse_flag &&
      r.collapse_flag !== "—" &&
      !String(r.cv_mae_ms || "").includes(r.collapse_flag)
        ? `${r.cv_mae_ms ?? "—"} · ${r.collapse_flag}`
        : (r.cv_mae_ms ?? "—");
    appendAuditRow(
      tbSp,
      [r.cohort, r.pitch, r.scratch_per, r.ubm_per, gainCell, noteCell],
      [3, 4],
      [5]
    );
  }

  const tbM2a = $("audit-tbody-m2a");
  tbM2a.innerHTML = "";
  for (const r of audit.m2_multicohort_15brain || []) {
    const gainCell =
      r.p_value && r.p_value !== "—" && !String(r.gain || "").includes(r.p_value)
        ? `${r.gain ?? "—"} (${r.p_value})`
        : (r.gain ?? "—");
    appendAuditRow(
      tbM2a,
      [r.heldout_brain, r.budget, r.b0_or_scratch, r.ubm_distilled, gainCell],
      [3, 4],
      [4]
    );
  }

  const tbQ8 = $("audit-tbody-q8");
  tbQ8.innerHTML = "";
  for (const r of audit.m3_q8_parity || []) {
    appendAuditRow(
      tbQ8,
      [r.model, r.fp32_mb, r.q8_mb, r.cpu_p50_ms, r.future_leak, r.parity_delta],
      [2, 4]
    );
  }
}

function wireAudioToCortical50FpsSync() {
  const audioEl = $("b2v-audio");
  const tick = () => {
    if (!audioEl.paused && !audioEl.ended && lastTotalNeuralFrames > 1 && audioEl.duration > 0.02) {
      const ratio = Math.max(0, Math.min(1, audioEl.currentTime / audioEl.duration));
      const fIdx = Math.min(
        lastTotalNeuralFrames - 1,
        Math.floor(ratio * (lastTotalNeuralFrames - 1))
      );
      corticalViewer.setFrame(fIdx);
      animFrameId = requestAnimationFrame(tick);
    } else {
      animFrameId = null;
    }
  };

  audioEl.addEventListener("play", () => {
    if (animFrameId) cancelAnimationFrame(animFrameId);
    animFrameId = requestAnimationFrame(tick);
  });
  audioEl.addEventListener("pause", () => {
    if (animFrameId) cancelAnimationFrame(animFrameId);
    animFrameId = null;
  });
  audioEl.addEventListener("ended", () => {
    if (animFrameId) cancelAnimationFrame(animFrameId);
    animFrameId = null;
  });
  audioEl.addEventListener("timeupdate", () => {
    if (audioEl.paused && lastTotalNeuralFrames > 1 && audioEl.duration > 0.02) {
      const ratio = Math.max(0, Math.min(1, audioEl.currentTime / audioEl.duration));
      corticalViewer.setFrame(Math.round(ratio * (lastTotalNeuralFrames - 1)));
    }
  });
}

function wireControls() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(btn.dataset.tab).classList.add("active");
    });
  });

  // 3-Modality Cortical Switcher
  $("b2v-modality-switcher").querySelectorAll(".mod-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (isRunning) return;
      activeModality = btn.dataset.mod;
      $("b2v-modality-switcher")
        .querySelectorAll(".mod-btn")
        .forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      populateTrialsForActiveModality();
    });
  });

  // Clinical Student Variant Toggle (UBM-Distilled v5.1 vs From-Scratch)
  $("b2v-variant-seg").querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () => {
      studentVariant = b.dataset.variant;
      $("b2v-variant-seg").querySelectorAll("button").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      updateModePill();
    });
  });

  // Clinical Voice Synthesis Bridge Toggle (Mode S2 vs Mode S1-Dense)
  $("b2v-bridge-seg").querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () => {
      bridgeMode = b.dataset.bridge;
      $("b2v-bridge-seg").querySelectorAll("button").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      updateModePill();
    });
  });

  // Ablation Audit Drawer Toggle & Sub-tabs
  const toggleDrawer = (forceOpen = null) => {
    const dr = $("v51-audit-drawer");
    const btn = $("audit-drawer-btn");
    const willOpen = forceOpen !== null ? forceOpen : !dr.classList.contains("open");
    dr.classList.toggle("open", willOpen);
    btn.classList.toggle("open", willOpen);
  };
  $("audit-drawer-btn").addEventListener("click", () => toggleDrawer());
  $("audit-close-btn").addEventListener("click", () => toggleDrawer(false));
  $("audit-tabs").querySelectorAll(".audit-tab").forEach((tb) => {
    tb.addEventListener("click", () => {
      $("audit-tabs").querySelectorAll(".audit-tab").forEach((x) => x.classList.remove("active"));
      document.querySelectorAll(".audit-pane").forEach((p) => p.classList.remove("active"));
      tb.classList.add("active");
      $(tb.dataset.apane).classList.add("active");
    });
  });

  $("cortical-reset-btn").addEventListener("click", () => corticalViewer.resetView());

  $("b2v-steps-seg").querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () => {
      b2vSteps = Number(b.dataset.steps);
      $("b2v-steps-seg").querySelectorAll("button").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      updateModePill();
    });
  });
  $("studio-steps-seg").querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () => {
      studioSteps = Number(b.dataset.steps);
      $("studio-steps-seg").querySelectorAll("button").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
    });
  });

  $("b2v-pacer").addEventListener("change", updateModePill);

  $("b2v-ns").addEventListener("input", (e) => {
    $("b2v-ns-val").textContent = Number(e.target.value).toFixed(2);
  });
  $("studio-ns").addEventListener("input", (e) => {
    $("studio-ns-val").textContent = Number(e.target.value).toFixed(2);
  });
  $("studio-pace").addEventListener("input", (e) => {
    $("studio-pace-val").textContent = `${Number(e.target.value).toFixed(2)}×`;
  });

  $("studio-text-presets").querySelectorAll(".chip").forEach((c) => {
    c.addEventListener("click", () => {
      $("studio-text").value = c.dataset.txt;
    });
  });

  $("b2v-stop").addEventListener("click", () => engine.requestStop());
  $("studio-stop").addEventListener("click", () => engine.requestStop());
  $("b2v-run").addEventListener("click", runBrainToVoice);
  $("studio-run").addEventListener("click", runStudioTTS);
}

async function runBrainToVoice() {
  if (isRunning) return;
  showError("");
  const trials = getActiveTrials();
  const trial = trials[selectedTrialIdx];
  if (!trial) {
    showError("Demo trials metadata not loaded yet.");
    return;
  }

  setRunningState(true, "b2v");
  $("b2v-gt-text").textContent = trial.gt_phonemes_arpabet
    ? `"${trial.text}"  /${trial.gt_phonemes_arpabet}/`
    : `"${trial.text}"`;
  $("b2v-ctc-stream").textContent = "Initializing neural frontend & MeanFlow WASM graphs...";
  if (activeModality !== "t15_utah") {
    $("b2v-decoded-word").textContent = "Decoding...";
  }
  const specCanvas = $("b2v-spec");
  const latCanvas = $("b2v-lat");
  renderSpectrogram(specCanvas, []);
  renderLatencyChart(latCanvas, []);

  const speakerIdx = Number($("b2v-speaker").value || 120);
  const noiseScale = Math.max(0.15, Number($("b2v-ns").value || 0.15));
  const usePacer = $("b2v-pacer").checked;
  const streamingVocos = $("b2v-stream-vocos").checked;
  updateModePill();

  const onLoadStatus = (st) => {
    const mbTxt = `${st.loadedMB.toFixed(1)} / ${st.totalMB.toFixed(1)} MB`;
    updateProgress("b2v", `${st.label} (${mbTxt})`, st.pct * 0.45);
  };

  const onProgress = (p) => {
    const pct = 45 + (p.step / Math.max(1, p.totalSteps)) * 55;
    updateProgress(
      "b2v",
      `Streaming 50 Hz frame ${p.step}/${p.totalSteps} (emitted ${p.emittedFrames}f)...`,
      pct
    );
    $("b2v-ctc-stream").textContent =
      p.decodedPhonemes.length > 0 ? p.decodedPhonemes.join(" ") : "(listening for speech onset...)";
    renderSpectrogram(specCanvas, p.physMels);
    renderLatencyChart(latCanvas, p.telemetryFrames, 20.0);
    if (p.hgFrames && p.hgFrames.length > 0) {
      corticalViewer.setTrialTrajectory({
        hgFrames: p.hgFrames,
        lmpFrames: p.lmpFrames || [],
        framePhonemes: p.framePhonemes || [],
        totalFrames: p.hgFrames.length,
        gtCvFrame: trial.cv_transition_frame_50hz ?? -1,
        predCvFrame: -1,
        curFrame: p.curCorticalFrame ?? p.step - 1,
      });
    }
  };

  try {
    const res =
      activeModality === "t15_utah"
        ? await engine.decodeBrainToVoiceLive({
            trial,
            speakerIdx,
            nSteps: b2vSteps,
            noiseScale,
            usePacer,
            streamingVocos,
            onLoadStatus,
            onProgress,
          })
        : await engine.decodeClinicalECoGLive({
            modalityKey: activeModality,
            trial,
            studentVariant,
            bridgeMode,
            speakerIdx,
            nSteps: b2vSteps,
            noiseScale,
            usePacer,
            streamingVocos,
            onLoadStatus,
            onProgress,
          });

    lastTotalNeuralFrames = res.totalNeuralFrames || res.hgFrames?.length || 0;
    corticalViewer.setTrialTrajectory({
      hgFrames: res.hgFrames || [],
      lmpFrames: res.lmpFrames || [],
      framePhonemes: res.framePhonemes || [],
      totalFrames: lastTotalNeuralFrames,
      gtCvFrame: res.gtCvFrame50Hz,
      predCvFrame: res.predCvFrame50Hz,
      curFrame: res.gtCvFrame50Hz > 0 ? res.gtCvFrame50Hz : Math.floor(lastTotalNeuralFrames * 0.4),
    });

    if (res.gtCvFrame50Hz > 0 && res.predCvFrame50Hz > 0) {
      const errMs = Math.abs(res.predCvFrame50Hz - res.gtCvFrame50Hz) * 20;
      $("cortical-cv-badge").textContent =
        `GT C→V: ${res.gtCvFrame50Hz * 20}ms · Pred: ${res.predCvFrame50Hz * 20}ms (|Δ|=${errMs}ms)`;
    } else if (res.gtCvFrame50Hz > 0) {
      $("cortical-cv-badge").textContent = `GT C→V: ${res.gtCvFrame50Hz * 20}ms`;
    }

    if (activeModality !== "t15_utah") {
      const matchOk =
        (res.decodedWord || "").trim().toLowerCase() === (trial.text || "").trim().toLowerCase();
      const varBadge = studentVariant === "distilled" ? "[UBM-Distilled v5.1]" : "[From-Scratch]";
      $("b2v-decoded-word").style.color = matchOk ? "#34d399" : "#f59e0b";
      $("b2v-decoded-word").textContent =
        `"${res.decodedWord}" ${matchOk ? "✓ Exact Match" : "≠ GT"} ${varBadge}`;
    }

    if (b2vAudioUrl) URL.revokeObjectURL(b2vAudioUrl);
    b2vAudioUrl = URL.createObjectURL(res.wavBlob);
    const audioEl = $("b2v-audio");
    audioEl.src = b2vAudioUrl;
    const dl = $("b2v-download");
    dl.href = b2vAudioUrl;
    dl.download = `neuroflow_${activeModality}_${trial.id}_${studentVariant}_${b2vSteps}step_spk${engine.meta.speaker_ids[speakerIdx]}.wav`;
    dl.classList.remove("disabled");

    $("b2v-ctc-stream").textContent = res.decodedPhonemes.join(" ");
    renderSpectrogram(specCanvas, res.physMels);
    renderLatencyChart(latCanvas, res.telemetryFrames, 20.0);

    const s = res.stats;
    $("b2v-m-fe").textContent = res.usedFallbackPreview ? "v1 Cached" : `${s.feP50.toFixed(1)} ms`;
    $("b2v-m-fe99").textContent = res.usedFallbackPreview
      ? "onnx_web pending"
      : `P99: ${s.feP99.toFixed(1)} ms`;
    $("b2v-m-mf").textContent = `${s.mfP50.toFixed(1)} ms`;
    $("b2v-m-mf99").textContent = `P99: ${s.mfP99.toFixed(1)} ms`;
    $("b2v-m-voc").textContent = `${s.vocP50.toFixed(1)} ms`;
    $("b2v-m-voc99").textContent = s.streamingVocos
      ? `P99: ${s.vocP99.toFixed(1)} ms`
      : "Batch avg/f";
    $("b2v-m-step").textContent = `${s.stepP50.toFixed(1)} / ${s.stepP99.toFixed(1)} ms`;
    $("b2v-m-e2e").textContent = `WASM E2E: ${s.e2eWasmMs.toFixed(1)} ms`;
    $("b2v-m-rtf").textContent = `${s.rtf.toFixed(2)}×`;
    $("b2v-m-dur").textContent = `${res.audioDurationS.toFixed(2)}s (${res.emittedFrames}f)`;

    const fallbackNote = res.usedFallbackPreview
      ? " · v5.1 Q8 ONNX upload pending (synthesized verified decoded output live via MeanFlow)"
      : "";
    updateProgress(
      "b2v",
      `Done in ${(s.totalWallMs / 1000).toFixed(2)}s · ${res.emittedFrames} audio frames${fallbackNote}`,
      100
    );
  } catch (err) {
    console.error(err);
    showError(err?.message || String(err));
    updateProgress("b2v", `Stopped: ${err?.message || err}`, 0);
  } finally {
    setRunningState(false, "b2v");
  }
}

async function runStudioTTS() {
  if (isRunning) return;
  showError("");
  const text = $("studio-text").value.trim();
  if (!text) {
    showError("Please type an English sentence first.");
    return;
  }

  setRunningState(true, "studio");
  $("studio-phn-out").textContent = "Loading Prosody + MeanFlow + Vocos WASM graphs...";
  const specCanvas = $("studio-spec");
  const latCanvas = $("studio-lat");
  renderSpectrogram(specCanvas, []);
  renderLatencyChart(latCanvas, []);

  const speakerIdx = Number($("studio-speaker").value || 120);
  const noiseScale = Math.max(0.15, Number($("studio-ns").value || 0.15));
  const paceScale = Number($("studio-pace").value || 1.0);
  const streamingVocos = $("studio-stream-vocos").checked;

  try {
    const res = await engine.synthesizeTextLive({
      text,
      speakerIdx,
      nSteps: studioSteps,
      noiseScale,
      paceScale,
      streamingVocos,
      onLoadStatus: (st) => {
        const mbTxt = `${st.loadedMB.toFixed(1)} / ${st.totalMB.toFixed(1)} MB`;
        updateProgress("studio", `${st.label} (${mbTxt})`, st.pct * 0.45);
      },
      onProgress: (p) => {
        const pct = 45 + (p.step / Math.max(1, p.totalSteps)) * 55;
        updateProgress("studio", `Synthesizing 50 Hz frame ${p.step}/${p.totalSteps}...`, pct);
        $("studio-phn-out").textContent = p.phoneticText;
        renderSpectrogram(specCanvas, p.physMels);
        renderLatencyChart(latCanvas, p.telemetryFrames, 20.0);
      },
    });

    if (studioAudioUrl) URL.revokeObjectURL(studioAudioUrl);
    studioAudioUrl = URL.createObjectURL(res.wavBlob);
    const audioEl = $("studio-audio");
    audioEl.src = studioAudioUrl;
    const dl = $("studio-download");
    dl.href = studioAudioUrl;
    dl.download = `neuroflow_v5_studio_${studioSteps}step_spk${engine.meta.speaker_ids[speakerIdx]}.wav`;
    dl.classList.remove("disabled");

    $("studio-phn-out").textContent = res.phoneticText;
    renderSpectrogram(specCanvas, res.physMels);
    renderLatencyChart(latCanvas, res.telemetryFrames, 20.0);

    const s = res.stats;
    $("studio-m-pros").textContent = `${s.prosodyMs.toFixed(1)} ms`;
    $("studio-m-mf").textContent = `${s.mfP50.toFixed(1)} ms`;
    $("studio-m-mf99").textContent = `P99: ${s.mfP99.toFixed(1)} ms`;
    $("studio-m-voc").textContent = `${s.vocP50.toFixed(1)} ms`;
    $("studio-m-voc99").textContent = s.streamingVocos ? `P99: ${s.vocP99.toFixed(1)} ms` : "Batch avg/f";
    $("studio-m-step").textContent = `${s.stepP50.toFixed(1)} / ${s.stepP99.toFixed(1)} ms`;
    $("studio-m-frames").textContent = `Frames: ${res.totalFrames}`;
    $("studio-m-rtf").textContent = `${s.rtf.toFixed(2)}×`;
    $("studio-m-dur").textContent = `Audio: ${res.audioDurationS.toFixed(2)}s`;

    updateProgress(
      "studio",
      `Done in ${(s.totalWallMs / 1000).toFixed(2)}s · ${res.audioDurationS.toFixed(2)}s @ 24 kHz`,
      100
    );
  } catch (err) {
    console.error(err);
    showError(err?.message || String(err));
    updateProgress("studio", `Stopped: ${err?.message || err}`, 0);
  } finally {
    setRunningState(false, "studio");
  }
}

async function boot() {
  corticalViewer = new CorticalMni3DViewer(
    $("b2v-cortical-3d"),
    $("b2v-cortical-tooltip"),
    (scrubFrame) => {
      const audioEl = $("b2v-audio");
      if (audioEl.duration > 0.02 && lastTotalNeuralFrames > 1) {
        audioEl.currentTime =
          (scrubFrame / Math.max(1, lastTotalNeuralFrames - 1)) * audioEl.duration;
      }
    }
  );
  wireControls();
  wireAudioToCortical50FpsSync();
  renderSpectrogram($("b2v-spec"), []);
  renderLatencyChart($("b2v-lat"), []);
  renderSpectrogram($("studio-spec"), []);
  renderLatencyChart($("studio-lat"), []);

  try {
    const { meta, clinicalManifest, clinicalManifestSource } = await engine.initMetadata();
    populateSpeakers(meta);
    populateAblationAuditDrawer(clinicalManifest, clinicalManifestSource);
    populateTrialsForActiveModality();
  } catch (err) {
    console.error(err);
    showError(`Failed to initialize metadata from Hugging Face Hub: ${err?.message || err}`);
  }
}

boot();
