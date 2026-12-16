/**
 * NeuroFlow-Voice v5 — Bit-Exact Browser DSP, ISTFT, SAPPI & Audio Utilities
 * Mirrors Python reference implementations in `neuroflow.vocoder.spaces` and `neuroflow.sappi.interface`.
 */

export const SAMPLE_RATE = 24000;
export const SAMPLES_PER_50HZ_FRAME = 480;
export const VOCOS_HOP = 256;
export const VOCOS_N_FFT = 1024;
export const VOCOS_HALF = 513;
export const VOCOS_N_MELS = 100;
export const B2T_NUM_PHONEMES = 41;
export const B2T_BLANK_ID = 0;
export const B2T_SIL_ID = 40;
export const SAPPI_DIM = 45;

/** Exact IEEE-754 little-endian float16 buffer -> Float32Array */
export function f16BufferToFloat32(buffer) {
  const u16 = new Uint16Array(buffer);
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i];
    const s = (h & 0x8000) ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const f = h & 0x03ff;
    if (e === 0) {
      out[i] = f === 0 ? (s < 0 ? -0.0 : 0.0) : s * Math.pow(2, -14) * (f / 1024);
    } else if (e === 31) {
      out[i] = f === 0 ? s * Infinity : NaN;
    } else {
      out[i] = s * Math.pow(2, e - 15) * (1 + f / 1024);
    }
  }
  return out;
}

/** Deterministic Mulberry32 PRNG + Box-Muller standard normal generator */
export class SeededGaussian {
  constructor(seed = 5077) {
    this._state = seed >>> 0;
    this._spare = null;
  }
  nextUniform() {
    let t = (this._state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  nextNormal() {
    if (this._spare !== null) {
      const v = this._spare;
      this._spare = null;
      return v;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-12) u = this.nextUniform();
    v = this.nextUniform();
    const r = Math.sqrt(-2.0 * Math.log(u));
    const th = 2.0 * Math.PI * v;
    this._spare = r * Math.sin(th);
    return r * Math.cos(th);
  }
  fillNormal(arr, scale = 1.0) {
    for (let i = 0; i < arr.length; i++) {
      arr[i] = this.nextNormal() * scale;
    }
    return arr;
  }
}

// Precomputed 1024-pt radix-2 FFT bit-reversal table, twiddles, and periodic Hann window
const BIT_REV_1024 = new Uint16Array(VOCOS_N_FFT);
for (let i = 0; i < VOCOS_N_FFT; i++) {
  let x = i;
  let r = 0;
  for (let b = 0; b < 10; b++) {
    r = (r << 1) | (x & 1);
    x >>= 1;
  }
  BIT_REV_1024[i] = r;
}

const COS_TWID = new Float64Array(VOCOS_N_FFT / 2);
const SIN_TWID = new Float64Array(VOCOS_N_FFT / 2);
for (let k = 0; k < VOCOS_N_FFT / 2; k++) {
  const ang = (2.0 * Math.PI * k) / VOCOS_N_FFT; // +2pi for IFFT
  COS_TWID[k] = Math.cos(ang);
  SIN_TWID[k] = Math.sin(ang);
}

export const HANN_1024 = new Float32Array(VOCOS_N_FFT);
export const HANN_SQ_1024 = new Float32Array(VOCOS_N_FFT);
for (let n = 0; n < VOCOS_N_FFT; n++) {
  const w = 0.5 - 0.5 * Math.cos((2.0 * Math.PI * n) / VOCOS_N_FFT); // torch.hann_window(1024, periodic=True)
  HANN_1024[n] = w;
  HANN_SQ_1024[n] = w * w;
}

const XFADE_IN_256 = new Float32Array(VOCOS_HOP);
const XFADE_OUT_256 = new Float32Array(VOCOS_HOP);
for (let i = 0; i < VOCOS_HOP; i++) {
  const r = 0.5 - 0.5 * Math.cos((Math.PI * i) / (VOCOS_HOP - 1));
  XFADE_IN_256[i] = r;
  XFADE_OUT_256[i] = 1.0 - r;
}

const _fftRe = new Float64Array(VOCOS_N_FFT);
const _fftIm = new Float64Array(VOCOS_N_FFT);

/**
 * Exact 1024-pt real inverse FFT matching `np.fft.irfft(spec_513, n=1024)`.
 * Input: `magPhase` slice of length 1026 (`[0..512]` log-mag, `[513..1025]` phase).
 * Writes 1024 real samples into `outFrame` (pre-multiplied by `HANN_1024`).
 */
export function irfft1024Windowed(stftData, frameOffset, outFrame) {
  const N = VOCOS_N_FFT;
  const half = VOCOS_HALF;
  const m0 = Math.min(Math.exp(stftData[frameOffset]), 100.0);
  const p0 = stftData[frameOffset + half];
  _fftRe[BIT_REV_1024[0]] = m0 * Math.cos(p0);
  _fftIm[BIT_REV_1024[0]] = 0.0;

  const mN2 = Math.min(Math.exp(stftData[frameOffset + 512]), 100.0);
  const pN2 = stftData[frameOffset + half + 512];
  _fftRe[BIT_REV_1024[512]] = mN2 * Math.cos(pN2);
  _fftIm[BIT_REV_1024[512]] = 0.0;

  for (let k = 1; k < 512; k++) {
    const mag = Math.min(Math.exp(stftData[frameOffset + k]), 100.0);
    const ph = stftData[frameOffset + half + k];
    const re = mag * Math.cos(ph);
    const im = mag * Math.sin(ph);
    const i1 = BIT_REV_1024[k];
    const i2 = BIT_REV_1024[N - k];
    _fftRe[i1] = re;
    _fftIm[i1] = im;
    _fftRe[i2] = re;
    _fftIm[i2] = -im;
  }

  for (let size = 2; size <= N; size <<= 1) {
    const halfSize = size >> 1;
    const step = N / size;
    for (let start = 0; start < N; start += size) {
      let twIdx = 0;
      for (let j = 0; j < halfSize; j++) {
        const u = start + j;
        const v = u + halfSize;
        const wr = COS_TWID[twIdx];
        const wi = SIN_TWID[twIdx];
        const vr = _fftRe[v];
        const vi = _fftIm[v];
        const tr = wr * vr - wi * vi;
        const ti = wr * vi + wi * vr;
        _fftRe[v] = _fftRe[u] - tr;
        _fftIm[v] = _fftIm[u] - ti;
        _fftRe[u] += tr;
        _fftIm[u] += ti;
        twIdx += step;
      }
    }
  }

  const invN = 1.0 / N;
  for (let n = 0; n < N; n++) {
    outFrame[n] = _fftRe[n] * invN * HANN_1024[n];
  }
}

/**
 * Exact JS mirror of `_fast_center_istft_1024_256(stft_raw_l1026, hann_win)`.
 * Input: `stftData` Float32Array of shape `[nFrames, 1026]` flattened.
 */
export function fastCenterIstft1024_256(stftData, nFrames) {
  if (nFrames <= 0) return new Float32Array(0);
  const fullLen = (nFrames - 1) * VOCOS_HOP + VOCOS_N_FFT;
  const ola = new Float32Array(fullLen);
  const env = new Float32Array(fullLen);
  const frameBuf = new Float32Array(VOCOS_N_FFT);

  for (let m = 0; m < nFrames; m++) {
    irfft1024Windowed(stftData, m * 1026, frameBuf);
    const s = m * VOCOS_HOP;
    for (let n = 0; n < VOCOS_N_FFT; n++) {
      ola[s + n] += frameBuf[n];
      env[s + n] += HANN_SQ_1024[n];
    }
  }

  const trimStart = VOCOS_N_FFT >> 1;
  const outLen = fullLen - VOCOS_N_FFT;
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const denom = env[trimStart + i] > 1e-8 ? env[trimStart + i] : 1e-8;
    let v = ola[trimStart + i] / denom;
    if (v > 0.99) v = 0.99;
    else if (v < -0.99) v = -0.99;
    out[i] = v;
  }
  return out;
}

/**
 * Strictly causal 15:8 linear upsampling from 50 Hz `melFrames` (`Float32Array[]` of len 100)
 * to Vocos 93.75 Hz channel-first `Float32Array` of shape `[1, 100, nVocos]`.
 */
export function causalUpsample50HzToVocos(melFrames) {
  const t50 = melFrames.length;
  if (t50 === 0) return { data: new Float32Array(0), nVocos: 0 };
  const totalSamples = t50 * SAMPLES_PER_50HZ_FRAME;
  const nVocos = Math.floor(totalSamples / VOCOS_HOP);
  const out = new Float32Array(VOCOS_N_MELS * nVocos);

  for (let m = 0; m < nVocos; m++) {
    const samplePos = m * VOCOS_HOP;
    const tCurr = Math.min(t50 - 1, Math.floor(samplePos / SAMPLES_PER_50HZ_FRAME));
    const tPrev = Math.max(0, tCurr - 1);
    const alpha = (samplePos - tCurr * SAMPLES_PER_50HZ_FRAME) / SAMPLES_PER_50HZ_FRAME;
    const oneMinus = 1.0 - alpha;
    const yPrev = melFrames[tPrev];
    const yCurr = melFrames[tCurr];
    for (let c = 0; c < VOCOS_N_MELS; c++) {
      out[c * nVocos + m] = oneMinus * yPrev[c] + alpha * yCurr[c];
    }
  }
  return { data: out, nVocos };
}

/** Stateful streaming Vocos OLA controller matching `StreamingVocosSynthesizer` */
export class StreamingVocosController {
  constructor(melMean, melStd, historyVocosFrames = 12) {
    this.melMean = melMean;
    this.melStd = melStd;
    this.historyVocosFrames = Math.max(6, historyVocosFrames);
    this.reset();
  }
  reset() {
    this.frame50Idx = 0;
    this.vocosEmitted = 0;
    this.prevMel50 = null;
    this.melCtx = [];
    this.overlapTail = null;
  }
  denormalize(melNorm100) {
    const out = new Float32Array(VOCOS_N_MELS);
    for (let i = 0; i < VOCOS_N_MELS; i++) {
      out[i] = melNorm100[i] * this.melStd[i] + this.melMean[i];
    }
    return out;
  }
  async step50Hz(melFrame100, isNormalized, runVocosOnnx) {
    const curr = isNormalized ? this.denormalize(melFrame100) : new Float32Array(melFrame100);
    const prev = this.prevMel50 === null ? curr : this.prevMel50;
    const t = this.frame50Idx;
    const endSamples = (t + 1) * SAMPLES_PER_50HZ_FRAME;
    const targetTotal = Math.floor(endSamples / VOCOS_HOP);
    const newFrames = [];

    while (this.vocosEmitted < targetTotal) {
      const samplePos = this.vocosEmitted * VOCOS_HOP;
      let alpha = (samplePos - t * SAMPLES_PER_50HZ_FRAME) / SAMPLES_PER_50HZ_FRAME;
      if (alpha < 0) alpha = 0;
      else if (alpha > 1) alpha = 1;
      const oneMinus = 1.0 - alpha;
      const interp = new Float32Array(VOCOS_N_MELS);
      for (let c = 0; c < VOCOS_N_MELS; c++) {
        interp[c] = oneMinus * prev[c] + alpha * curr[c];
      }
      newFrames.push(interp);
      this.vocosEmitted += 1;
    }

    this.prevMel50 = curr;
    this.frame50Idx += 1;

    const k = newFrames.length;
    if (k === 0) return { pcm: new Float32Array(0), physMel: curr };

    if (this.melCtx.length === 0) {
      for (let i = 0; i < this.historyVocosFrames; i++) {
        this.melCtx.push(newFrames[0]);
      }
    }
    for (let i = 0; i < k; i++) this.melCtx.push(newFrames[i]);
    const maxKeep = this.historyVocosFrames + k;
    if (this.melCtx.length > maxKeep) {
      this.melCtx = this.melCtx.slice(this.melCtx.length - maxKeep);
    }

    const L = this.melCtx.length;
    const melWin = new Float32Array(VOCOS_N_MELS * L);
    for (let c = 0; c < VOCOS_N_MELS; c++) {
      const rowOff = c * L;
      for (let m = 0; m < L; m++) {
        melWin[rowOff + m] = this.melCtx[m][c];
      }
    }

    const stftRaw = await runVocosOnnx(melWin, L);
    const wavWin = fastCenterIstft1024_256(stftRaw, L);

    if (this.overlapTail === null) {
      this.overlapTail = wavWin.slice(wavWin.length - VOCOS_HOP);
      if (k === 1) return { pcm: new Float32Array(0), physMel: curr };
      return {
        pcm: wavWin.slice(wavWin.length - k * VOCOS_HOP, wavWin.length - VOCOS_HOP),
        physMel: curr,
      };
    }

    const need = (k + 1) * VOCOS_HOP;
    const tailSeg = wavWin.slice(wavWin.length - need);
    const midLen = need - 2 * VOCOS_HOP;
    const outPcm = new Float32Array(VOCOS_HOP + midLen);
    for (let i = 0; i < VOCOS_HOP; i++) {
      outPcm[i] = XFADE_OUT_256[i] * this.overlapTail[i] + XFADE_IN_256[i] * tailSeg[i];
    }
    if (midLen > 0) {
      outPcm.set(tailSeg.subarray(VOCOS_HOP, VOCOS_HOP + midLen), VOCOS_HOP);
    }
    this.overlapTail = tailSeg.slice(tailSeg.length - VOCOS_HOP);
    return { pcm: outPcm, physMel: curr };
  }
  flush() {
    if (this.overlapTail === null) return new Float32Array(0);
    const t = this.overlapTail;
    this.overlapTail = null;
    return t;
  }
}

/** Exact JS mirror of `FrameSyncSAPPIStream.step_50hz_refined` */
export class FrameSyncSAPPIStreamJS {
  constructor() {
    this.reset();
  }
  reset() {
    this.sPrev = new Float32Array(B2T_NUM_PHONEMES);
    this.sPrev[B2T_BLANK_ID] = 1.0;
    this.prevArgmax = -1;
    this.dwellCount = 0;
  }
  step50HzRefined(phnLogits41, proRaw3) {
    let maxV = -Infinity;
    for (let i = 0; i < B2T_NUM_PHONEMES; i++) {
      if (phnLogits41[i] > maxV) maxV = phnLogits41[i];
    }
    const pt = new Float32Array(B2T_NUM_PHONEMES);
    let sumExp = 0;
    for (let i = 0; i < B2T_NUM_PHONEMES; i++) {
      const e = Math.exp(phnLogits41[i] - maxV);
      pt[i] = e;
      sumExp += e;
    }
    const invSum = 1.0 / sumExp;
    for (let i = 0; i < B2T_NUM_PHONEMES; i++) pt[i] *= invSum;

    const pBlank = pt[0];
    const oneMinusBlank = 1.0 - pBlank;
    let bestId = 0;
    let bestP = -1;
    for (let i = 0; i < B2T_NUM_PHONEMES; i++) {
      const v = oneMinusBlank * pt[i] + pBlank * this.sPrev[i];
      this.sPrev[i] = v;
      if (v > bestP) {
        bestP = v;
        bestId = i;
      }
    }

    const isSpeech = bestId > 0 && bestId < B2T_SIL_ID;
    if (isSpeech) {
      this.dwellCount = bestId === this.prevArgmax ? this.dwellCount + 1 : 0;
    } else {
      this.dwellCount = 0;
    }
    this.prevArgmax = bestId;

    const sappi = new Float32Array(SAPPI_DIM);
    sappi.set(this.sPrev, 0);
    sappi[41] = Math.tanh(this.dwellCount / 8.0);
    sappi[42] = Math.max(-4.5, Math.min(4.5, proRaw3[0]));
    sappi[43] = Math.max(-4.5, Math.min(4.5, proRaw3[1]));
    sappi[44] = 1.0 / (1.0 + Math.exp(-Math.max(-20, Math.min(20, proRaw3[2]))));
    return sappi;
  }
}

/** Exact JS mirror of `DysarthricRefractoryPacer` */
export class DysarthricRefractoryPacerJS {
  constructor(stopIds, maxStopFrames = 3, maxSpeechFrames = 5, maxSilFrames = 3) {
    this.stopSet = new Set(stopIds);
    this.maxStop = Math.max(1, maxStopFrames);
    this.maxSpeech = Math.max(1, maxSpeechFrames);
    this.maxSil = Math.max(1, maxSilFrames);
    this.reset();
  }
  reset() {
    this.prevInPhn = -1;
    this.inRunLen = 0;
    this.prevOutPhn = -1;
    this.outDwell = 0;
  }
  _capFor(pid) {
    if (pid === B2T_BLANK_ID || pid === B2T_SIL_ID) return this.maxSil;
    if (this.stopSet.has(pid)) return this.maxStop;
    return this.maxSpeech;
  }
  step(sappi45) {
    let pid = 0;
    let best = -1;
    for (let i = 0; i < B2T_NUM_PHONEMES; i++) {
      if (sappi45[i] > best) {
        best = sappi45[i];
        pid = i;
      }
    }
    if (pid === this.prevInPhn) {
      this.inRunLen += 1;
    } else {
      this.prevInPhn = pid;
      this.inRunLen = 1;
    }
    if (this.inRunLen > this._capFor(pid)) {
      return { emit: false, sappi: sappi45, pid };
    }
    const out = new Float32Array(sappi45);
    if (pid > 0 && pid < B2T_SIL_ID) {
      this.outDwell = pid === this.prevOutPhn ? this.outDwell + 1 : 0;
    } else {
      this.outDwell = 0;
    }
    this.prevOutPhn = pid;
    out[41] = Math.tanh(this.outDwell / 8.0);
    return { emit: true, sappi: out, pid };
  }
}

/** Exact JS mirror of `sappi_from_aligned_frame_phonemes` */
export function sappiFromAlignedFramePhonemes(phnIds, f0Arr, enArr, vadArr, labelSmoothing = 0.02) {
  const T = phnIds.length;
  const eps = Math.min(Math.max(labelSmoothing, 0.0), 0.25);
  const offVal = eps / (B2T_NUM_PHONEMES - 1);
  const onVal = 1.0 - eps;
  const frames = [];
  let curDwell = 0;
  let prevId = -1;
  for (let t = 0; t < T; t++) {
    const pid = Math.max(0, Math.min(B2T_NUM_PHONEMES - 1, phnIds[t]));
    const v = new Float32Array(SAPPI_DIM);
    v.fill(offVal, 0, B2T_NUM_PHONEMES);
    v[pid] = onVal;
    if (pid > 0 && pid < B2T_SIL_ID) {
      curDwell = pid === prevId ? curDwell + 1 : 0;
    } else {
      curDwell = 0;
    }
    prevId = pid;
    v[41] = Math.tanh(curDwell / 8.0);
    v[42] = Math.max(-3.5, Math.min(3.5, f0Arr[t]));
    v[43] = Math.max(-5.0, Math.min(5.0, enArr[t]));
    v[44] = Math.max(0.0, Math.min(1.0, vadArr[t]));
    frames.push(v);
  }
  return frames;
}

const OOV_DIGRAPHS = [
  ["tion", [30, 3, 23]], ["sion", [39, 3, 23]], ["ch", [8]], ["sh", [30]],
  ["th", [32]], ["ph", [14]], ["ng", [24]], ["qu", [20, 36]], ["ck", [20]],
  ["ee", [18]], ["ea", [18]], ["oo", [34]], ["ou", [5]], ["ow", [25]],
  ["ai", [13]], ["ay", [13]], ["oi", [26]], ["oy", [26]], ["au", [4]], ["aw", [4]],
  ["er", [12]], ["ir", [12]], ["ur", [12]], ["ar", [1, 28]], ["or", [4, 28]],
];
const OOV_SINGLE = {
  a: [2], b: [7], c: [20], d: [9], e: [11], f: [14], g: [15], h: [16],
  i: [17], j: [19], k: [20], l: [21], m: [22], n: [23], o: [1], p: [27],
  q: [20], r: [28], s: [29], t: [31], u: [3], v: [35], w: [36], x: [20, 29],
  y: [37], z: [38],
};

export function fallbackG2P(word) {
  const w = word.toLowerCase().replace(/[^a-z]/g, "");
  if (!w) return [];
  const out = [];
  let i = 0;
  while (i < w.length) {
    let matched = false;
    for (const [dg, ids] of OOV_DIGRAPHS) {
      if (w.startsWith(dg, i)) {
        out.push(...ids);
        i += dg.length;
        matched = true;
        break;
      }
    }
    if (matched) continue;
    const ch = w[i];
    if (ch === "e" && i === w.length - 1 && out.length >= 2) {
      i += 1;
      continue;
    }
    if (OOV_SINGLE[ch]) out.push(...OOV_SINGLE[ch]);
    i += 1;
  }
  return out.length > 0 ? out : [3];
}

export function textToWordPronunciations(text, lexicon) {
  const cleaned = text
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[^\w\s',.!?;:-]/g, " ")
    .trim();
  if (!cleaned) return [];
  const rawTokens = cleaned.split(/\s+/);
  const words = [];
  for (const tok of rawTokens) {
    const hasPauseAfter = /[,;:]$/.test(tok);
    const isSentenceEnd = /[.!?]$/.test(tok);
    const norm = tok.replace(/^[^a-zA-Z0-9']+|[^a-zA-Z0-9']+$/g, "").toLowerCase();
    if (!norm) continue;
    let phns = lexicon[norm];
    if (!phns && norm.includes("-")) {
      phns = [];
      for (const part of norm.split("-")) {
        if (!part) continue;
        phns.push(...(lexicon[part] || fallbackG2P(part)));
      }
    }
    if (!phns) {
      if (norm.endsWith("s") && lexicon[norm.slice(0, -1)]) {
        phns = [...lexicon[norm.slice(0, -1)], 38];
      } else if (norm.endsWith("ing") && lexicon[norm.slice(0, -3)]) {
        phns = [...lexicon[norm.slice(0, -3)], 17, 24];
      } else {
        phns = fallbackG2P(norm);
      }
    }
    words.push({
      word: norm,
      phns: phns.filter((p) => p > 0 && p < B2T_SIL_ID),
      pauseAfter: hasPauseAfter,
      sentenceEnd: isSentenceEnd,
    });
  }
  return words.filter((w) => w.phns.length > 0);
}

export function concatFloat32(chunks) {
  let total = 0;
  for (const c of chunks) total += c.length;
  const out = new Float32Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

export function normalizeForPlayback(pcm) {
  if (pcm.length === 0) return pcm;
  let sumSq = 0;
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i];
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  const rms = Math.sqrt(sumSq / pcm.length);
  if (rms < 1e-6 || peak < 1e-6) return pcm;
  const targetRms = 0.125;
  const gain = Math.min(targetRms / rms, 0.94 / peak, 3.5);
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) {
    let v = pcm[i] * gain;
    if (v > 0.98) v = 0.98;
    else if (v < -0.98) v = -0.98;
    out[i] = v;
  }
  return out;
}

export function encodeWav24k(samples, sampleRate = SAMPLE_RATE) {
  const n = samples.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const view = new DataView(buf);
  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + n * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, n * 2, true);

  let off = 44;
  for (let i = 0; i < n; i++) {
    let s = samples[i];
    if (s > 1) s = 1;
    else if (s < -1) s = -1;
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    off += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

export function percentile(arr, p) {
  if (!arr.length) return 0;
  const s = Float64Array.from(arr).sort();
  const idx = Math.min(s.length - 1, Math.max(0, Math.floor((p / 100) * (s.length - 1))));
  return s[idx];
}

const COLORMAP_LUT = (() => {
  const stops = [
    [0.0, [9, 11, 20]],
    [0.2, [28, 22, 68]],
    [0.42, [98, 28, 115]],
    [0.65, [196, 62, 108]],
    [0.84, [246, 148, 72]],
    [1.0, [252, 245, 186]],
  ];
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const x = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (x >= stops[k][0] && x <= stops[k + 1][0]) {
        s0 = stops[k];
        s1 = stops[k + 1];
        break;
      }
    }
    const f = s1[0] > s0[0] ? (x - s0[0]) / (s1[0] - s0[0]) : 0;
    lut[i * 3] = Math.round(s0[1][0] + f * (s1[1][0] - s0[1][0]));
    lut[i * 3 + 1] = Math.round(s0[1][1] + f * (s1[1][1] - s0[1][1]));
    lut[i * 3 + 2] = Math.round(s0[1][2] + f * (s1[1][2] - s0[1][2]));
  }
  return lut;
})();

export function renderSpectrogram(canvas, physMelFrames) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.fillStyle = "#090b14";
  ctx.fillRect(0, 0, W, H);
  if (!physMelFrames || physMelFrames.length === 0) {
    ctx.fillStyle = "#64748b";
    ctx.font = "12px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText("Waiting for live Mel frames...", 14, H / 2);
    return;
  }

  const T = physMelFrames.length;
  const img = ctx.createImageData(W, H);
  const d = img.data;
  const minVal = -9.5;
  const maxVal = 1.5;
  const invSpan = 255.0 / (maxVal - minVal);

  for (let x = 0; x < W; x++) {
    const tIdx = Math.min(T - 1, Math.floor((x / W) * T));
    const frame = physMelFrames[tIdx];
    for (let y = 0; y < H; y++) {
      const mIdx = Math.min(VOCOS_N_MELS - 1, Math.floor(((H - 1 - y) / H) * VOCOS_N_MELS));
      let c = Math.round((frame[mIdx] - minVal) * invSpan);
      if (c < 0) c = 0;
      else if (c > 255) c = 255;
      const p = (y * W + x) * 4;
      d[p] = COLORMAP_LUT[c * 3];
      d[p + 1] = COLORMAP_LUT[c * 3 + 1];
      d[p + 2] = COLORMAP_LUT[c * 3 + 2];
      d[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  ctx.fillStyle = "rgba(9,11,20,0.68)";
  ctx.fillRect(6, 6, 146, 20);
  ctx.fillStyle = "#e2e8f0";
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText(`100-Mel · ${T}f (${(T * 0.02).toFixed(2)}s)`, 12, 20);
}

export function renderLatencyChart(canvas, telemetryFrames, budgetMs = 20.0) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.fillStyle = "#0b101d";
  ctx.fillRect(0, 0, W, H);
  if (!telemetryFrames || telemetryFrames.length === 0) {
    ctx.fillStyle = "#64748b";
    ctx.font = "12px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText("Per-frame WASM latency breakdown will stream here...", 14, H / 2);
    return;
  }

  const padL = 40;
  const padR = 12;
  const padT = 22;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  let maxMs = budgetMs * 1.4;
  for (const f of telemetryFrames) {
    const tot = (f.feMs || 0) + (f.mfMs || 0) + (f.vocMs || 0);
    if (tot > maxMs) maxMs = tot * 1.15;
  }

  ctx.strokeStyle = "rgba(148,163,184,0.14)";
  ctx.lineWidth = 1;
  for (let g = 0; g <= 3; g++) {
    const yVal = (maxMs * g) / 3;
    const y = padT + plotH - (yVal / maxMs) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText(`${Math.round(yVal)}ms`, 4, y + 3);
  }

  const N = telemetryFrames.length;
  const barW = Math.max(1.5, plotW / Math.max(1, N));
  for (let i = 0; i < N; i++) {
    const f = telemetryFrames[i];
    const x = padL + (i / Math.max(1, N)) * plotW;
    let curY = padT + plotH;

    const segs = [
      [f.feMs || 0, "#38bdf8"],
      [f.mfMs || 0, "#34d399"],
      [f.vocMs || 0, "#f59e0b"],
    ];
    for (const [ms, col] of segs) {
      if (ms <= 0) continue;
      const h = (ms / maxMs) * plotH;
      curY -= h;
      ctx.fillStyle = col;
      ctx.fillRect(x, curY, Math.max(1, barW - 0.5), h);
    }
  }

  const yBudget = padT + plotH - (budgetMs / maxMs) * plotH;
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = "#fb7185";
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.moveTo(padL, yBudget);
  ctx.lineTo(W - padR, yBudget);
  ctx.stroke();
  ctx.restore();
  ctx.fillStyle = "#fda4af";
  ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText("20 ms frame hop", W - 104, Math.max(14, yBudget - 4));

  const legend = [
    ["#38bdf8", "Frontend"],
    ["#34d399", "MeanFlow"],
    ["#f59e0b", "Vocos"],
  ];
  let lx = padL;
  for (const [col, label] of legend) {
    ctx.fillStyle = col;
    ctx.fillRect(lx, 6, 8, 8);
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText(label, lx + 12, 14);
    lx += 74;
  }
}

// ============================================================================
// v5.1 Clinical iEEG Causal Decoding & 50 FPS 3D Cortical Grid / Stereotactic Heatmap
// ============================================================================

export function logAddExp(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const hi = a > b ? a : b;
  const lo = a > b ? b : a;
  return hi + Math.log1p(Math.exp(lo - hi));
}

/**
 * Exact JS mirror of `_fuse_12_and_50_logits(logits_12_5hz, logits_50hz, w_50=0.30)`
 * from `neuroflow.ubm_ieeg.pipeline_runner`.
 */
export function fuse12And50Logits(logits12List, logits50List, w50 = 0.30) {
  if (!logits50List || logits50List.length < 4 || !logits12List || logits12List.length === 0) {
    return logits12List || [];
  }
  const nP = Math.min(logits12List.length, Math.floor(logits50List.length / 4));
  if (nP <= 0) return logits12List;
  const out = logits12List.map((row) => Float32Array.from(row));
  const oneMinus = 1.0 - w50;
  for (let p = 0; p < nP; p++) {
    const f0 = logits50List[p * 4];
    const f1 = logits50List[p * 4 + 1];
    const f2 = logits50List[p * 4 + 2];
    const f3 = logits50List[p * 4 + 3];
    const dst = out[p];
    for (let c = 1; c < B2T_NUM_PHONEMES; c++) {
      const mean50 = 0.25 * (f0[c] + f1[c] + f2[c] + f3[c]);
      dst[c] = oneMinus * dst[c] + w50 * mean50;
    }
  }
  return out;
}

/**
 * Exact JS mirror of `_ctc_greedy_decode` in `neuroflow.ubm_ieeg.pipeline_runner`.
 */
export function ctcGreedyDecodeClinical(logits12List, logits50Fallback = null) {
  const decoded = [];
  let prev = -1;
  for (const row of logits12List || []) {
    let bestId = 0;
    let bestV = -Infinity;
    for (let c = 0; c < B2T_NUM_PHONEMES; c++) {
      if (row[c] > bestV) {
        bestV = row[c];
        bestId = c;
      }
    }
    if (bestId > 0 && bestId < B2T_SIL_ID && bestId !== prev) {
      decoded.push(bestId);
    }
    prev = bestId;
  }
  if (decoded.length === 0 && logits50Fallback && logits50Fallback.length >= 2) {
    let curId = -1;
    let curLen = 0;
    for (const row of logits50Fallback) {
      let xi = 0;
      let bestV = -Infinity;
      for (let c = 0; c < B2T_NUM_PHONEMES; c++) {
        if (row[c] > bestV) {
          bestV = row[c];
          xi = c;
        }
      }
      if (xi === curId) {
        curLen += 1;
      } else {
        if (
          curId > 0 &&
          curId < B2T_SIL_ID &&
          curLen >= 2 &&
          (decoded.length === 0 || decoded[decoded.length - 1] !== curId)
        ) {
          decoded.push(curId);
        }
        curId = xi;
        curLen = 1;
      }
    }
    if (
      curId > 0 &&
      curId < B2T_SIL_ID &&
      curLen >= 2 &&
      (decoded.length === 0 || decoded[decoded.length - 1] !== curId)
    ) {
      decoded.push(curId);
    }
  }
  return decoded;
}

/**
 * Exact JS mirror of `_lexicon_best_word_from_logprobs` in `neuroflow.ubm_ieeg.pipeline_runner`.
 * `vocabProns`: Array of `[word, [phnId, ...]]`.
 */
export function lexiconBestWordFromLogprobs(
  logits12List,
  vocabProns,
  logits50List = null,
  insBonus = 0.85
) {
  if (!vocabProns || vocabProns.length === 0 || !logits12List || logits12List.length === 0) {
    return { word: "", pron: [] };
  }
  const fused = fuse12And50Logits(logits12List, logits50List, 0.30);
  const tSteps = fused.length;
  const lp = new Array(tSteps);
  const blankLps = new Float64Array(tSteps);

  for (let t = 0; t < tSteps; t++) {
    const row = fused[t];
    let lse = -Infinity;
    for (let c = 0; c < B2T_NUM_PHONEMES; c++) {
      lse = logAddExp(lse, row[c]);
    }
    const normRow = new Float64Array(B2T_NUM_PHONEMES);
    for (let c = 0; c < B2T_NUM_PHONEMES; c++) {
      normRow[c] = row[c] - lse;
    }
    lp[t] = normRow;
    blankLps[t] = logAddExp(normRow[0], normRow[B2T_SIL_ID]);
  }

  let bestWord = vocabProns[0][0];
  let bestPron = vocabProns[0][1];
  let bestScore = -1.0e18;

  for (const [word, pron] of vocabProns) {
    if (!pron || pron.length === 0) continue;
    const ext = [0];
    for (const pid of pron) {
      ext.push(pid, 0);
    }
    const nS = ext.length;
    const skipOk = new Uint8Array(nS);
    for (let s = 2; s < nS; s++) {
      if (ext[s] !== 0 && ext[s] !== ext[s - 2]) skipOk[s] = 1;
    }

    let alpha = new Float64Array(nS).fill(-1.0e15);
    alpha[0] = blankLps[0];
    if (nS > 1) alpha[1] = lp[0][ext[1]];

    for (let t = 1; t < tSteps; t++) {
      const nextAlpha = new Float64Array(nS);
      const rowLp = lp[t];
      const bLp = blankLps[t];
      for (let s = 0; s < nS; s++) {
        let trans = alpha[s];
        if (s >= 1) trans = logAddExp(trans, alpha[s - 1]);
        if (s >= 2 && skipOk[s]) trans = logAddExp(trans, alpha[s - 2]);
        const emit = ext[s] === 0 ? bLp : rowLp[ext[s]];
        nextAlpha[s] = emit + trans;
      }
      alpha = nextAlpha;
    }

    const endScore = nS >= 2 ? logAddExp(alpha[nS - 1], alpha[nS - 2]) : alpha[nS - 1];
    const normScore = endScore + insBonus * pron.length;
    if (normScore > bestScore) {
      bestScore = normScore;
      bestWord = word;
      bestPron = pron;
    }
  }
  return { word: bestWord, pron: bestPron, score: bestScore };
}

/**
 * Exact JS mirror of C->V transition boundary locator (`pipeline_runner.py` lines 379-393).
 */
export function estimateCvTransitionFrame50Hz(logits50List, phnIds, gtCvFrame50Hz = -1) {
  if (!logits50List || logits50List.length < 10 || !phnIds || phnIds.length < 2) {
    return -1;
  }
  const tMin = logits50List.length;
  const cId = phnIds[0];
  const vId = phnIds[1];
  const center = gtCvFrame50Hz > 0 ? gtCvFrame50Hz : Math.floor(tMin * 0.42);
  const halfWin = gtCvFrame50Hz > 0 ? 18 : Math.floor(tMin * 0.28);
  const loF = Math.max(4, center - halfWin);
  const hiF = Math.min(tMin - 4, center + halfWin);
  if (hiF <= loF) return center;

  let bestB = center;
  let bestSc = -1.0e18;
  for (let bCand = loF; bCand < hiF; bCand++) {
    let sc = 0.0;
    for (let t = Math.max(0, loF - 2); t < bCand; t++) sc += logits50List[t][cId];
    for (let t = bCand; t < Math.min(tMin, hiF + 2); t++) sc += logits50List[t][vId];
    if (sc > bestSc) {
      bestSc = sc;
      bestB = bCand;
    }
  }
  return bestB;
}

export const COORDINATE_SPACE_INFO = {
  t15_utah: {
    coordinate_space: "utah_precentral_template_mm",
    coordinate_space_label: "Canonical Left Precentral Gyrus Template (4×64 Utah, 0.4 mm pitch)",
    tooltipPrefix: "Template (mm)",
    shortTag: "Utah Template",
  },
  angrick_50words: {
    coordinate_space: "planar_2x8x8_cortical_template_mm",
    coordinate_space_label:
      "Canonical Left-vSMC Planar 2x8x8 Grid Template (mm, 4 mm 2D local bipolar)",
    tooltipPrefix: "Grid Template (mm)",
    shortTag: "2×8×8 Template",
  },
  bouchard_EC2: {
    coordinate_space: "nwb_cortical_or_planar_16x16_template_mm",
    coordinate_space_label:
      "NWB Cortical Surface / Planar 16x16 vSMC Grid (mm, 4 mm 2D local bipolar)",
    tooltipPrefix: "Cortical/Grid (mm)",
    shortTag: "NWB / 16×16 Grid",
  },
  dutch_seeg: {
    coordinate_space: "subject_native_acpc_mm",
    coordinate_space_label: "Subject-Native AC-PC Stereotactic Coordinates (mm)",
    tooltipPrefix: "Subject AC-PC (mm)",
    shortTag: "AC-PC mm",
  },
};

export function getCoordinateSpaceInfo(modalityKey, overrideMeta = null) {
  const base =
    COORDINATE_SPACE_INFO[modalityKey] ||
    (String(modalityKey || "").toLowerCase().startsWith("dutch")
      ? COORDINATE_SPACE_INFO.dutch_seeg
      : {
          coordinate_space: "cortical_template_or_acpc_mm",
          coordinate_space_label: "3D Cortical Grid / Stereotactic Heatmap (Template & AC-PC mm)",
          tooltipPrefix: "Coord (mm)",
          shortTag: "Template/AC-PC",
        });
  if (!overrideMeta) return base;
  const cs = overrideMeta.coordinate_space || base.coordinate_space;
  const csLabel = overrideMeta.coordinate_space_label || base.coordinate_space_label;
  let tooltipPrefix = base.tooltipPrefix;
  let shortTag = base.shortTag;
  if (cs === "subject_native_acpc_mm") {
    tooltipPrefix = "Subject AC-PC (mm)";
    shortTag = "AC-PC mm";
  } else if (cs === "planar_2x8x8_cortical_template_mm") {
    tooltipPrefix = "Grid Template (mm)";
    shortTag = "2×8×8 Template";
  } else if (
    cs === "nwb_cortical_or_planar_16x16_template_mm" ||
    cs === "nwb_cortical_surface_mm" ||
    cs === "planar_16x16_cortical_template_mm"
  ) {
    tooltipPrefix = "Cortical/Grid (mm)";
    shortTag = "NWB / 16×16 Grid";
  }
  return {
    coordinate_space: cs,
    coordinate_space_label: csLabel,
    tooltipPrefix,
    shortTag,
  };
}

/**
 * Build canonical 3D `(x, y, z)` mm coordinates & zero-row-wrap 2D physical bipolar labels
 * for any of the 3 cortical modalities when `electrodes_mni_mm` is not attached to the manifest.
 * Preserves legacy `trueMni` key for backward compatibility with existing plot consumers.
 */
export function buildCanonicalElectrodesMni(modalityKey) {
  const out = [];
  if (modalityKey === "t15_utah") {
    // 4 x 64-ch intracortical Utah arrays in left precentral gyrus template (v6v, M1/4, 55b, d6v)
    const arrays = [
      { tag: "v6v", cx: -57.5, cy: 4.0, cz: 22.0, pitchVis: 1.55, pitchTrue: 0.4 },
      { tag: "M1v", cx: -55.0, cy: -8.0, cz: 31.0, pitchVis: 1.55, pitchTrue: 0.4 },
      { tag: "55b", cx: -49.5, cy: 6.0, cz: 47.5, pitchVis: 1.55, pitchTrue: 0.4 },
      { tag: "d6v", cx: -46.5, cy: -6.0, cz: 57.5, pitchVis: 1.55, pitchTrue: 0.4 },
    ];
    let idx = 0;
    for (const arr of arrays) {
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
          const dyVis = (r - 3.5) * arr.pitchVis;
          const dzVis = (c - 3.5) * arr.pitchVis;
          const dyTrue = (r - 3.5) * arr.pitchTrue;
          const dzTrue = (c - 3.5) * arr.pitchTrue;
          out.push({
            id: `${arr.tag}-${idx + 1}`,
            x: arr.cx,
            y: arr.cy + dyVis,
            z: arr.cz + dzVis,
            trueMni: [
              Number(arr.cx.toFixed(1)),
              Number((arr.cy + dyTrue).toFixed(1)),
              Number((arr.cz + dzTrue).toFixed(1)),
            ],
            grid: arr.tag,
          });
          idx += 1;
        }
      }
    }
    return out;
  }

  if (modalityKey === "angrick_50words") {
    // Canonical Left-vSMC Planar 2x8x8 Grid Template (mm, 4 mm 2D local bipolar):
    // 56 horizontal row-adjacent + 7 vertical col-0 pairs per 8x8 grid = 126 pairs (0 cross-row wraps)
    const grids = [
      { prefix: "GA", label: "Ventral 8x8 (4mm 2D)", cx: -56.0, cy: -8.0, cz: 28.0 },
      { prefix: "GB", label: "Dorsal 8x8 (4mm 2D)", cx: -46.0, cy: -18.0, cz: 54.0 },
    ];
    for (const g of grids) {
      const contacts = [];
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
          contacts.push([g.cx, g.cy + (r - 3.5) * 4.0, g.cz + (c - 3.5) * 4.0]);
        }
      }
      // 56 horizontal row-adjacent pairs: (r, c+1) - (r, c)
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 7; c++) {
          const locMinus = r * 8 + c;
          const locPlus = r * 8 + (c + 1);
          const mx = Number((0.5 * (contacts[locPlus][0] + contacts[locMinus][0])).toFixed(2));
          const my = Number((0.5 * (contacts[locPlus][1] + contacts[locMinus][1])).toFixed(2));
          const mz = Number((0.5 * (contacts[locPlus][2] + contacts[locMinus][2])).toFixed(2));
          out.push({
            id: `${g.prefix}${locPlus + 1}-${g.prefix}${locMinus + 1}`,
            x: mx,
            y: my,
            z: mz,
            trueMni: [mx, my, mz],
            grid: g.label,
          });
        }
      }
      // 7 vertical col-0 pairs: (r+1, 0) - (r, 0)
      for (let r = 0; r < 7; r++) {
        const locMinus = r * 8;
        const locPlus = (r + 1) * 8;
        const mx = Number((0.5 * (contacts[locPlus][0] + contacts[locMinus][0])).toFixed(2));
        const my = Number((0.5 * (contacts[locPlus][1] + contacts[locMinus][1])).toFixed(2));
        const mz = Number((0.5 * (contacts[locPlus][2] + contacts[locMinus][2])).toFixed(2));
        out.push({
          id: `${g.prefix}${locPlus + 1}-${g.prefix}${locMinus + 1}`,
          x: mx,
          y: my,
          z: mz,
          trueMni: [mx, my, mz],
          grid: g.label,
        });
      }
    }
    return out;
  }

  // `bouchard_EC2`: 16x16 high-density 4 mm vSMC ECoG grid (240 horizontal + 15 vertical col-0 = 255 pairs)
  const raw256 = [];
  for (let r = 0; r < 16; r++) {
    for (let c = 0; c < 16; c++) {
      const y = -26.0 + c * 3.8;
      const z = 10.0 + r * 3.7;
      // Gentle lateral cortical curvature over left vSMC convexity
      const x = -60.0 + 0.0038 * (y * y) + 0.0032 * ((z - 34.0) * (z - 34.0));
      raw256.push([x, y, z]);
    }
  }
  // 240 horizontal row-adjacent pairs: (r, c+1) - (r, c)
  for (let r = 0; r < 16; r++) {
    for (let c = 0; c < 15; c++) {
      const locMinus = r * 16 + c;
      const locPlus = r * 16 + (c + 1);
      const mx = Number((0.5 * (raw256[locPlus][0] + raw256[locMinus][0])).toFixed(1));
      const my = Number((0.5 * (raw256[locPlus][1] + raw256[locMinus][1])).toFixed(1));
      const mz = Number((0.5 * (raw256[locPlus][2] + raw256[locMinus][2])).toFixed(1));
      out.push({
        id: `G${locPlus + 1}-G${locMinus + 1}`,
        x: mx,
        y: my,
        z: mz,
        trueMni: [mx, my, mz],
        grid: "vSMC 16x16 (4mm 2D)",
      });
    }
  }
  // 15 vertical col-0 pairs: (r+1, 0) - (r, 0)
  for (let r = 0; r < 15; r++) {
    const locMinus = r * 16;
    const locPlus = (r + 1) * 16;
    const mx = Number((0.5 * (raw256[locPlus][0] + raw256[locMinus][0])).toFixed(1));
    const my = Number((0.5 * (raw256[locPlus][1] + raw256[locMinus][1])).toFixed(1));
    const mz = Number((0.5 * (raw256[locPlus][2] + raw256[locMinus][2])).toFixed(1));
    out.push({
      id: `G${locPlus + 1}-G${locMinus + 1}`,
      x: mx,
      y: my,
      z: mz,
      trueMni: [mx, my, mz],
      grid: "vSMC 16x16 (4mm 2D)",
    });
  }
  return out;
}

// Canonical left-hemisphere lateral cortical silhouette & major sulcal reference polylines (mm)
const LEFT_PIAL_OUTER_MNI = [
  [-38, 68, -8], [-44, 66, 12], [-46, 56, 32], [-44, 38, 52], [-40, 14, 68],
  [-38, -14, 74], [-40, -42, 70], [-44, -68, 56], [-46, -88, 34], [-44, -98, 10],
  [-42, -88, -12], [-46, -64, -18], [-52, -38, -24], [-54, -10, -32], [-50, 14, -30],
  [-46, 18, -12], [-44, 42, -14], [-38, 68, -8],
];
const CENTRAL_SULCUS_MNI = [
  [-40, -18, 73], [-45, -15, 60], [-50, -11, 46], [-55, -7, 32], [-58, -3, 18], [-59, 1, 8],
];
const PRECENTRAL_SULCUS_MNI = [
  [-43, 2, 70], [-48, 5, 56], [-53, 8, 42], [-57, 11, 28], [-59, 13, 14],
];
const SYLVIAN_FISSURE_MNI = [
  [-52, 24, -6], [-57, 10, 0], [-60, -6, 6], [-60, -24, 13], [-57, -42, 20],
];
const VSMC_PATCH_MNI = [
  [-43, 2, 68], [-40, -17, 71], [-50, -11, 46], [-58, -3, 16],
  [-59, 12, 14], [-54, 9, 42], [-43, 2, 68],
];

function hgZScoreColor(z) {
  const clamped = Math.max(-2.0, Math.min(3.2, z));
  const t = (clamped + 2.0) / 5.2; // 0..1
  const idx = Math.max(0, Math.min(255, Math.round(t * 255)));
  return [
    COLORMAP_LUT[idx * 3],
    COLORMAP_LUT[idx * 3 + 1],
    COLORMAP_LUT[idx * 3 + 2],
  ];
}

/**
 * Interactive 50 FPS 3D Cortical Grid / Stereotactic Heatmap (Template & AC-PC mm) Canvas Controller.
 * Synchronizes frame-by-frame (`20 ms`) with live ONNX Runtime Web inference and `<audio>` playback.
 */
export class CorticalMni3DViewer {
  constructor(canvas, tooltipEl, onScrubFrame) {
    this.canvas = canvas;
    this.tooltipEl = tooltipEl;
    this.onScrubFrame = onScrubFrame;
    this.modalityKey = "t15_utah";
    this.coordInfo = getCoordinateSpaceInfo("t15_utah");
    this.electrodes = buildCanonicalElectrodesMni("t15_utah");
    this.hgFrames = []; // Array<Float32Array> length T_50, each length N_elec
    this.lmpFrames = []; // Optional Array<Float32Array>
    this.framePhonemes = []; // Optional Array<string> per 50 Hz frame
    this.curFrame = 0;
    this.totalFrames = 0;
    this.gtCvFrame = -1;
    this.predCvFrame = -1;
    this.yaw = 0.08; // radians (0 = pure left lateral view)
    this.pitch = 0.06;
    this.hoverIdx = -1;
    this._projected = [];
    this._dragging = false;
    this._scrubbing = false;
    this._lastX = 0;
    this._lastY = 0;
    this._bindEvents();
    this.render();
  }

  resetView() {
    this.yaw = 0.08;
    this.pitch = 0.06;
    this.render();
  }

  setModality(modalityKey, customElectrodes = null, coordMeta = null) {
    this.modalityKey = modalityKey;
    this.coordInfo = getCoordinateSpaceInfo(modalityKey, coordMeta);
    if (customElectrodes && customElectrodes.length > 0) {
      this.electrodes = customElectrodes.map((e, i) => ({
        id: e.id || `CH-${i + 1}`,
        x: Number(e.x),
        y: Number(e.y),
        z: Number(e.z),
        trueMni: e.trueMni || [Number(e.x), Number(e.y), Number(e.z)],
        grid: e.grid || modalityKey,
      }));
    } else {
      this.electrodes = buildCanonicalElectrodesMni(modalityKey);
    }
    this.hgFrames = [];
    this.lmpFrames = [];
    this.framePhonemes = [];
    this.curFrame = 0;
    this.totalFrames = 0;
    this.gtCvFrame = -1;
    this.predCvFrame = -1;
    this.hoverIdx = -1;
    this.render();
  }

  setTrialTrajectory({
    hgFrames,
    lmpFrames = [],
    framePhonemes = [],
    totalFrames = 0,
    gtCvFrame = -1,
    predCvFrame = -1,
    curFrame = 0,
  }) {
    this.hgFrames = hgFrames || [];
    this.lmpFrames = lmpFrames || [];
    this.framePhonemes = framePhonemes || [];
    this.totalFrames = totalFrames || this.hgFrames.length;
    this.gtCvFrame = gtCvFrame;
    this.predCvFrame = predCvFrame;
    this.curFrame = Math.max(0, Math.min(Math.max(0, this.totalFrames - 1), curFrame));
    this.render();
  }

  setFrame(frameIdx) {
    if (this.hgFrames.length === 0) return;
    const clamped = Math.max(0, Math.min(this.hgFrames.length - 1, frameIdx));
    if (clamped !== this.curFrame) {
      this.curFrame = clamped;
      this.render();
    }
  }

  _projectMni(x, y, z, W, H) {
    // Center around canonical left sensorimotor cortex reference (-50, -10, +28) mm
    const dx = x - -50.0;
    const dy = y - -10.0;
    const dz = z - 28.0;

    // Base lateral view: Anterior (+Y) -> left screen (-u), Superior (+Z) -> up (-v), Lateral (-X) -> toward viewer (+depth)
    const u0 = -dy;
    const v0 = dz;
    const w0 = -dx;

    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);
    const u1 = u0 * cy + w0 * sy;
    const w1 = -u0 * sy + w0 * cy;

    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const v2 = v0 * cp - w1 * sp;
    const w2 = v0 * sp + w1 * cp;

    const scale = Math.min(W / 188.0, (H - 36) / 132.0);
    const persp = 320.0 / Math.max(140.0, 320.0 - w2);
    const sx = W * 0.51 + u1 * scale * persp;
    const syScreen = (H - 34) * 0.52 - v2 * scale * persp;
    return { sx, sy: syScreen, depth: w2, persp };
  }

  _timelineRect(W, H) {
    return { x: 14, y: H - 26, w: W - 28, h: 14 };
  }

  _bindEvents() {
    const getPos = (ev) => {
      const rect = this.canvas.getBoundingClientRect();
      const scaleX = this.canvas.width / Math.max(1, rect.width);
      const scaleY = this.canvas.height / Math.max(1, rect.height);
      return {
        x: (ev.clientX - rect.left) * scaleX,
        y: (ev.clientY - rect.top) * scaleY,
        clientX: ev.clientX - rect.left,
        clientY: ev.clientY - rect.top,
      };
    };

    const scrubAt = (px) => {
      if (this.hgFrames.length === 0) return;
      const tl = this._timelineRect(this.canvas.width, this.canvas.height);
      const ratio = Math.max(0, Math.min(1, (px - tl.x) / Math.max(1, tl.w)));
      const f = Math.min(this.hgFrames.length - 1, Math.round(ratio * (this.hgFrames.length - 1)));
      this.setFrame(f);
      if (this.onScrubFrame) this.onScrubFrame(f);
    };

    this.canvas.addEventListener("mousedown", (ev) => {
      const p = getPos(ev);
      const tl = this._timelineRect(this.canvas.width, this.canvas.height);
      if (p.y >= tl.y - 6 && this.hgFrames.length > 0) {
        this._scrubbing = true;
        scrubAt(p.x);
        return;
      }
      this._dragging = true;
      this._lastX = p.x;
      this._lastY = p.y;
    });

    window.addEventListener("mouseup", () => {
      this._dragging = false;
      this._scrubbing = false;
    });

    this.canvas.addEventListener("mousemove", (ev) => {
      const p = getPos(ev);
      if (this._scrubbing) {
        scrubAt(p.x);
        return;
      }
      if (this._dragging) {
        const dx = p.x - this._lastX;
        const dy = p.y - this._lastY;
        this._lastX = p.x;
        this._lastY = p.y;
        this.yaw = Math.max(-1.25, Math.min(1.25, this.yaw + dx * 0.0075));
        this.pitch = Math.max(-0.85, Math.min(0.85, this.pitch + dy * 0.0075));
        this.render();
        return;
      }

      // Hit-test nearest electrode
      let bestIdx = -1;
      let bestDist2 = 130.0;
      for (const pt of this._projected) {
        const d2 = (pt.sx - p.x) * (pt.sx - p.x) + (pt.sy - p.y) * (pt.sy - p.y);
        if (d2 < bestDist2) {
          bestDist2 = d2;
          bestIdx = pt.idx;
        }
      }
      if (bestIdx !== this.hoverIdx) {
        this.hoverIdx = bestIdx;
        this.render();
      }
      this._updateTooltip(p.clientX, p.clientY);
    });

    this.canvas.addEventListener("mouseleave", () => {
      this.hoverIdx = -1;
      if (this.tooltipEl) this.tooltipEl.style.display = "none";
      this.render();
    });
  }

  _updateTooltip(cssX, cssY) {
    if (!this.tooltipEl) return;
    if (this.hoverIdx < 0 || this.hoverIdx >= this.electrodes.length) {
      this.tooltipEl.style.display = "none";
      return;
    }
    const e = this.electrodes[this.hoverIdx];
    const hg =
      this.hgFrames.length > this.curFrame ? this.hgFrames[this.curFrame][this.hoverIdx] || 0 : 0;
    const lmp =
      this.lmpFrames.length > this.curFrame ? this.lmpFrames[this.curFrame][this.hoverIdx] || 0 : null;
    const [mx, my, mz] = e.trueMni;
    const bandLbl = this.modalityKey === "t15_utah" ? "SBP (300–1kHz)" : "HG (70–150Hz)";
    const lmpTxt = lmp !== null ? ` · LMP: ${lmp >= 0 ? "+" : ""}${lmp.toFixed(2)}σ` : "";
    const coordPrefix = this.coordInfo?.tooltipPrefix || "Coord (mm)";
    this.tooltipEl.innerHTML =
      `<strong>${e.id}</strong> <span style="color:#94a3b8;">(${e.grid})</span><br/>` +
      `${coordPrefix}: <code>(${mx.toFixed(1)}, ${my.toFixed(1)}, ${mz.toFixed(1)})</code><br/>` +
      `${bandLbl}: <strong style="color:#34d399;">${hg >= 0 ? "+" : ""}${hg.toFixed(2)}σ</strong>${lmpTxt}`;
    this.tooltipEl.style.display = "block";
    this.tooltipEl.style.left = `${Math.min(cssX + 14, this.canvas.clientWidth - 235)}px`;
    this.tooltipEl.style.top = `${Math.max(8, cssY - 56)}px`;
  }

  render() {
    const ctx = this.canvas.getContext("2d");
    const W = this.canvas.width;
    const H = this.canvas.height;
    ctx.fillStyle = "#080d19";
    ctx.fillRect(0, 0, W, H);

    // Subtle 3D template / stereotactic millimeter background grid
    ctx.strokeStyle = "rgba(148, 163, 184, 0.07)";
    ctx.lineWidth = 1;
    for (let gx = 40; gx < W; gx += 44) {
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, H - 34);
      ctx.stroke();
    }
    for (let gy = 28; gy < H - 34; gy += 36) {
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(W, gy);
      ctx.stroke();
    }

    const drawPoly = (pts, stroke, width, fill = null, dash = []) => {
      ctx.save();
      ctx.setLineDash(dash);
      ctx.beginPath();
      pts.forEach(([x, y, z], i) => {
        const p = this._projectMni(x, y, z, W, H);
        if (i === 0) ctx.moveTo(p.sx, p.sy);
        else ctx.lineTo(p.sx, p.sy);
      });
      if (fill) {
        ctx.fillStyle = fill;
        ctx.fill();
      }
      ctx.strokeStyle = stroke;
      ctx.lineWidth = width;
      ctx.stroke();
      ctx.restore();
    };

    // Left hemisphere lateral pial silhouette + vSMC highlight + major sulci
    drawPoly(
      LEFT_PIAL_OUTER_MNI,
      "rgba(148, 163, 184, 0.34)",
      1.6,
      "rgba(30, 41, 59, 0.42)"
    );
    drawPoly(
      VSMC_PATCH_MNI,
      "rgba(56, 189, 248, 0.25)",
      1.0,
      "rgba(56, 189, 248, 0.09)"
    );
    drawPoly(PRECENTRAL_SULCUS_MNI, "rgba(148, 163, 184, 0.24)", 1.2, null, [3, 3]);
    drawPoly(CENTRAL_SULCUS_MNI, "rgba(56, 189, 248, 0.55)", 2.0);
    drawPoly(SYLVIAN_FISSURE_MNI, "rgba(148, 163, 184, 0.44)", 1.7);

    // Anatomical 3D landmarks
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "rgba(148, 163, 184, 0.72)";
    const csTop = this._projectMni(-40, -18, 76, W, H);
    ctx.fillText("CS", csTop.sx - 6, csTop.sy - 3);
    const sfAnt = this._projectMni(-52, 27, -8, W, H);
    ctx.fillText("Sylvian", sfAnt.sx - 18, sfAnt.sy + 10);
    ctx.fillStyle = "rgba(56, 189, 248, 0.65)";
    ctx.fillText("◄ Anterior (Frontal)", 12, 16);
    ctx.fillText("Posterior ►", W - 82, 16);

    // Project & depth-sort electrodes
    const hgVec =
      this.hgFrames.length > this.curFrame ? this.hgFrames[this.curFrame] : null;
    const nElec = this.electrodes.length;
    const baseR = nElec >= 220 ? 3.2 : 4.3;
    const proj = new Array(nElec);

    for (let i = 0; i < nElec; i++) {
      const e = this.electrodes[i];
      const p = this._projectMni(e.x, e.y, e.z, W, H);
      const zVal = hgVec ? hgVec[i] || 0.0 : 0.0;
      proj[i] = { idx: i, sx: p.sx, sy: p.sy, depth: p.depth, persp: p.persp, zVal };
    }
    proj.sort((a, b) => a.depth - b.depth);
    this._projected = proj;

    for (const pt of proj) {
      const [r, g, b] = hgZScoreColor(pt.zVal);
      const boost = pt.zVal > 0.6 ? Math.min(2.2, (pt.zVal - 0.6) * 0.85) : 0.0;
      const rad = (baseR + boost) * pt.persp;

      if (pt.zVal > 1.15) {
        ctx.fillStyle = `rgba(${r},${g},${b},0.24)`;
        ctx.beginPath();
        ctx.arc(pt.sx, pt.sy, rad * 2.0, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.beginPath();
      ctx.arc(pt.sx, pt.sy, rad, 0, Math.PI * 2);
      ctx.fill();

      if (pt.idx === this.hoverIdx) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(pt.sx, pt.sy, rad + 2.5, 0, Math.PI * 2);
        ctx.stroke();
      } else {
        ctx.strokeStyle = "rgba(15, 23, 42, 0.7)";
        ctx.lineWidth = 0.7;
        ctx.stroke();
      }
    }

    // Colorbar legend (top-right)
    const cbX = W - 134;
    const cbY = 24;
    const cbW = 86;
    for (let i = 0; i < cbW; i++) {
      const z = -2.0 + (i / cbW) * 5.2;
      const [r, g, b] = hgZScoreColor(z);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(cbX + i, cbY, 1.5, 6);
    }
    ctx.fillStyle = "#94a3b8";
    ctx.font = "9px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText("-2σ", cbX - 18, cbY + 6);
    ctx.fillText("+3σ", cbX + cbW + 3, cbY + 6);

    // Bottom 50 Hz (20 ms) synchronized timeline scrubber + C->V transition markers
    const tl = this._timelineRect(W, H);
    ctx.fillStyle = "rgba(15, 23, 42, 0.92)";
    ctx.fillRect(tl.x, tl.y, tl.w, tl.h);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
    ctx.strokeRect(tl.x, tl.y, tl.w, tl.h);

    const tot = Math.max(1, this.totalFrames || this.hgFrames.length);
    if (this.hgFrames.length > 0) {
      const progW = (this.curFrame / Math.max(1, tot - 1)) * tl.w;
      ctx.fillStyle = "rgba(56, 189, 248, 0.28)";
      ctx.fillRect(tl.x, tl.y, progW, tl.h);

      if (this.gtCvFrame > 0 && this.gtCvFrame < tot) {
        const gx = tl.x + (this.gtCvFrame / Math.max(1, tot - 1)) * tl.w;
        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(gx, tl.y - 4);
        ctx.lineTo(gx, tl.y + tl.h + 2);
        ctx.stroke();
        ctx.fillStyle = "#34d399";
        ctx.fillText(`GT C→V (${this.gtCvFrame * 20}ms)`, Math.max(tl.x, gx - 42), tl.y - 6);
      }

      if (this.predCvFrame > 0 && this.predCvFrame < tot) {
        const px = tl.x + (this.predCvFrame / Math.max(1, tot - 1)) * tl.w;
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(px, tl.y - 2);
        ctx.lineTo(px, tl.y + tl.h + 3);
        ctx.stroke();
      }

      const cx = tl.x + progW;
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(cx - 1.5, tl.y - 2, 3, tl.h + 4);

      const curMs = this.curFrame * 20;
      const totMs = tot * 20;
      const phnTag =
        this.framePhonemes[this.curFrame] ? ` · [${this.framePhonemes[this.curFrame]}]` : "";
      ctx.fillStyle = "#e2e8f0";
      ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText(
        `50 Hz Cursor: ${curMs} / ${totMs} ms (f ${this.curFrame + 1}/${tot})${phnTag}`,
        tl.x + 6,
        tl.y + 10.5
      );
    } else {
      const shortTag = this.coordInfo?.shortTag || "Template/AC-PC";
      ctx.fillStyle = "#94a3b8";
      ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText(
        `${nElec} Contacts (${shortTag}) · Drag 3D cortex to rotate · Hover contact for mm coords`,
        tl.x + 6,
        tl.y + 10.5
      );
    }
  }
}
