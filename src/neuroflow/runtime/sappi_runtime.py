"""Dual-Clock SAPPI Streaming Runtime (`Mode S1` <36ms Frame-Sync & `Mode S2` Word-Commit).

Connects ANY causal neural frontend (`SessionAffineReadIn` for Phase 2 or
`PerceiverCoordReadIn` for Phase 3) to a frozen Audio-Prior `1-Step MeanFlow` / `OT-CFM`
acoustic synthesizer across both Space A (`Vocos`) and Space B (`Kyutai Mimi`).
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum

import numpy as np
import numpy.typing as npt
import torch

from neuroflow.flow import (
    CausalFlowStreamingState,
    DeterministicL1Head,
    FrameCausalOTCFMHead,
    OneStepMeanFlowHead,
)
from neuroflow.frontend import CausalFrontendState, CausalMultimodalFrontend
from neuroflow.runtime.streaming_engine import GenerativeMode
from neuroflow.sappi import (
    CausalSAPPIProsodyPredictor,
    FrameSyncSAPPIState,
    FrameSyncSAPPIStream,
    StreamingCTCPrefixBeamDecoder,
    StreamingLexiconSnapper,
    WordCommitSAPPIStream,
)
from neuroflow.vocoder import (
    VOCOS_HOP_SAMPLES,
    AcousticSpaceType,
    MimiCodecLatentSpace,
    StreamingMimiSynthesizer,
    StreamingVocosSynthesizer,
    VocosMelSpace,
)

Float32Array = npt.NDArray[np.float32]


class SAPPIClockMode(str, Enum):
    """Dual-clock coupling strategy over the universal `45D SAPPI` bottleneck."""

    MODE_S1_FRAME_SYNC = "s1_frame_sync_20ms"
    MODE_S2_WORD_COMMIT = "s2_word_commit_canonical"


@dataclass(frozen=True, slots=True)
class SAPPIRuntimeReport:
    """Latency & lexical telemetry from `DualClockSAPPIRuntime`."""

    clock_mode: SAPPIClockMode
    space: AcousticSpaceType
    gen_mode: GenerativeMode
    frontend_p50_ms: float
    flow_p50_ms: float
    vocoder_p50_ms: float
    step_compute_p50_ms: float
    step_compute_p99_ms: float
    estimated_e2e_p50_ms: float
    committed_words: tuple[str, ...]
    committed_phonemes: tuple[int, ...]


class DualClockSAPPIRuntime:
    """Subject-agnostic streaming runtime bridging neural encoders to Audio-Prior MeanFlow."""

    def __init__(
        self,
        frontend: CausalMultimodalFrontend,
        clock_mode: SAPPIClockMode = SAPPIClockMode.MODE_S2_WORD_COMMIT,
        space_type: AcousticSpaceType = AcousticSpaceType.SPACE_A_VOCOS_MEL,
        gen_mode: GenerativeMode = GenerativeMode.MEANFLOW_1STEP,
        l1_head: DeterministicL1Head | None = None,
        cfm_head: FrameCausalOTCFMHead | None = None,
        meanflow_head: OneStepMeanFlowHead | None = None,
        vocos_space: VocosMelSpace | None = None,
        mimi_space: MimiCodecLatentSpace | None = None,
        lexicon: StreamingLexiconSnapper | None = None,
        use_lexicon: bool = False,
        prosody_predictor: CausalSAPPIProsodyPredictor | None = None,
        beam_decoder: StreamingCTCPrefixBeamDecoder | None = None,
        cfg_scale: float = 1.25,
        meanflow_noise_scale: float = 0.25,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.frontend = frontend.eval().to(self.device)
        self.clock_mode = clock_mode
        self.space_type = space_type
        self.gen_mode = gen_mode
        self.l1_head = l1_head.eval().to(self.device) if l1_head is not None else None
        self.cfm_head = cfm_head.eval().to(self.device) if cfm_head is not None else None
        self.meanflow_head = (
            meanflow_head.eval().to(self.device) if meanflow_head is not None else None
        )
        self.vocos_space = vocos_space
        self.mimi_space = mimi_space
        self.cfg_scale = cfg_scale
        self.meanflow_noise_scale = meanflow_noise_scale

        self._s1_bridge = FrameSyncSAPPIStream()
        self._s2_bridge = WordCommitSAPPIStream(
            lexicon=lexicon,
            use_lexicon=use_lexicon,
            prosody_predictor=prosody_predictor,
            beam_decoder=beam_decoder,
        )

        if space_type == AcousticSpaceType.SPACE_A_VOCOS_MEL:
            if vocos_space is None:
                raise ValueError("vocos_space required for SPACE_A_VOCOS_MEL.")
            self._vocos_stream: StreamingVocosSynthesizer | None = StreamingVocosSynthesizer(
                vocos_space
            )
            self._mimi_stream: StreamingMimiSynthesizer | None = None
        else:
            if mimi_space is None:
                raise ValueError("mimi_space required for SPACE_B_MIMI_LATENT.")
            self._vocos_stream = None
            self._mimi_stream = StreamingMimiSynthesizer(mimi_space, history_frames=4)

        self._fe_state: CausalFrontendState | None = None
        self._s1_state: FrameSyncSAPPIState | None = None
        self._flow_state: CausalFlowStreamingState | None = None
        self.reset()

    def _make_flow_state(self) -> CausalFlowStreamingState:
        if self.gen_mode == GenerativeMode.L1_REGRESSION:
            assert self.l1_head is not None
            return self.l1_head.init_streaming_state(1, self.device)
        if self.gen_mode in (GenerativeMode.CFM_2STEP, GenerativeMode.CFM_4STEP):
            assert self.cfm_head is not None
            n_s = 2 if self.gen_mode == GenerativeMode.CFM_2STEP else 4
            return self.cfm_head.init_streaming_state(n_s, self.cfg_scale, 1, self.device)
        assert self.meanflow_head is not None
        return self.meanflow_head.init_streaming_state(1, self.device)

    def reset(self) -> None:
        self._fe_state = self.frontend.init_state(batch_size=1, device=self.device)
        self._s1_state = self._s1_bridge.init_state(batch_size=1, device=self.device)
        self._s2_bridge.reset()
        self._flow_state = self._make_flow_state()
        if self._vocos_stream is not None:
            self._vocos_stream.reset()
        if self._mimi_stream is not None:
            self._mimi_stream.reset()

    def _step_flow_1d(
        self,
        sappi_b45: torch.Tensor,
        spk_t: torch.Tensor | None,
        seed_idx: int,
    ) -> Float32Array:
        assert self._flow_state is not None
        if self.gen_mode == GenerativeMode.L1_REGRESSION:
            assert self.l1_head is not None
            out = self.l1_head.step_sample(sappi_b45, self._flow_state, speaker_id=spk_t)
        elif self.gen_mode in (GenerativeMode.CFM_2STEP, GenerativeMode.CFM_4STEP):
            assert self.cfm_head is not None
            k = 2 if self.gen_mode == GenerativeMode.CFM_2STEP else 4
            gen = torch.Generator(device=self.device).manual_seed(20000 + seed_idx)
            x0 = 0.35 * torch.randn(
                (1, self.cfm_head.cfg.target_dim),
                generator=gen,
                dtype=sappi_b45.dtype,
                device=self.device,
            )
            out = self.cfm_head.step_sample(
                sappi_b45,
                self._flow_state,
                n_steps=k,
                cfg_scale=self.cfg_scale,
                x0_bd=x0,
                speaker_id=spk_t,
            )
        else:
            assert self.meanflow_head is not None
            gen = torch.Generator(device=self.device).manual_seed(20000 + seed_idx)
            eff_scale = self.meanflow_noise_scale
            x0 = eff_scale * torch.randn(
                (1, self.meanflow_head.cfg.target_dim),
                generator=gen,
                dtype=sappi_b45.dtype,
                device=self.device,
            )
            out = self.meanflow_head.step_sample(
                sappi_b45,
                self._flow_state,
                x0_bd=x0,
                noise_scale=eff_scale,
                speaker_id=spk_t,
            )
        res: Float32Array = out[0].detach().cpu().numpy().astype(np.float32)
        return res

    @torch.inference_mode()
    def stream_sequence(
        self,
        neural_50hz_tc: Float32Array,
        day_idx: int = 0,
        speaker_idx: int = 0,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
    ) -> tuple[Float32Array, SAPPIRuntimeReport]:
        """Execute strict `20 ms` online synthesis in `Mode S1` or `Mode S2`."""
        self.reset()
        assert self._fe_state is not None and self._s1_state is not None

        day_t = torch.tensor([day_idx], dtype=torch.long, device=self.device)
        spk_t = torch.tensor([speaker_idx], dtype=torch.long, device=self.device)

        fe_ms: list[float] = []
        fl_ms: list[float] = []
        vc_ms: list[float] = []
        tot_ms: list[float] = []
        pcm_chunks: list[Float32Array] = []
        words_out: list[str] = []
        phns_out: list[int] = []
        emit_counter = 0

        for t in range(neural_50hz_tc.shape[0]):
            t0 = time.perf_counter()
            x_t = torch.as_tensor(
                neural_50hz_tc[t : t + 1], dtype=torch.float32, device=self.device
            )
            fe_step = self.frontend.step(
                x_t,
                day_t,
                self._fe_state,
                channel_coords_nc=channel_coords_nc,
                modality_id=modality_id,
            )
            t_fe = time.perf_counter()

            if self.clock_mode == SAPPIClockMode.MODE_S1_FRAME_SYNC:
                sap_50, sap_12 = self._s1_bridge.step(
                    fe_step.phn_logits, fe_step.prosody_pred, self._s1_state
                )
                if self.space_type == AcousticSpaceType.SPACE_A_VOCOS_MEL:
                    assert self._vocos_stream is not None
                    feat_1d = self._step_flow_1d(sap_50, spk_t, emit_counter)
                    emit_counter += 1
                    t_fl = time.perf_counter()
                    pcm = self._vocos_stream.step_50hz(feat_1d, is_normalized=True)
                    t_vc = time.perf_counter()
                    pcm_chunks.append(pcm)
                    fe_ms.append((t_fe - t0) * 1000.0)
                    fl_ms.append((t_fl - t_fe) * 1000.0)
                    vc_ms.append((t_vc - t_fl) * 1000.0)
                    tot_ms.append((t_vc - t0) * 1000.0)
                elif sap_12 is not None:
                    assert self._mimi_stream is not None
                    feat_1d = self._step_flow_1d(sap_12, spk_t, emit_counter)
                    emit_counter += 1
                    t_fl = time.perf_counter()
                    pcm = self._mimi_stream.step_12_5hz(feat_1d, is_projected=True)
                    t_vc = time.perf_counter()
                    pcm_chunks.append(pcm)
                    fe_ms.append((t_fe - t0) * 1000.0)
                    fl_ms.append((t_fl - t_fe) * 1000.0)
                    vc_ms.append((t_vc - t_fl) * 1000.0)
                    tot_ms.append((t_vc - t0) * 1000.0)
            else:
                chunk = self._s2_bridge.step_50hz(
                    fe_step.phn_logits[0].cpu().numpy(),
                    fe_step.prosody_pred[0].cpu().numpy(),
                )
                fe_ms.append((t_fe - t0) * 1000.0)
                if chunk is not None:
                    if chunk.word_text:
                        words_out.append(chunk.word_text)
                    phns_out.extend(chunk.phoneme_ids)
                    w_pcm, dt_fl, dt_vc = self._synthesize_s2_chunk(
                        chunk.sappi_50hz, chunk.sappi_12_5hz, spk_t, emit_counter
                    )
                    emit_counter += 1
                    pcm_chunks.append(w_pcm)
                    fl_ms.append(dt_fl)
                    vc_ms.append(dt_vc)
                    tot_ms.append((t_fe - t0) * 1000.0 + dt_fl + dt_vc)

        if self.clock_mode == SAPPIClockMode.MODE_S2_WORD_COMMIT:
            tail_chunk = self._s2_bridge.flush()
            if tail_chunk is not None:
                if tail_chunk.word_text:
                    words_out.append(tail_chunk.word_text)
                phns_out.extend(tail_chunk.phoneme_ids)
                w_pcm, dt_fl, dt_vc = self._synthesize_s2_chunk(
                    tail_chunk.sappi_50hz, tail_chunk.sappi_12_5hz, spk_t, emit_counter
                )
                pcm_chunks.append(w_pcm)
                fl_ms.append(dt_fl)
                vc_ms.append(dt_vc)
        if self._vocos_stream is not None and pcm_chunks:
            pcm_chunks.append(self._vocos_stream.flush())

        full_wav = (
            np.concatenate(pcm_chunks, axis=0) if pcm_chunks else np.zeros((0,), dtype=np.float32)
        )
        p50_fe = float(np.median(fe_ms)) if fe_ms else 0.0
        p50_fl = float(np.median(fl_ms)) if fl_ms else 0.0
        p50_vc = float(np.median(vc_ms)) if vc_ms else 0.0
        tot_arr = np.asarray(tot_ms if tot_ms else [p50_fe], dtype=np.float64)
        p50_tot = float(np.percentile(tot_arr, 50))
        p99_tot = float(np.percentile(tot_arr, 99))

        if self.clock_mode == SAPPIClockMode.MODE_S1_FRAME_SYNC:
            algo_ms = (
                20.0 + (VOCOS_HOP_SAMPLES / 24000.0) * 1000.0
                if self.space_type == AcousticSpaceType.SPACE_A_VOCOS_MEL
                else 80.0
            )
        else:
            # S2 waits for 80 ms SIL patch confirmation after word completion (~140 ms median)
            algo_ms = 140.0

        rep = SAPPIRuntimeReport(
            clock_mode=self.clock_mode,
            space=self.space_type,
            gen_mode=self.gen_mode,
            frontend_p50_ms=round(p50_fe, 3),
            flow_p50_ms=round(p50_fl, 3),
            vocoder_p50_ms=round(p50_vc, 3),
            step_compute_p50_ms=round(p50_tot, 3),
            step_compute_p99_ms=round(p99_tot, 3),
            estimated_e2e_p50_ms=round(algo_ms + p50_tot, 3),
            committed_words=tuple(words_out),
            committed_phonemes=tuple(phns_out),
        )
        return full_wav, rep

    def _synthesize_s2_chunk(
        self,
        sap_50: Float32Array,
        sap_12: Float32Array,
        spk_t: torch.Tensor,
        seed_idx: int,
    ) -> tuple[Float32Array, float, float]:
        """Stream canonical word frames through persistent causal Flow + Vocoder states."""
        sub_pcm: list[Float32Array] = []
        fl_acc = 0.0
        vc_acc = 0.0
        base_seed = seed_idx * 128
        if self.space_type == AcousticSpaceType.SPACE_A_VOCOS_MEL:
            assert self._vocos_stream is not None
            for k in range(sap_50.shape[0]):
                t0 = time.perf_counter()
                s_b45 = torch.as_tensor(
                    sap_50[k : k + 1], dtype=torch.float32, device=self.device
                )
                feat_1d = self._step_flow_1d(s_b45, spk_t, base_seed + k)
                t_fl = time.perf_counter()
                pcm = self._vocos_stream.step_50hz(feat_1d, is_normalized=True)
                t_vc = time.perf_counter()
                sub_pcm.append(pcm)
                fl_acc += (t_fl - t0) * 1000.0
                vc_acc += (t_vc - t_fl) * 1000.0
        else:
            assert self._mimi_stream is not None
            for k in range(sap_12.shape[0]):
                t0 = time.perf_counter()
                s_b45 = torch.as_tensor(
                    sap_12[k : k + 1], dtype=torch.float32, device=self.device
                )
                feat_1d = self._step_flow_1d(s_b45, spk_t, base_seed + k)
                t_fl = time.perf_counter()
                pcm = self._mimi_stream.step_12_5hz(feat_1d, is_projected=True)
                t_vc = time.perf_counter()
                sub_pcm.append(pcm)
                fl_acc += (t_fl - t0) * 1000.0
                vc_acc += (t_vc - t_fl) * 1000.0

        wav = np.concatenate(sub_pcm, axis=0) if sub_pcm else np.zeros((0,), dtype=np.float32)
        n_steps = max(1, len(sub_pcm))
        return wav, fl_acc / float(n_steps), vc_acc / float(n_steps)


def stream_sappi_trial_over_lsl(
    runtime: DualClockSAPPIRuntime,
    neural_50hz_tc: Float32Array,
    day_idx: int = 0,
    speaker_idx: int = 0,
) -> tuple[Float32Array, SAPPIRuntimeReport, float]:
    """Push `50 Hz` neural frames over a live `pylsl` socket into `DualClockSAPPIRuntime`."""
    import pylsl

    n_frames, n_ch = neural_50hz_tc.shape
    stream_uid = f"neuroflow_sappi_{uuid.uuid4().hex[:8]}"
    info = pylsl.StreamInfo(
        name="NeuroFlowSAPPISpikes",
        type="Neural50Hz",
        channel_count=n_ch,
        nominal_srate=50.0,
        channel_format="float32",
        source_id=stream_uid,
    )
    outlet = pylsl.StreamOutlet(info, chunk_size=1, max_buffered=360)
    streams = pylsl.resolve_byprop("source_id", stream_uid, timeout=5.0)
    if not streams:
        raise RuntimeError("Failed to resolve local pylsl stream.")
    inlet = pylsl.StreamInlet(streams[0], max_buflen=60)

    received: list[Float32Array] = []
    lsl_hops_ms: list[float] = []

    def _producer() -> None:
        time.sleep(0.02)
        for t in range(n_frames):
            outlet.push_sample(neural_50hz_tc[t].tolist(), pylsl.local_clock())

    prod_thread = threading.Thread(target=_producer, daemon=True)
    prod_thread.start()

    while len(received) < n_frames:
        sample, ts = inlet.pull_sample(timeout=2.0)
        if sample is None:
            break
        now_lsl = pylsl.local_clock()
        lsl_hops_ms.append(max(0.0, (now_lsl - float(ts)) * 1000.0))
        received.append(np.asarray(sample, dtype=np.float32))

    prod_thread.join(timeout=2.0)
    rx_tc = np.stack(received, axis=0)
    wav, rep = runtime.stream_sequence(rx_tc, day_idx=day_idx, speaker_idx=speaker_idx)
    median_lsl_ms = round(float(np.median(lsl_hops_ms or [0.0])), 3)
    return wav, rep, median_lsl_ms
