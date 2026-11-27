"""End-to-end causal streaming runtime (`20 ms` neural frame -> Frontend -> Flow/MeanFlow -> Audio).

Supports hot-switching across:
  - Generative modes: `L1`, `CFM_4STEP`, `CFM_2STEP`, `MEANFLOW_1STEP`
  - Acoustic manifolds: `SPACE_A_VOCOS_MEL` (`20 ms` cadence, `< 40 ms` E2E) &
    `SPACE_B_MIMI_LATENT` (`80 ms` causal codec cadence)
  - Multi-speaker timbre IDs (`speaker_id`)
  - Real `pylsl` Lab Streaming Layer inter-thread/inter-process transport verification.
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
from neuroflow.vocoder import (
    VOCOS_HOP_SAMPLES,
    AcousticSpaceType,
    MimiCodecLatentSpace,
    StreamingMimiSynthesizer,
    StreamingVocosSynthesizer,
    VocosMelSpace,
)

Float32Array = npt.NDArray[np.float32]


class GenerativeMode(str, Enum):
    """Selectable backend generative paradigm sharing the same causal frontend."""

    L1_REGRESSION = "l1_regression"
    CFM_4STEP = "cfm_4step"
    CFM_2STEP = "cfm_2step"
    MEANFLOW_1STEP = "meanflow_1step"


@dataclass(frozen=True, slots=True)
class StreamingLatencyReport:
    """Detailed latency breakdown across neural frontend, generative head, and vocoder."""

    space: AcousticSpaceType
    mode: GenerativeMode
    num_neural_frames: int
    frontend_p50_ms: float
    flow_p50_ms: float
    vocoder_p50_ms: float
    total_compute_p50_ms: float
    total_compute_p95_ms: float
    total_compute_p99_ms: float
    algorithmic_frame_plus_holdback_ms: float
    estimated_end_to_end_p50_ms: float


class StreamingNeuroFlowRuntime:
    """Stateful real-time streaming engine executing strictly on causal single-frame inputs."""

    def __init__(
        self,
        frontend: CausalMultimodalFrontend,
        space_type: AcousticSpaceType,
        mode: GenerativeMode,
        *,
        l1_head: DeterministicL1Head | None = None,
        cfm_head: FrameCausalOTCFMHead | None = None,
        meanflow_head: OneStepMeanFlowHead | None = None,
        vocos_space: VocosMelSpace | None = None,
        mimi_space: MimiCodecLatentSpace | None = None,
        cfg_scale: float = 1.25,
        meanflow_noise_scale: float = 0.80,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.frontend = frontend.eval().to(self.device)
        self.space_type = space_type
        self.mode = mode
        self.cfg_scale = cfg_scale
        self.meanflow_noise_scale = meanflow_noise_scale

        self.l1_head = l1_head.eval().to(self.device) if l1_head is not None else None
        self.cfm_head = cfm_head.eval().to(self.device) if cfm_head is not None else None
        self.meanflow_head = (
            meanflow_head.eval().to(self.device) if meanflow_head is not None else None
        )

        if space_type == AcousticSpaceType.SPACE_A_VOCOS_MEL:
            if vocos_space is None:
                raise ValueError("vocos_space required for SPACE_A_VOCOS_MEL.")
            self._vocos_stream: StreamingVocosSynthesizer | None = StreamingVocosSynthesizer(
                vocos_space, history_vocos_frames=12, ort_threads=2
            )
            self._mimi_stream: StreamingMimiSynthesizer | None = None
        else:
            if mimi_space is None:
                raise ValueError("mimi_space required for SPACE_B_MIMI_LATENT.")
            self._vocos_stream = None
            self._mimi_stream = StreamingMimiSynthesizer(mimi_space, history_frames=12)

        self._fe_state: CausalFrontendState | None = None
        self._flow_state: CausalFlowStreamingState | None = None
        self.reset()

    def reset(self) -> None:
        self._fe_state = self.frontend.init_state(batch_size=1, device=self.device)
        if self.mode == GenerativeMode.L1_REGRESSION:
            if self.l1_head is None:
                raise ValueError("Missing l1_head for L1_REGRESSION mode.")
            self._flow_state = self.l1_head.init_streaming_state(batch_size=1, device=self.device)
        elif self.mode in (GenerativeMode.CFM_2STEP, GenerativeMode.CFM_4STEP):
            if self.cfm_head is None:
                raise ValueError("Missing cfm_head for CFM mode.")
            k = 2 if self.mode == GenerativeMode.CFM_2STEP else 4
            self._flow_state = self.cfm_head.init_streaming_state(
                n_steps=k, cfg_scale=self.cfg_scale, batch_size=1, device=self.device
            )
        elif self.mode == GenerativeMode.MEANFLOW_1STEP:
            if self.meanflow_head is None:
                raise ValueError("Missing meanflow_head for MEANFLOW_1STEP mode.")
            self._flow_state = self.meanflow_head.init_streaming_state(
                batch_size=1, device=self.device
            )

        if self._vocos_stream is not None:
            self._vocos_stream.reset()
        if self._mimi_stream is not None:
            self._mimi_stream.reset()

    def _run_flow_step(
        self,
        cond_1d: torch.Tensor,
        speaker_id: torch.Tensor | None,
        seed_frame_idx: int,
    ) -> Float32Array:
        assert self._flow_state is not None
        if self.mode == GenerativeMode.L1_REGRESSION:
            assert self.l1_head is not None
            out = self.l1_head.step_sample(cond_1d, self._flow_state, speaker_id=speaker_id)
        elif self.mode in (GenerativeMode.CFM_2STEP, GenerativeMode.CFM_4STEP):
            assert self.cfm_head is not None
            k = 2 if self.mode == GenerativeMode.CFM_2STEP else 4
            gen = torch.Generator(device=self.device)
            gen.manual_seed(10000 + seed_frame_idx)
            x0 = torch.randn(
                (1, self.cfm_head.cfg.target_dim),
                generator=gen,
                dtype=cond_1d.dtype,
                device=self.device,
            )
            out = self.cfm_head.step_sample(
                cond_1d,
                self._flow_state,
                n_steps=k,
                cfg_scale=self.cfg_scale,
                x0_bd=x0,
                speaker_id=speaker_id,
            )
        else:
            assert self.meanflow_head is not None
            gen = torch.Generator(device=self.device)
            gen.manual_seed(10000 + seed_frame_idx)
            x0 = self.meanflow_noise_scale * torch.randn(
                (1, self.meanflow_head.cfg.target_dim),
                generator=gen,
                dtype=cond_1d.dtype,
                device=self.device,
            )
            out = self.meanflow_head.step_sample(
                cond_1d,
                self._flow_state,
                x0_bd=x0,
                noise_scale=self.meanflow_noise_scale,
                speaker_id=speaker_id,
            )
        res: Float32Array = out[0].detach().cpu().numpy().astype(np.float32)
        return res

    @torch.inference_mode()
    def stream_sequence(
        self,
        neural_50hz_tc: Float32Array,
        day_idx: int = 0,
        speaker_idx: int | None = None,
    ) -> tuple[Float32Array, list[int], StreamingLatencyReport]:
        """Run strict `20 ms` frame-by-frame streaming synthesis & record latency telemetry."""
        self.reset()
        assert self._fe_state is not None

        day_t = torch.tensor([day_idx], dtype=torch.long, device=self.device)
        spk_t = (
            torch.tensor([speaker_idx], dtype=torch.long, device=self.device)
            if speaker_idx is not None
            else None
        )

        fe_ms_list: list[float] = []
        flow_ms_list: list[float] = []
        voc_ms_list: list[float] = []
        tot_ms_list: list[float] = []

        pcm_chunks: list[Float32Array] = []
        emitted_phn_ids: list[int] = []
        prev_phn = 0

        for t in range(neural_50hz_tc.shape[0]):
            t_start = time.perf_counter()
            x_t = torch.as_tensor(
                neural_50hz_tc[t : t + 1], dtype=torch.float32, device=self.device
            )
            fe_out = self.frontend.step(x_t, day_t, self._fe_state)
            t_fe = time.perf_counter()

            phn_id = int(torch.argmax(fe_out.phn_logits[0]).item())
            if phn_id != prev_phn and phn_id > 0:
                emitted_phn_ids.append(phn_id)
            prev_phn = phn_id

            if self.space_type == AcousticSpaceType.SPACE_A_VOCOS_MEL:
                assert self._vocos_stream is not None
                feat_1d = self._run_flow_step(fe_out.cond_50hz, spk_t, seed_frame_idx=t)
                t_fl = time.perf_counter()
                pcm = self._vocos_stream.step_50hz(feat_1d, is_normalized=True)
                t_voc = time.perf_counter()
                pcm_chunks.append(pcm)

                fe_ms_list.append((t_fe - t_start) * 1000.0)
                flow_ms_list.append((t_fl - t_fe) * 1000.0)
                voc_ms_list.append((t_voc - t_fl) * 1000.0)
                tot_ms_list.append((t_voc - t_start) * 1000.0)
            else:
                assert self._mimi_stream is not None
                if fe_out.cond_12_5hz is not None:
                    feat_1d = self._run_flow_step(fe_out.cond_12_5hz, spk_t, seed_frame_idx=t // 4)
                    t_fl = time.perf_counter()
                    pcm = self._mimi_stream.step_12_5hz(feat_1d, is_projected=True)
                    t_voc = time.perf_counter()
                    pcm_chunks.append(pcm)

                    fe_ms_list.append((t_fe - t_start) * 1000.0)
                    flow_ms_list.append((t_fl - t_fe) * 1000.0)
                    voc_ms_list.append((t_voc - t_fl) * 1000.0)
                    tot_ms_list.append((t_voc - t_start) * 1000.0)

        if self._vocos_stream is not None:
            pcm_chunks.append(self._vocos_stream.flush())

        full_wav = (
            np.concatenate(pcm_chunks, axis=0) if pcm_chunks else np.zeros((0,), dtype=np.float32)
        )

        # Algorithmic buffering:
        # Space A: 20 ms bin + 1 Vocos hop (256 / 24000 = 10.67 ms) overlap holdback = 30.67 ms
        # Space B: 80 ms (4 * 20 ms) Mimi frame stride = 80.0 ms
        algo_ms = (
            20.0 + (VOCOS_HOP_SAMPLES / 24000.0) * 1000.0
            if self.space_type == AcousticSpaceType.SPACE_A_VOCOS_MEL
            else 80.0
        )
        tot_arr = np.asarray(tot_ms_list if tot_ms_list else [0.0], dtype=np.float64)
        p50_tot = float(np.percentile(tot_arr, 50))
        report = StreamingLatencyReport(
            space=self.space_type,
            mode=self.mode,
            num_neural_frames=int(neural_50hz_tc.shape[0]),
            frontend_p50_ms=round(float(np.median(fe_ms_list or [0.0])), 3),
            flow_p50_ms=round(float(np.median(flow_ms_list or [0.0])), 3),
            vocoder_p50_ms=round(float(np.median(voc_ms_list or [0.0])), 3),
            total_compute_p50_ms=round(p50_tot, 3),
            total_compute_p95_ms=round(float(np.percentile(tot_arr, 95)), 3),
            total_compute_p99_ms=round(float(np.percentile(tot_arr, 99)), 3),
            algorithmic_frame_plus_holdback_ms=round(algo_ms, 3),
            estimated_end_to_end_p50_ms=round(algo_ms + p50_tot, 3),
        )
        return full_wav, emitted_phn_ids, report


def stream_trial_over_lsl(
    runtime: StreamingNeuroFlowRuntime,
    neural_50hz_tc: Float32Array,
    day_idx: int = 0,
    speaker_idx: int | None = None,
) -> tuple[Float32Array, StreamingLatencyReport, float]:
    """Push `50 Hz` neural frames over a real `pylsl` stream & measure LSL transport + synthesis."""
    import pylsl

    n_frames, n_ch = neural_50hz_tc.shape
    stream_uid = f"neuroflow_lsl_{uuid.uuid4().hex[:8]}"
    info = pylsl.StreamInfo(
        name="NeuroFlowSpikes",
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
    wav, _, rep = runtime.stream_sequence(rx_tc, day_idx=day_idx, speaker_idx=speaker_idx)
    median_lsl_ms = round(float(np.median(lsl_hops_ms or [0.0])), 3)
    return wav, rep, median_lsl_ms
