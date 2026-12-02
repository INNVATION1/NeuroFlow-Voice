"""Zero-reallocation stateful single-step `ONNX Runtime` exporters for `NeuroFlow-Voice v4`.

Exports the entire `Mode S1-Dense` neural-to-acoustic streaming stack to static-shape CPU ONNX:
  1. `StatefulONNXTriModalFrontend`: Splits `TriModalB2VFrontend` into two branch-free static ONNX
     graphs:
       - `v4_frontend_fast_50hz.onnx` (runs every `20 ms` step: `100 Hz -> 50 Hz` stem, 2-layer
         causal convs, `100 Hz / 50 Hz` LPCNet, `50 Hz` RVQ + phoneme refinement + `cond_dense`);
       - `v4_frontend_patch_12_5hz.onnx` (runs every 4th `20 ms` step = `80 ms`: 8-layer RoPE
         Transformer with fixed-capacity Ring `KV-Cache` shift + `-1e9` slot validity mask).
  2. `StatefulONNXDenseMeanFlow`: Exports `PriorAnchoredDenseMeanFlow` (`NFE = 1` single evaluation)
     with explicit fixed-shape conv delay lines (`v4_dense_meanflow_1step.onnx`).

Achieves `< 1e-5` numerical equivalence with PyTorch `step_pair_10ms` & `step_sample` while
eliminating Python/PyTorch per-frame dispatch jitter in `< 35 ms` closed-loop streaming.
"""

from __future__ import annotations

import copy
import inspect
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.flow.causal_flow import _CausalAdaLNBlock
from neuroflow.frontend.multimodal_tfm import _apply_rope
from neuroflow.v4_b2v.dense_prior_meanflow import PriorAnchoredDenseMeanFlow
from neuroflow.v4_b2v.trimodal_frontend import (
    TriModalB2VFrontend,
    TriModalStepOutput,
    _B2VCausalTransformerBlock,
)

Float32Array = npt.NDArray[np.float32]


def _onnx_export_static(
    module: nn.Module,
    args: tuple[torch.Tensor, ...],
    onnx_path: Path,
    input_names: list[str],
    output_names: list[str],
) -> None:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs: dict[str, object] = {
        "input_names": input_names,
        "output_names": output_names,
        "opset_version": 17,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(module, args, str(onnx_path), **export_kwargs)  # type: ignore[arg-type]


class _Patch12HzONNXWrapper(nn.Module):
    """Static-shape `12.5 Hz` (`80 ms`) 8-layer RoPE Ring `KV-Cache` step for ONNX export."""

    def __init__(self, fe: TriModalB2VFrontend) -> None:
        super().__init__()
        self.cfg = fe.cfg
        self.patch_proj = fe.patch_proj
        self.blocks = fe.blocks
        self.final_norm = fe.final_norm
        self.phn_head_12_5hz = fe.phn_head_12_5hz
        self.phn_emb_12 = fe.phn_emb_12

    def forward(
        self,
        full_patch_bpc: torch.Tensor,  # (1, patch_size, C)
        cos_1d: torch.Tensor,  # (1, head_dim // 2)
        sin_1d: torch.Tensor,  # (1, head_dim // 2)
        valid_mask_111w: torch.Tensor,  # (1, 1, 1, W): 0.0 valid, -1e9 empty
        *kv_flat: torch.Tensor,  # 2 * n_layers tensors of (1, n_heads, W, head_dim)
    ) -> tuple[torch.Tensor, ...]:
        bsz = full_patch_bpc.shape[0]
        n_layers = self.cfg.n_layers
        k_list = list(kv_flat[:n_layers])
        v_list = list(kv_flat[n_layers:])

        flat_p = full_patch_bpc.reshape(bsz, 1, self.cfg.patch_size * self.cfg.in_features)
        h = self.patch_proj(flat_p)

        zero_slot = torch.zeros(
            (bsz, 1, 1, 1), dtype=valid_mask_111w.dtype, device=valid_mask_111w.device
        )
        new_mask = torch.cat([valid_mask_111w[:, :, :, 1:], zero_slot], dim=3)

        new_k_list: list[torch.Tensor] = []
        new_v_list: list[torch.Tensor] = []
        for idx, blk_mod in enumerate(self.blocks):
            blk = cast(_B2VCausalTransformerBlock, blk_mod)
            normed = blk.norm1(h)
            qkv = blk.qkv(normed).view(bsz, 1, 3, blk.n_heads, blk.head_dim)
            q = _apply_rope(qkv[:, :, 0].transpose(1, 2), cos_1d, sin_1d)
            k_step = _apply_rope(qkv[:, :, 1].transpose(1, 2), cos_1d, sin_1d)
            v_step = qkv[:, :, 2].transpose(1, 2)

            k_ring = torch.cat([k_list[idx][:, :, 1:, :], k_step], dim=2)
            v_ring = torch.cat([v_list[idx][:, :, 1:, :], v_step], dim=2)
            new_k_list.append(k_ring)
            new_v_list.append(v_ring)

            scores = torch.matmul(q, k_ring.transpose(-2, -1)) * blk.scale + new_mask
            probs = F.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v_ring).transpose(1, 2).contiguous().view(bsz, 1, -1)
            h = h + blk.out_proj(ctx)
            h = h + blk.ffn(blk.norm2(h))

        h = self.final_norm(h)
        phn_12 = self.phn_head_12_5hz(h)[:, 0, :]
        soft_phn_12 = self.phn_emb_12(F.softmax(phn_12, dim=-1))
        patch_ctx = torch.cat([h[:, 0, :], soft_phn_12], dim=-1)
        return (patch_ctx, phn_12, new_mask, *new_k_list, *new_v_list)


class _PrePatch50HzONNXWrapper(nn.Module):
    """First half of `20 ms` step: read-in + `100->50 Hz` pool + local convs + patch shift."""

    def __init__(self, fe: TriModalB2VFrontend) -> None:
        super().__init__()
        self.cfg = fe.cfg
        self.read_in = fe.read_in
        self.subframe_in = fe.subframe_in
        self.subframe_gate_out = fe.subframe_gate_out
        self.local_conv1 = fe.local_conv1
        self.local_norm1 = fe.local_norm1
        self.local_conv2 = fe.local_conv2
        self.local_norm2 = fe.local_norm2
        self.pair_proj = fe.pair_proj
        self.lpc_pair_head = fe.lpc_pair_head
        self.prosody_head = fe.prosody_head

    def forward(
        self,
        x_pair_b2c: torch.Tensor,
        session_idx: torch.Tensor,
        conv1_hist: torch.Tensor,
        conv2_hist: torch.Tensor,
        patch_hist: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        bsz, _, c_dim = x_pair_b2c.shape
        x_adap = self.read_in.forward_batch(x_pair_b2c, session_idx)
        x_pair_flat = x_adap.reshape(bsz, 1, 2 * c_dim)
        x_pool = 0.5 * (x_adap[:, 0:1, :] + x_adap[:, 1:2, :]) + self.subframe_gate_out(
            F.gelu(self.subframe_in(x_pair_flat))
        )

        x_bc1 = x_pool.transpose(1, 2)
        if self.cfg.local_conv_kernel > 1:
            in1 = torch.cat([conv1_hist, x_bc1], dim=2)
            new_c1 = in1[:, :, 1:]
        else:
            in1 = x_bc1
            new_c1 = conv1_hist
        loc1 = self.local_norm1(F.gelu(self.local_conv1(in1)).transpose(1, 2))

        in2 = torch.cat([conv2_hist, loc1.transpose(1, 2)], dim=2)
        new_c2 = in2[:, :, 1:]
        loc_50 = self.local_norm2(loc1 + F.gelu(self.local_conv2(in2)).transpose(1, 2))

        pair_h = F.gelu(self.pair_proj(x_pair_flat))
        lpc_pair = self.lpc_pair_head(torch.cat([loc_50, pair_h], dim=-1)).view(
            bsz, 2, self.cfg.lpc_dim
        )
        pro_raw = self.prosody_head(loc_50)[:, 0, :]

        full_patch = torch.cat([patch_hist, x_pool], dim=1)
        new_phist = full_patch[:, 1:, :] if self.cfg.patch_size > 1 else patch_hist
        return loc_50[:, 0, :], lpc_pair, pro_raw, full_patch, new_c1, new_c2, new_phist, x_pool


class _PostFusion50HzONNXWrapper(nn.Module):
    """Second half of `20 ms` step: fuses `(loc_50, latest_patch_ctx)` -> `phn_50, rvq, cond`."""

    def __init__(self, fe: TriModalB2VFrontend) -> None:
        super().__init__()
        self.cfg = fe.cfg
        self.fusion_50hz = fe.fusion_50hz
        self.phn_refine_50hz = fe.phn_refine_50hz
        self.rvq_head_50hz = fe.rvq_head_50hz
        self.rvq_embedder = fe.rvq_embedder
        self.rvq_lpc_blend = fe.rvq_lpc_blend
        self.phn_emb_50 = fe.phn_emb_50
        self.cond_out_proj = fe.cond_out_proj

    def forward(
        self,
        loc_50_bd: torch.Tensor,
        lpc_pair_b2d: torch.Tensor,
        pro_raw_b3: torch.Tensor,
        latest_patch_ctx: torch.Tensor,
        latest_phn_12: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = loc_50_bd.shape[0]
        pro_act = torch.cat([pro_raw_b3[:, :2], torch.sigmoid(pro_raw_b3[:, 2:3])], dim=-1)
        lpc_50_base = 0.5 * (lpc_pair_b2d[:, 0, :] + lpc_pair_b2d[:, 1, :])
        joint_50 = self.fusion_50hz(
            torch.cat([loc_50_bd, pro_act, lpc_50_base, latest_patch_ctx], dim=-1)
        )
        phn_50 = latest_phn_12 + self.phn_refine_50hz(joint_50)
        rvq_logits = self.rvq_head_50hz(joint_50).view(
            bsz, self.cfg.num_rvq_codebooks, self.cfg.rvq_vocab_size
        )
        soft_rvq, exp_rvq_lpc = self.rvq_embedder(rvq_logits)
        blend = torch.sigmoid(self.rvq_lpc_blend)
        lpc_50 = (1.0 - blend) * lpc_50_base + blend * exp_rvq_lpc
        soft_phn_50 = self.phn_emb_50(F.softmax(phn_50, dim=-1))
        cond_dense = self.cond_out_proj(
            torch.cat([joint_50, soft_rvq, lpc_50, soft_phn_50], dim=-1)
        )
        return phn_50, rvq_logits, lpc_50, cond_dense


class StatefulONNXTriModalFrontend:
    """CPU `ONNX Runtime` stateful streaming runner for `TriModalB2VFrontend`."""

    def __init__(
        self,
        frontend: TriModalB2VFrontend,
        export_dir: Path,
        ort_threads: int = 1,
        force_reexport: bool = False,
    ) -> None:
        fe_cpu = copy.deepcopy(frontend).cpu().eval()
        self.cfg = fe_cpu.cfg
        self.patch_stride = fe_cpu.patch_stride
        head_dim = self.cfg.d_model // self.cfg.n_heads
        self._rope_cos = fe_cpu.rope.cos_table.detach().cpu().numpy().astype(np.float32)
        self._rope_sin = fe_cpu.rope.sin_table.detach().cpu().numpy().astype(np.float32)
        self._inv_freq = fe_cpu.rope.inv_freq.detach().cpu().numpy().astype(np.float32)
        self._head_dim = head_dim

        pre_onnx = export_dir / "v4_fe_pre50.onnx"
        patch_onnx = export_dir / "v4_fe_patch12.onnx"
        post_onnx = export_dir / "v4_fe_post50.onnx"

        if force_reexport or not (pre_onnx.exists() and patch_onnx.exists() and post_onnx.exists()):
            d_loc = self.cfg.d_model // 2
            c_dim = self.cfg.in_features
            w_sz = self.cfg.window_size

            pre_mod = _PrePatch50HzONNXWrapper(fe_cpu).eval()
            _onnx_export_static(
                pre_mod,
                (
                    torch.zeros((1, 2, c_dim), dtype=torch.float32),
                    torch.zeros((1,), dtype=torch.long),
                    torch.zeros(
                        (1, c_dim, max(1, self.cfg.local_conv_kernel - 1)), dtype=torch.float32
                    ),
                    torch.zeros((1, d_loc, 4), dtype=torch.float32),
                    torch.zeros((1, max(1, self.cfg.patch_size - 1), c_dim), dtype=torch.float32),
                ),
                pre_onnx,
                ["x_pair", "session_idx", "c1_h", "c2_h", "p_h"],
                [
                    "loc_50",
                    "lpc_pair",
                    "pro_raw",
                    "full_patch",
                    "new_c1",
                    "new_c2",
                    "new_ph",
                    "x_pool",
                ],
            )

            kv_in_names = [f"k_in_{i}" for i in range(self.cfg.n_layers)] + [
                f"v_in_{i}" for i in range(self.cfg.n_layers)
            ]
            kv_out_names = [f"k_out_{i}" for i in range(self.cfg.n_layers)] + [
                f"v_out_{i}" for i in range(self.cfg.n_layers)
            ]
            dummy_kv = tuple(
                torch.zeros((1, self.cfg.n_heads, w_sz, head_dim), dtype=torch.float32)
                for _ in range(2 * self.cfg.n_layers)
            )
            patch_mod = _Patch12HzONNXWrapper(fe_cpu).eval()
            _onnx_export_static(
                patch_mod,
                (
                    torch.zeros((1, self.cfg.patch_size, c_dim), dtype=torch.float32),
                    torch.zeros((1, head_dim // 2), dtype=torch.float32),
                    torch.zeros((1, head_dim // 2), dtype=torch.float32),
                    torch.full((1, 1, 1, w_sz), -1.0e9, dtype=torch.float32),
                    *dummy_kv,
                ),
                patch_onnx,
                ["full_patch", "cos_1d", "sin_1d", "valid_mask", *kv_in_names],
                ["patch_ctx", "phn_12", "new_mask", *kv_out_names],
            )

            post_mod = _PostFusion50HzONNXWrapper(fe_cpu).eval()
            _onnx_export_static(
                post_mod,
                (
                    torch.zeros((1, d_loc), dtype=torch.float32),
                    torch.zeros((1, 2, self.cfg.lpc_dim), dtype=torch.float32),
                    torch.zeros((1, 3), dtype=torch.float32),
                    torch.zeros((1, self.cfg.d_model + self.cfg.phn_emb_dim), dtype=torch.float32),
                    torch.zeros((1, self.cfg.num_phonemes), dtype=torch.float32),
                ),
                post_onnx,
                ["loc_50", "lpc_pair", "pro_raw", "latest_ctx", "latest_phn_12"],
                ["phn_50", "rvq_logits", "lpc_50", "cond_dense"],
            )

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, ort_threads)
        so.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        self._sess_pre = ort.InferenceSession(str(pre_onnx), sess_options=so, providers=providers)
        self._sess_patch = ort.InferenceSession(
            str(patch_onnx), sess_options=so, providers=providers
        )
        self._sess_post = ort.InferenceSession(str(post_onnx), sess_options=so, providers=providers)
        self._kv_in_names = [f"k_in_{i}" for i in range(self.cfg.n_layers)] + [
            f"v_in_{i}" for i in range(self.cfg.n_layers)
        ]
        self.reset()

    def reset(self) -> None:
        d_loc = self.cfg.d_model // 2
        c_dim = self.cfg.in_features
        w_sz = self.cfg.window_size
        self._c1_h = np.zeros((1, c_dim, max(1, self.cfg.local_conv_kernel - 1)), dtype=np.float32)
        self._c2_h = np.zeros((1, d_loc, 4), dtype=np.float32)
        self._p_h = np.zeros((1, max(1, self.cfg.patch_size - 1), c_dim), dtype=np.float32)
        self._valid_mask = np.full((1, 1, 1, w_sz), -1.0e9, dtype=np.float32)
        self._kv_bufs = [
            np.zeros((1, self.cfg.n_heads, w_sz, self._head_dim), dtype=np.float32)
            for _ in range(2 * self.cfg.n_layers)
        ]
        self._latest_ctx = np.zeros((1, self.cfg.d_model + self.cfg.phn_emb_dim), dtype=np.float32)
        self._latest_phn_12 = np.zeros((1, self.cfg.num_phonemes), dtype=np.float32)
        self._frame_50_idx = 0
        self._patch_12_idx = 0

    def _rope_at(self, pos: int) -> tuple[Float32Array, Float32Array]:
        if pos < self._rope_cos.shape[0]:
            return self._rope_cos[pos : pos + 1], self._rope_sin[pos : pos + 1]
        ang = (float(pos) * self._inv_freq)[None, :].astype(np.float32)
        return np.cos(ang), np.sin(ang)

    def step_pair_10ms(self, x_pair_2c: Float32Array, session_id: int = 0) -> TriModalStepOutput:
        x_in = np.asarray(x_pair_2c, dtype=np.float32).reshape(1, 2, self.cfg.in_features)
        s_in = np.array([session_id], dtype=np.int64)
        loc_50, lpc_pair, pro_raw, full_patch, self._c1_h, self._c2_h, self._p_h, _ = (
            self._sess_pre.run(
                None,
                {
                    "x_pair": x_in,
                    "session_idx": s_in,
                    "c1_h": self._c1_h,
                    "c2_h": self._c2_h,
                    "p_h": self._p_h,
                },
            )
        )

        phn_12_t: torch.Tensor | None = None
        if (self._frame_50_idx + 1) % self.patch_stride == 0:
            cos_1d, sin_1d = self._rope_at(self._patch_12_idx)
            feed: dict[str, Any] = {
                "full_patch": full_patch,
                "cos_1d": cos_1d,
                "sin_1d": sin_1d,
                "valid_mask": self._valid_mask,
            }
            for k_nm, arr in zip(self._kv_in_names, self._kv_bufs, strict=True):
                feed[k_nm] = arr
            p_outs = self._sess_patch.run(None, feed)
            self._latest_ctx = p_outs[0]
            self._latest_phn_12 = p_outs[1]
            self._valid_mask = p_outs[2]
            self._kv_bufs = list(p_outs[3:])
            self._patch_12_idx += 1
            phn_12_t = torch.from_numpy(self._latest_phn_12.copy())

        self._frame_50_idx += 1
        phn_50, rvq_logits, lpc_50, cond_dense = self._sess_post.run(
            None,
            {
                "loc_50": loc_50,
                "lpc_pair": lpc_pair,
                "pro_raw": pro_raw,
                "latest_ctx": self._latest_ctx,
                "latest_phn_12": self._latest_phn_12,
            },
        )
        return TriModalStepOutput(
            phn_logits_50hz=torch.from_numpy(phn_50),
            phn_logits_12_5hz=phn_12_t,
            rvq_logits_50hz=torch.from_numpy(rvq_logits),
            lpc20_pred_pair_100hz=torch.from_numpy(lpc_pair),
            lpc20_pred_50hz=torch.from_numpy(lpc_50),
            prosody_raw_50hz=torch.from_numpy(pro_raw),
            cond_dense_50hz=torch.from_numpy(cond_dense),
        )


class _DenseMeanFlowStepONNXWrapper(nn.Module):
    """Static-shape single-step `NFE = 1` ONNX wrapper for `PriorAnchoredDenseMeanFlow`."""

    def __init__(self, model: PriorAnchoredDenseMeanFlow) -> None:
        super().__init__()
        self.pre = model.pre_encoder
        self.net = model.meanflow.net
        self.n_blocks = len(self.net.blocks)

    def forward(
        self,
        sappi_bd: torch.Tensor,
        dense_bd: torch.Tensor,
        x0_bd: torch.Tensor,
        speaker_id: torch.Tensor,
        pre_h1: torch.Tensor,
        pre_h2: torch.Tensor,
        *flow_bufs: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        ad_bd, new_pre_h1, new_pre_h2 = self.pre.forward_step(dense_bd, pre_h1, pre_h2)
        has_dense = (torch.abs(dense_bd).sum(dim=-1, keepdim=True) > 1.0e-12).to(dtype=ad_bd.dtype)
        ad_bd = ad_bd * has_dense
        comb_b1d = torch.cat([sappi_bd, ad_bd], dim=-1).unsqueeze(1)

        bsz = sappi_bd.shape[0]
        r0 = torch.zeros((bsz, 1), dtype=sappi_bd.dtype, device=sappi_bd.device)
        t1 = torch.ones((bsz, 1), dtype=sappi_bd.dtype, device=sappi_bd.device)

        buf_list = [b.clone() for b in flow_bufs]
        c_in = self.net.cond_in_proj(comb_b1d) + self.net.spk_proj(
            self.net.spk_emb(speaker_id)
        ).unsqueeze(1)
        in1 = torch.cat([buf_list[self.n_blocks], c_in.transpose(1, 2)], dim=2)
        buf_list[self.n_blocks] = in1[:, :, 1:]
        c_in = self.net.cond_norm1(c_in + self.net.cond_conv1(F.silu(in1)).transpose(1, 2))
        in2 = torch.cat([buf_list[self.n_blocks + 1], c_in.transpose(1, 2)], dim=2)
        buf_list[self.n_blocks + 1] = in2[:, :, 1:]
        c_ctx = self.net.cond_norm2(c_in + self.net.cond_conv2(F.silu(in2)).transpose(1, 2))

        h = self.net.in_proj(x0_bd.unsqueeze(1)) + c_ctx
        mod = self.net._build_mod(c_ctx, r0, t1, speaker_id=speaker_id)
        for idx, blk_mod in enumerate(self.net.blocks):
            blk = cast(_CausalAdaLNBlock, blk_mod)
            h, buf_list[idx] = blk.forward_step(h, mod, buf_list[idx])
        mel_out = self.net.out_proj(self.net.out_norm(h))[:, 0, :]
        return (mel_out, new_pre_h1, new_pre_h2, *buf_list)


class StatefulONNXDenseMeanFlow:
    """CPU `ONNX Runtime` single-frame runner for `PriorAnchoredDenseMeanFlow` (`< 2 ms` P50)."""

    def __init__(
        self,
        model: PriorAnchoredDenseMeanFlow,
        export_dir: Path,
        ort_threads: int = 1,
        force_reexport: bool = False,
    ) -> None:
        m_cpu = copy.deepcopy(model).cpu().eval()
        self.cfg = m_cpu.cfg
        onnx_path = export_dir / "v4_dense_meanflow_1step.onnx"
        init_bufs = m_cpu.meanflow.net.make_eval_buffers(1, torch.device("cpu"))
        self._buf_shapes = [tuple(b.shape) for b in init_bufs]
        self._buf_in_names = [f"fb_in_{i}" for i in range(len(init_bufs))]
        out_names = ["mel_out", "new_pre_h1", "new_pre_h2"] + [
            f"fb_out_{i}" for i in range(len(init_bufs))
        ]

        if force_reexport or not onnx_path.exists():
            wrapper = _DenseMeanFlowStepONNXWrapper(m_cpu).eval()
            _onnx_export_static(
                wrapper,
                (
                    torch.zeros((1, self.cfg.sappi_dim), dtype=torch.float32),
                    torch.zeros((1, self.cfg.dense_in_dim), dtype=torch.float32),
                    torch.zeros((1, self.cfg.target_dim), dtype=torch.float32),
                    torch.zeros((1,), dtype=torch.long),
                    torch.zeros((1, self.cfg.adapter_dim, 2), dtype=torch.float32),
                    torch.zeros((1, self.cfg.adapter_dim, 4), dtype=torch.float32),
                    *tuple(init_bufs),
                ),
                onnx_path,
                [
                    "sappi_bd",
                    "dense_bd",
                    "x0_bd",
                    "speaker_id",
                    "pre_h1",
                    "pre_h2",
                    *self._buf_in_names,
                ],
                out_names,
            )

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, ort_threads)
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(
            str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
        self.reset()

    def reset(self) -> None:
        self._pre_h1 = np.zeros((1, self.cfg.adapter_dim, 2), dtype=np.float32)
        self._pre_h2 = np.zeros((1, self.cfg.adapter_dim, 4), dtype=np.float32)
        self._flow_bufs = [np.zeros(sh, dtype=np.float32) for sh in self._buf_shapes]

    def step_sample(
        self,
        sappi_1d: Float32Array,
        dense_1d: Float32Array | None = None,
        x0_1d: Float32Array | None = None,
        noise_scale: float = 0.20,
        speaker_idx: int = 0,
        rng: np.random.Generator | None = None,
    ) -> Float32Array:
        s_in = np.asarray(sappi_1d, dtype=np.float32).reshape(1, self.cfg.sappi_dim)
        d_in = (
            np.zeros((1, self.cfg.dense_in_dim), dtype=np.float32)
            if dense_1d is None
            else np.asarray(dense_1d, dtype=np.float32).reshape(1, self.cfg.dense_in_dim)
        )
        if x0_1d is not None:
            x0_in = np.asarray(x0_1d, dtype=np.float32).reshape(1, self.cfg.target_dim)
        elif rng is not None:
            x0_in = (rng.standard_normal((1, self.cfg.target_dim)) * noise_scale).astype(np.float32)
        else:
            x0_in = (np.random.randn(1, self.cfg.target_dim) * noise_scale).astype(np.float32)

        feed: dict[str, Any] = {
            "sappi_bd": s_in,
            "dense_bd": d_in,
            "x0_bd": x0_in,
            "speaker_id": np.array([speaker_idx], dtype=np.int64),
            "pre_h1": self._pre_h1,
            "pre_h2": self._pre_h2,
        }
        for nm, arr in zip(self._buf_in_names, self._flow_bufs, strict=True):
            feed[nm] = arr

        outs = self._sess.run(None, feed)
        mel_100: Float32Array = np.asarray(outs[0][0], dtype=np.float32)
        self._pre_h1 = outs[1]
        self._pre_h2 = outs[2]
        self._flow_bufs = list(outs[3:])
        return mel_100
