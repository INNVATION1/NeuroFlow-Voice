#!/usr/bin/env python3
"""Isolated `.venv_ubm` Worker: Fine-Tune Meta `Universal Brain (iEEG)` & Export Teacher Targets.

Runs inside `.venv_ubm` (Python 3.12 + PyTorch >= 2.10 + `universal-brain` `v0.1.1`) so `torchtitan`
and `neuraltrain` dependencies stay 100% isolated from `Project_NeuroFlow_Voice/.venv`.

Responsibilities:
  1. For each requested model size (`xtiny`, `tiny`, `small`, `base`):
     - **Stage A1 (`ubm_<size>_frozen`)**: Freeze 100% of `Universal Brain` iEEG encoder, extract
       exact spatial-temporal tokens on `train / val / test`, train `UBMSpatialTemporalBridge`
       strictly on `train`, and save `test_preds_<size>_frozen.npz`;
     - **Stage A2 (`ubm_<size>_lora`)**: Inject zero-init `Rank-16 LoRA` into top 50% attention
       projections (`wq, wk, wv, wo`) and jointly fine-tune (`LP-FT`) with `BF16` mixed precision
       strictly on `train`, saving `test_preds_<size>_lora.npz`.
  2. Using the best validation teacher (`primary_size` LoRA vs Frozen selected strictly on `val`),
     export **`train_teacher_targets.npz`** (`384D` `latent_50hz` + `41D` `phn_logits_50hz` for
     `train` trials ONLY — `0.0` `val/test` leakage!) for Stage B causal student distillation.
"""

from __future__ import annotations

import argparse
import copy
import gc
import importlib.util
import json
import math
import time
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]


def _load_bridge_module() -> Any:
    bridge_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "neuroflow"
        / "ubm_ieeg"
        / "ubm_bridge_models.py"
    )
    spec = importlib.util.spec_from_file_location("_ubm_bridge_models", bridge_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load bridge module from {bridge_path}")
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["_ubm_bridge_models"] = mod
    spec.loader.exec_module(mod)
    return mod


class _MockUBMEncoder(nn.Module):
    """Lightweight deterministic mock encoder used ONLY when `--mock-ubm` is requested in CI."""

    def __init__(self, width: int = 192) -> None:
        super().__init__()
        self.width = width
        self.patch_cnn = nn.Conv1d(1, width, kernel_size=25, stride=250)
        self.wq = nn.Linear(width, width)
        self.wk = nn.Linear(width, width)
        self.wv = nn.Linear(width, width)
        self.wo = nn.Linear(width, width)
        self.pos_proj = nn.Linear(3, width)

    def forward(self, x: torch.Tensor, channel_positions: torch.Tensor) -> torch.Tensor:
        bsz, n_ch, n_samp = x.shape
        n_p = n_samp // 250
        patches = self.patch_cnn(x.reshape(bsz * n_ch, 1, n_p * 250)).transpose(1, 2)
        tok = patches.reshape(bsz, n_ch, n_p, self.width)
        tok = tok + self.pos_proj(channel_positions).unsqueeze(2)
        flat = tok.reshape(bsz, n_ch * n_p, self.width)
        h: torch.Tensor = self.wo(F.gelu(self.wq(flat) + self.wk(flat) + self.wv(flat)))
        out_tok: torch.Tensor = flat + 0.2 * h
        return out_tok


def _bf16_ctx(dev: torch.device) -> AbstractContextManager[Any]:
    # Only enable BF16 autocast on Ampere+ (`sm_80+`); sm_70/sm_75 (V100/T4) lack BF16 Tensor Cores!
    if dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _ubm_width(size: str) -> int:
    return {"xtiny": 128, "tiny": 192, "small": 384, "base": 768}.get(size, 384)


def _load_ubm_ieeg_encoder(size: str, device: torch.device, mock: bool = False) -> nn.Module:
    if mock:
        return _MockUBMEncoder(width=_ubm_width(size)).to(device).eval()
    from universal_brain import load_encoder

    enc: nn.Module = load_encoder(size, device="ieeg", progress=False).to(device)
    try:
        from neuraltrain.pretrain.encoder import checkpoint_activations

        if size in ("small", "base", "large"):
            checkpoint_activations(enc)
    except Exception:
        pass
    return enc.eval()


def _load_raw_suite_for_worker(
    suite_cache_dir: Path,
) -> tuple[dict[str, Any], Float32Array, npt.NDArray[np.bool_], dict[str, list[dict[str, Any]]]]:
    manifest = json.loads((suite_cache_dir / "suite_manifest.json").read_text(encoding="utf-8"))
    geo = np.load(suite_cache_dir / "geometry.npz", allow_pickle=False)
    ubm_pos = np.asarray(geo["ubm_pos"], dtype=np.float32)
    ch_valid = np.asarray(geo["ch_valid"], dtype=np.bool_)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for rec in manifest["trials"]:
        sp = str(rec["split"])
        if sp not in splits:
            continue
        z = np.load(suite_cache_dir / "trials" / rec["file"], allow_pickle=False)
        ieeg_500 = np.asarray(z["ieeg_500"], dtype=np.float32)
        # Ensure exact multiple of 250 samples (`0.5 s` UBM patch size)
        n_p = max(1, ieeg_500.shape[1] // 250)
        ieeg_500 = ieeg_500[:, : n_p * 250]
        t_50 = n_p * 25
        splits[sp].append(
            {
                "trial_id": str(rec["trial_id"]),
                "ieeg_500": ieeg_500,
                "phn_ctc": np.asarray(z["phn_ctc"], dtype=np.int64),
                "phn_50": np.asarray(z["phn_50"], dtype=np.int64)[:t_50],
                "pro_50": np.asarray(z["pro_50"], dtype=np.float32)[:t_50],
                "t_50": t_50,
            }
        )
    return manifest, ubm_pos, ch_valid, splits


def _bridge_loss(
    out: Any,
    items: list[dict[str, Any]],
    device: torch.device,
) -> torch.Tensor:
    bsz = len(items)
    t_50 = int(out.phn_logits_50hz.shape[1])
    phn_50_np = np.full((bsz, t_50), -100, dtype=np.int64)
    pro_50_np = np.zeros((bsz, t_50, 3), dtype=np.float32)
    ctc_seqs: list[Int64Array] = []
    ctc_lens: list[int] = []
    in_lens_12: list[int] = []
    max_12 = int(out.phn_logits_12_5hz.shape[1])

    for i, it in enumerate(items):
        tu = min(t_50, len(it["phn_50"]))
        phn_50_np[i, :tu] = it["phn_50"][:tu]
        pro_50_np[i, :tu] = it["pro_50"][:tu]
        l12 = max(1, min(max_12, tu // 4))
        in_lens_12.append(l12)
        c_seq = it["phn_ctc"][: max(1, l12 - 1)]
        ctc_seqs.append(c_seq)
        ctc_lens.append(len(c_seq))

    phn_t = torch.from_numpy(phn_50_np).to(device)
    pro_t = torch.from_numpy(pro_50_np).to(device)
    l_ce = F.cross_entropy(
        out.phn_logits_50hz.float().reshape(bsz * t_50, -1),
        phn_t.reshape(bsz * t_50),
        ignore_index=-100,
    )
    pro_p = out.prosody_pred_50hz.float()
    l_pro = F.smooth_l1_loss(pro_p[..., :2], pro_t[..., :2], beta=0.25) + 0.5 * (
        F.binary_cross_entropy_with_logits(pro_p[..., 2], torch.clamp(pro_t[..., 2], 0.0, 1.0))
    )

    lp_12 = F.log_softmax(out.phn_logits_12_5hz.float(), dim=-1).transpose(0, 1)
    ctc_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    ctc_cat = torch.from_numpy(np.concatenate(ctc_seqs, axis=0)).to(device)
    in_t = torch.tensor(in_lens_12, dtype=torch.long, device=device)
    tg_t = torch.tensor(ctc_lens, dtype=torch.long, device=device)
    if device.type == "cuda":
        l_ctc = ctc_fn(lp_12, ctc_cat, in_t, tg_t)
    else:
        l_ctc = ctc_fn(lp_12.cpu(), ctc_cat.cpu(), in_t.cpu(), tg_t.cpu()).to(device)

    res_loss: torch.Tensor = l_ctc + 0.65 * l_ce + 0.35 * l_pro
    return res_loss


@torch.no_grad()
def _extract_frozen_tokens(
    encoder: nn.Module,
    items: list[dict[str, Any]],
    ubm_pos: Float32Array,
    device: torch.device,
    sub_batch: int = 16,
) -> list[torch.Tensor]:
    encoder.eval()
    tokens_cpu: list[torch.Tensor] = []
    pos_1 = torch.from_numpy(ubm_pos).unsqueeze(0).to(device)
    for s0 in range(0, len(items), sub_batch):
        chunk = items[s0 : s0 + sub_batch]
        x_b = torch.from_numpy(np.stack([c["ieeg_500"] for c in chunk], axis=0)).to(device)
        p_b = pos_1.expand(len(chunk), -1, -1)
        with _bf16_ctx(device):
            tok = encoder(x_b, channel_positions=p_b)
        for j in range(len(chunk)):
            tokens_cpu.append(tok[j].to(dtype=torch.float16, device="cpu"))
    return tokens_cpu


@torch.no_grad()
def _val_loss_frozen_tokens(
    bridge: nn.Module,
    val_tokens: list[torch.Tensor],
    val_items: list[dict[str, Any]],
    n_ch: int,
    ch_mask_1: torch.Tensor,
    device: torch.device,
    sub_batch: int = 16,
) -> float:
    if not val_items:
        return 0.0
    bridge.eval()
    losses: list[float] = []
    weights: list[int] = []
    for s0 in range(0, len(val_items), sub_batch):
        c_tok = torch.stack(val_tokens[s0 : s0 + sub_batch], dim=0).to(
            device=device, dtype=torch.float32
        )
        c_it = val_items[s0 : s0 + sub_batch]
        out = bridge(
            c_tok,
            n_channels=n_ch,
            channel_valid_mask=ch_mask_1.expand(len(c_it), -1),
            target_frames_50hz=c_it[0]["t_50"],
        )
        losses.append(float(_bridge_loss(out, c_it, device).item()))
        weights.append(len(c_it))
    tot_w = float(sum(weights))
    return sum(l_v * float(w_v) for l_v, w_v in zip(losses, weights, strict=False)) / max(
        1.0, tot_w
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Universal Brain iEEG fine-tuning & teacher worker."
    )
    parser.add_argument("--suite-cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", default=["tiny", "small", "base"])
    parser.add_argument("--primary-size", type=str, default="small")
    parser.add_argument("--probe-steps", type=int, default=700)
    parser.add_argument("--lora-steps", type=int, default=900)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--mock-ubm", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bm = _load_bridge_module()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    manifest, ubm_pos, ch_valid, splits = _load_raw_suite_for_worker(args.suite_cache_dir)
    n_ch = int(manifest["n_raw_channels"])
    ch_mask_1 = torch.from_numpy(ch_valid).unsqueeze(0).to(dev)
    pos_1 = torch.from_numpy(ubm_pos).unsqueeze(0).to(dev)

    summary: dict[str, Any] = {
        "suite_name": manifest["suite_name"],
        "device": str(dev),
        "sizes_evaluated": {},
    }

    best_primary_train_export: dict[str, Float32Array] | None = None
    best_global_val_loss = float("inf")
    rng = np.random.default_rng(2026)
    torch.manual_seed(2026)

    def _save_split_preds(
        dst_npz: Path,
        br: nn.Module,
        toks: list[torch.Tensor],
        split_items: list[dict[str, Any]],
    ) -> None:
        preds: dict[str, Float32Array] = {}
        br.eval()
        with torch.no_grad():
            for tok_i, it in zip(toks, split_items, strict=False):
                o_s = br(
                    tok_i.unsqueeze(0).to(device=dev, dtype=torch.float32),
                    n_channels=n_ch,
                    channel_valid_mask=ch_mask_1,
                    target_frames_50hz=it["t_50"],
                )
                tid = it["trial_id"]
                preds[f"{tid}__p12"] = o_s.phn_logits_12_5hz[0].cpu().numpy().astype(np.float32)
                preds[f"{tid}__p50"] = o_s.phn_logits_50hz[0].cpu().numpy().astype(np.float32)
                preds[f"{tid}__pro"] = o_s.prosody_pred_50hz[0].cpu().numpy().astype(np.float32)
        cast(Any, np.savez)(dst_npz, **preds)

    for sz in args.sizes:
        t_sz0 = time.perf_counter()
        enc = _load_ubm_ieeg_encoder(sz, dev, mock=args.mock_ubm)
        ubm_dim = _ubm_width(sz)

        # --- Stage A1: Frozen Universal Brain + Attentive Spatial-Temporal Bridge ---
        tr_tok = _extract_frozen_tokens(enc, splits["train"], ubm_pos, dev)
        va_tok = _extract_frozen_tokens(enc, splits["val"], ubm_pos, dev)
        te_tok = _extract_frozen_tokens(enc, splits["test"], ubm_pos, dev)

        cfg_b = bm.UBMBridgeConfig(ubm_dim=ubm_dim, bridge_dim=384)
        bridge = bm.UBMSpatialTemporalBridge(cfg_b).to(dev)
        opt_p = torch.optim.AdamW(bridge.parameters(), lr=1.4e-3, weight_decay=1.8e-2)

        n_tr = len(splits["train"])
        best_probe_val = float("inf")
        best_probe_sd: dict[str, torch.Tensor] | None = None
        probe_chk = max(20, args.probe_steps // 6)
        bridge.train()
        for st in range(1, args.probe_steps + 1):
            prog = float(st) / float(max(1, args.probe_steps))
            for pg in opt_p.param_groups:
                pg["lr"] = 1.4e-3 * (0.08 + 0.46 * (1.0 + math.cos(math.pi * prog)))
            bsz = min(args.batch_size, n_tr)
            picks = rng.choice(n_tr, size=bsz, replace=(n_tr < bsz))
            tok_b = torch.stack([tr_tok[int(i)] for i in picks], dim=0).to(
                device=dev, dtype=torch.float32
            )
            b_items = [splits["train"][int(i)] for i in picks]
            out = bridge(
                tok_b,
                n_channels=n_ch,
                channel_valid_mask=ch_mask_1.expand(bsz, -1),
                target_frames_50hz=b_items[0]["t_50"],
            )
            loss = _bridge_loss(out, b_items, dev)
            opt_p.zero_grad(set_to_none=True)
            torch.autograd.backward(loss)
            nn.utils.clip_grad_norm_(bridge.parameters(), 2.0)
            opt_p.step()

            if splits["val"] and (st % probe_chk == 0 or st == args.probe_steps):
                v_cur = _val_loss_frozen_tokens(
                    bridge, va_tok, splits["val"], n_ch, ch_mask_1, dev
                )
                if v_cur < best_probe_val:
                    best_probe_val = v_cur
                    best_probe_sd = {
                        k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()
                    }
                bridge.train()

        if best_probe_sd is not None:
            bridge.load_state_dict(best_probe_sd)
        val_loss_frozen = _val_loss_frozen_tokens(
            bridge, va_tok, splits["val"], n_ch, ch_mask_1, dev
        )

        # Save Stage A1 Frozen val & test predictions
        _save_split_preds(
            args.out_dir / f"val_preds_ubm_{sz}_frozen.npz", bridge, va_tok, splits["val"]
        )
        _save_split_preds(
            args.out_dir / f"test_preds_ubm_{sz}_frozen.npz", bridge, te_tok, splits["test"]
        )
        frozen_bridge_copy = copy.deepcopy(bridge)

        # --- Stage A2: LP-FT (`ZeroInitLoRALinear` injected into top 50% UBM attention blocks) ---
        lora_params = bm.inject_ubm_lora(enc, rank=16, alpha=16.0, top_fraction=0.50)
        vram_gb = (
            float(torch.cuda.get_device_properties(dev).total_memory) / (1024.0**3)
            if dev.type == "cuda"
            else 64.0
        )
        max_lora_b = (6 if sz == "base" else 12) if vram_gb < 20.0 else (8 if sz == "base" else 16)
        lora_bsz = min(args.batch_size, max_lora_b, n_tr)
        opt_ft = torch.optim.AdamW(
            [
                {"params": list(bridge.parameters()), "lr": 2.5e-4},
                {"params": lora_params, "lr": 9.0e-5},
            ],
            weight_decay=1.5e-2,
        )
        # Initialize best LoRA checkpoint at Step 0 (= exact Frozen LP model, zero-init LoRA!)
        best_lora_val = val_loss_frozen
        best_lora_br_sd = {k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()}
        best_lora_enc_tensors = [p.detach().cpu().clone() for p in lora_params]
        lora_chk = max(20, args.lora_steps // 4)

        enc.train()
        bridge.train()
        for st in range(1, args.lora_steps + 1):
            prog = float(st) / float(max(1, args.lora_steps))
            mul = 0.10 + 0.45 * (1.0 + math.cos(math.pi * prog))
            opt_ft.param_groups[0]["lr"] = 2.5e-4 * mul
            opt_ft.param_groups[1]["lr"] = 9.0e-5 * mul

            picks = rng.choice(n_tr, size=lora_bsz, replace=(n_tr < lora_bsz))
            b_items = [splits["train"][int(i)] for i in picks]
            x_b = torch.from_numpy(np.stack([c["ieeg_500"] for c in b_items], axis=0)).to(dev)
            x_b = x_b + 0.05 * torch.randn_like(x_b)
            p_b = pos_1.expand(lora_bsz, -1, -1)

            with _bf16_ctx(dev):
                tok_ft = enc(x_b, channel_positions=p_b)
                out_ft = bridge(
                    tok_ft,
                    n_channels=n_ch,
                    channel_valid_mask=ch_mask_1.expand(lora_bsz, -1),
                    target_frames_50hz=b_items[0]["t_50"],
                )
                loss_ft = _bridge_loss(out_ft, b_items, dev)
            opt_ft.zero_grad(set_to_none=True)
            torch.autograd.backward(loss_ft)
            nn.utils.clip_grad_norm_([*bridge.parameters(), *lora_params], 2.0)
            opt_ft.step()

            if splits["val"] and (st % lora_chk == 0 or st == args.lora_steps):
                va_tok_cur = _extract_frozen_tokens(enc, splits["val"], ubm_pos, dev, sub_batch=8)
                v_l = _val_loss_frozen_tokens(
                    bridge, va_tok_cur, splits["val"], n_ch, ch_mask_1, dev
                )
                del va_tok_cur
                if v_l < best_lora_val:
                    best_lora_val = v_l
                    best_lora_br_sd = {
                        k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()
                    }
                    best_lora_enc_tensors = [p.detach().cpu().clone() for p in lora_params]
                enc.train()
                bridge.train()

        bridge.load_state_dict(best_lora_br_sd)
        with torch.no_grad():
            for p_dst, p_saved in zip(lora_params, best_lora_enc_tensors, strict=True):
                p_dst.copy_(p_saved.to(p_dst.device))
        enc.eval()
        bridge.eval()
        va_tok_lora = _extract_frozen_tokens(enc, splits["val"], ubm_pos, dev, sub_batch=8)
        val_loss_lora = _val_loss_frozen_tokens(
            bridge, va_tok_lora, splits["val"], n_ch, ch_mask_1, dev
        )

        # Save Stage A2 LoRA val & test predictions
        te_tok_lora = _extract_frozen_tokens(enc, splits["test"], ubm_pos, dev, sub_batch=8)
        _save_split_preds(
            args.out_dir / f"val_preds_ubm_{sz}_lora.npz", bridge, va_tok_lora, splits["val"]
        )
        _save_split_preds(
            args.out_dir / f"test_preds_ubm_{sz}_lora.npz", bridge, te_tok_lora, splits["test"]
        )

        # Export `train`-only teacher targets from the single lowest-`val` `(size, mode)` teacher
        # via streaming mini-batches so peak RAM stays flat on 256-ch multi-thousand-trial suites!
        sz_best_val = min(val_loss_frozen, val_loss_lora)
        if sz_best_val < best_global_val_loss or best_primary_train_export is None:
            best_global_val_loss = sz_best_val
            use_lora = val_loss_lora < val_loss_frozen
            chosen_bridge = bridge if use_lora else frozen_bridge_copy
            chosen_bridge.eval()
            export_dict: dict[str, Float32Array] = {}
            with torch.no_grad():
                for s0 in range(0, n_tr, 16):
                    c_items = splits["train"][s0 : s0 + 16]
                    if use_lora:
                        x_c = torch.from_numpy(
                            np.stack([c["ieeg_500"] for c in c_items], axis=0)
                        ).to(dev)
                        p_c = pos_1.expand(len(c_items), -1, -1)
                        with _bf16_ctx(dev):
                            tok_c = enc(x_c, channel_positions=p_c).float()
                    else:
                        tok_c = torch.stack(tr_tok[s0 : s0 + 16], dim=0).to(
                            device=dev, dtype=torch.float32
                        )
                    for j_c, it in enumerate(c_items):
                        o_tr = chosen_bridge(
                            tok_c[j_c : j_c + 1],
                            n_channels=n_ch,
                            channel_valid_mask=ch_mask_1,
                            target_frames_50hz=it["t_50"],
                        )
                        tid = it["trial_id"]
                        export_dict[f"{tid}__lat"] = (
                            o_tr.latent_50hz[0].cpu().numpy().astype(np.float32)
                        )
                        export_dict[f"{tid}__phn"] = (
                            o_tr.phn_logits_50hz[0].cpu().numpy().astype(np.float32)
                        )
            best_primary_train_export = export_dict
            summary["selected_teacher_for_distillation"] = (
                f"ubm_{sz}_{'lora' if use_lora else 'frozen'}"
            )
            summary["selected_teacher_val_loss"] = round(sz_best_val, 4)

        summary["sizes_evaluated"][sz] = {
            "ubm_dim": ubm_dim,
            "lora_trainable_params": int(sum(p.numel() for p in lora_params)),
            "bridge_trainable_params": int(sum(p.numel() for p in bridge.parameters())),
            "val_loss_frozen": round(val_loss_frozen, 4),
            "val_loss_lora": round(val_loss_lora, 4),
            "wall_sec": round(time.perf_counter() - t_sz0, 2),
        }
        print(
            f"[UBM Worker {manifest['suite_name']}] size={sz} | val_frozen={val_loss_frozen:.4f} "
            f"val_lora={val_loss_lora:.4f} ({time.perf_counter() - t_sz0:.1f}s)",
            flush=True,
        )
        del (
            enc,
            bridge,
            frozen_bridge_copy,
            tr_tok,
            va_tok,
            te_tok,
            va_tok_lora,
            te_tok_lora,
        )
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    assert best_primary_train_export is not None
    cast(Any, np.savez)(args.out_dir / "train_teacher_targets.npz", **best_primary_train_export)
    (args.out_dir / "ubm_worker_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
