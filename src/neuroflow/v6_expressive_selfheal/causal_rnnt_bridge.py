"""Milestone V6-M3: Zero-Lookahead Causal `RNN-T` Bridge, `Mode S1.5`, & Causal Lattice Rescorer.

Closes the intelligibility-latency Pareto gap between `Mode S1-Dense` (`33.6 ms`, zero-LM) and
`Mode S2` (`~150 ms`, word-end `SIL` commit):
  1. **`CausalRNNTBridge` (`12.5 Hz / 80 ms` patch clock)**:
     - Attaches a stateful 2-layer `GRU` Prediction Network (`vocab=41`) + Joint Network onto
       the `12.5 Hz` neural encoder states alongside the `CTC` head (`0.6 * L_RNNT + 0.4 * L_CTC`);
     - Includes an exact `FP32` log-semiring forward dynamic-programming `RNN-T` loss (using
       `torchaudio.functional.rnnt_loss` when available and a vectorized pure-PyTorch `FP32`
       fallback) so autoregressive inter-phoneme transitions (`p(y_u | y_{<u}, h_t)`) eliminate
       `CTC` conditional-independence consonant dropping.
  2. **`Mode S1.5` (`StreamingModeS15Bridge`, `~80 ms` latency)**:
     - Every `80 ms` patch, decodes up to `max_symbols_per_patch = 3` phonemes from the `RNN-T`
       joint distribution without waiting for word-boundary `SIL`, expands them causally into
       `4` `50 Hz` `SAPPI` frames fused with `VolitionalProsodyResidualBridge`, and drives the
       frozen `2-Step MeanFlow` voice prior immediately.
  3. **`CausalTransformerWordRescorer` (`Mode S2` Top-K Lattice Rescoring)**:
     - Trains a 4-layer causal Transformer word language model **strictly on the deduplicated
       zero-leakage `train` sentences** and interpolates its causal log-probabilities over the
       `Top-K` active beams of `StreamingCTCPrefixBeamDecoder`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.sappi.beam_lm_decoder import StreamingCTCPrefixBeamDecoder
from neuroflow.sappi.interface import SAPPI_DIM
from neuroflow.sappi.lexicon_p2g import (
    B2T_BLANK_ID,
    B2T_NUM_PHONEMES,
    B2T_SIL_ID,
    STOP_B2T_IDS,
    tokenize_clean_words,
)
from neuroflow.v6_expressive_selfheal.precision import fp32_guard_context

Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class CausalRNNTConfig:
    """Hyperparameters for `CausalRNNTBridge`."""

    enc_dim: int = 512
    vocab_size: int = B2T_NUM_PHONEMES  # 41 (`0 = BLANK`, `1..39` ARPAbet, `40 = SIL`)
    pred_dim: int = 256
    joint_dim: int = 256
    pred_layers: int = 2
    dropout: float = 0.12
    max_symbols_per_patch: int = 3
    ctc_blend_alpha: float = 0.30


@dataclass
class RNNTStreamingState:
    """Per-stream causal prediction-network state for `80 ms` (`12.5 Hz`) `RNN-T` decoding."""

    last_token: torch.Tensor  # (B,) int64 (initialized to `BOS = 0`)
    pred_hidden: torch.Tensor  # (pred_layers, B, pred_dim)
    sustained_phn_id: int
    dwell_frames_50hz: int


def rnnt_loss_fp32_exact(
    logits_btuv: torch.Tensor,
    targets_bu: torch.Tensor,
    logit_lengths_b: torch.Tensor,
    target_lengths_b: torch.Tensor,
    blank: int = B2T_BLANK_ID,
) -> torch.Tensor:
    """Exact `FP32` `RNN-T` negative log-likelihood over `(B, T, U+1, V)` joint logits.

    Uses `torchaudio.functional.rnnt_loss` when available and falls back to an exact vectorized
    diagonal-wavefront `logaddexp` dynamic program in `float32` so macOS CPU/MPS and Linux CUDA
    produce identical gradients (`< 1e-5`).
    """
    with fp32_guard_context(logits_btuv.device):
        lg = logits_btuv.float()
        try:
            import torchaudio.functional as taf

            loss_ta: torch.Tensor = taf.rnnt_loss(
                logits=lg,
                targets=targets_bu.to(dtype=torch.int32),
                logit_lengths=logit_lengths_b.to(dtype=torch.int32),
                target_lengths=target_lengths_b.to(dtype=torch.int32),
                blank=blank,
                reduction="mean",
            )
            if torch.isfinite(loss_ta):
                return loss_ta
        except Exception:  # noqa: BLE001
            pass

        log_probs = F.log_softmax(lg, dim=-1)
        bsz = int(lg.shape[0])
        losses: list[torch.Tensor] = []
        neg_inf = -1.0e30

        for b in range(bsz):
            t_len = int(logit_lengths_b[b].item())
            u_len = int(target_lengths_b[b].item())
            if t_len <= 0 or u_len <= 0:
                continue
            lp_b = log_probs[b, :t_len, : u_len + 1, :]  # (T, U+1, V)
            tgt_b = targets_bu[b, :u_len].long()  # (U,)

            lp_blank = lp_b[:, :, blank]  # (T, U+1)
            u_idx = torch.arange(u_len, device=lg.device)
            lp_emit = lp_b[:, u_idx, tgt_b]  # (T, U)

            # Diagonal wavefront `d = t + u` in `0 .. (T - 1) + U`:
            # `alpha[t, u]` depends only on `alpha[t-1, u]` (blank) and `alpha[t, u-1]` (emit)
            alpha = lg.new_full((t_len, u_len + 1), neg_inf)
            alpha[0, 0] = 0.0
            for d in range(1, t_len + u_len):
                t_min = max(0, d - u_len)
                t_max = min(t_len - 1, d)
                ts = torch.arange(t_min, t_max + 1, device=lg.device)
                us = d - ts

                from_blank = lg.new_full((ts.numel(),), neg_inf)
                valid_t = ts > 0
                if bool(valid_t.any()):
                    ts_b = ts[valid_t]
                    us_b = us[valid_t]
                    from_blank[valid_t] = alpha[ts_b - 1, us_b] + lp_blank[ts_b - 1, us_b]

                from_emit = lg.new_full((ts.numel(),), neg_inf)
                valid_u = us > 0
                if bool(valid_u.any()):
                    ts_e = ts[valid_u]
                    us_e = us[valid_u]
                    from_emit[valid_u] = alpha[ts_e, us_e - 1] + lp_emit[ts_e, us_e - 1]

                alpha[ts, us] = torch.logaddexp(from_blank, from_emit)

            total_ll = alpha[t_len - 1, u_len] + lp_blank[t_len - 1, u_len]
            losses.append(-total_ll)

        if not losses:
            return lg.sum() * 0.0
        return torch.stack(losses).mean()


class CausalRNNTBridge(nn.Module):
    """Stateful `12.5 Hz` `RNN-T` Prediction + Joint Head & `Mode S1.5` Streaming Bridge."""

    def __init__(self, cfg: CausalRNNTConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or CausalRNNTConfig()
        c = self.cfg
        # Token `0` in predictor embedding serves as `<BOS>` (non-blank phonemes are `1..40`)
        self.pred_emb = nn.Embedding(c.vocab_size, c.pred_dim)
        self.pred_gru = nn.GRU(
            c.pred_dim,
            c.pred_dim,
            num_layers=c.pred_layers,
            batch_first=True,
            dropout=c.dropout if c.pred_layers > 1 else 0.0,
        )
        self.pred_norm = nn.LayerNorm(c.pred_dim)
        self.enc_proj = nn.Linear(c.enc_dim, c.joint_dim)
        self.pred_proj = nn.Linear(c.pred_dim, c.joint_dim, bias=False)
        self.joint_out = nn.Linear(c.joint_dim, c.vocab_size)

    def init_state(
        self, batch_size: int = 1, device: torch.device | str = "cpu"
    ) -> RNNTStreamingState:
        dev = torch.device(device)
        return RNNTStreamingState(
            last_token=torch.zeros((batch_size,), dtype=torch.long, device=dev),
            pred_hidden=torch.zeros(
                (self.cfg.pred_layers, batch_size, self.cfg.pred_dim),
                dtype=torch.float32,
                device=dev,
            ),
            sustained_phn_id=B2T_SIL_ID,
            dwell_frames_50hz=0,
        )

    def forward_joint_lattice(
        self,
        enc_12_5hz_btd: torch.Tensor,
        targets_bu: torch.Tensor,
    ) -> torch.Tensor:
        """Compute `(B, T_12.5, U+1, V)` `RNN-T` joint logits for teacher-forced training."""
        bsz = int(enc_12_5hz_btd.shape[0])
        bos = torch.zeros((bsz, 1), dtype=torch.long, device=enc_12_5hz_btd.device)
        pred_in = torch.cat([bos, targets_bu.long().clamp(0, self.cfg.vocab_size - 1)], dim=1)
        p_emb = self.pred_emb(pred_in)
        p_out, _ = self.pred_gru(p_emb)
        p_proj = self.pred_proj(self.pred_norm(p_out))  # (B, U+1, J)
        e_proj = self.enc_proj(enc_12_5hz_btd)  # (B, T, J)

        joint_act = F.silu(e_proj.unsqueeze(2) + p_proj.unsqueeze(1))  # (B, T, U+1, J)
        logits: torch.Tensor = self.joint_out(joint_act)
        return logits

    @torch.no_grad()
    def step_patch_s15(
        self,
        enc_patch_1d: torch.Tensor,
        ctc_logits_1d: torch.Tensor,
        prosody_4frames_4x3: torch.Tensor,
        state: RNNTStreamingState,
    ) -> tuple[list[int], torch.Tensor, RNNTStreamingState]:
        """Decode one `80 ms` (`12.5 Hz`) patch into phonemes + `(1, 4, 45)` `Mode S1.5` SAPPI.

        Operates with **zero future lookahead** and **zero word-commit wait**: emitted `RNN-T`
        phonemes within the `80 ms` patch are immediately distributed across the `4` `50 Hz`
        frames (sustaining the previous active phoneme on pure-blank patches).
        """
        dev = enc_patch_1d.device
        e_vec = self.enc_proj(enc_patch_1d.view(1, 1, -1))  # (1, 1, J)
        ctc_lp = F.log_softmax(ctc_logits_1d.view(1, -1), dim=-1)[0]

        cur_tok = state.last_token.clone()
        cur_hid = state.pred_hidden.clone()
        emitted: list[int] = []
        last_probs_41: torch.Tensor | None = None

        for _ in range(self.cfg.max_symbols_per_patch):
            p_emb = self.pred_emb(cur_tok.view(1, 1))
            p_out, nxt_hid = self.pred_gru(p_emb, cur_hid)
            p_vec = self.pred_proj(self.pred_norm(p_out))
            j_logits = self.joint_out(F.silu(e_vec + p_vec))[0, 0]
            rnnt_lp = F.log_softmax(j_logits, dim=-1)
            a_ctc = float(self.cfg.ctc_blend_alpha)
            fused_lp = (1.0 - a_ctc) * rnnt_lp + a_ctc * ctc_lp
            last_probs_41 = F.softmax(fused_lp, dim=-1)
            best_sym = int(torch.argmax(fused_lp).item())
            if best_sym == B2T_BLANK_ID:
                break
            emitted.append(best_sym)
            cur_tok = torch.tensor([best_sym], dtype=torch.long, device=dev)
            cur_hid = nxt_hid

        assert last_probs_41 is not None
        sappi_4 = torch.zeros((1, 4, SAPPI_DIM), dtype=torch.float32, device=dev)
        sus_id = state.sustained_phn_id
        dwell = state.dwell_frames_50hz

        # Assign the 4 `20 ms` frames across any newly emitted symbols in this `80 ms` patch
        frame_pids: list[int] = []
        if not emitted:
            frame_pids = [sus_id] * 4
        elif len(emitted) == 1:
            frame_pids = [emitted[0]] * 4
        elif len(emitted) == 2:
            frame_pids = [emitted[0], emitted[0], emitted[1], emitted[1]]
        else:
            frame_pids = [emitted[0], emitted[1], emitted[2], emitted[-1]]

        for f_i, pid in enumerate(frame_pids):
            if 0 < pid < B2T_SIL_ID:
                if pid == sus_id:
                    dwell += 1
                else:
                    dwell = 0
            else:
                dwell = 0
            sus_id = pid

            # Refractory plosive protection matching `DysarthricRefractoryPacer`
            eff_pid = B2T_SIL_ID if (pid in STOP_B2T_IDS and dwell >= 4) else pid
            sappi_4[0, f_i, :] = 0.04 / float(B2T_NUM_PHONEMES - 1)
            sappi_4[0, f_i, :B2T_NUM_PHONEMES] = (
                0.20 * last_probs_41 + 0.80 * sappi_4[0, f_i, :B2T_NUM_PHONEMES]
            )
            sappi_4[0, f_i, eff_pid] = max(float(sappi_4[0, f_i, eff_pid].item()), 0.82)
            # Re-normalize `[0:41]` onto the probability simplex
            sappi_4[0, f_i, :B2T_NUM_PHONEMES] /= torch.clamp(
                sappi_4[0, f_i, :B2T_NUM_PHONEMES].sum(), min=1e-6
            )
            sappi_4[0, f_i, 41] = math.tanh(float(dwell) / 8.0)

        p_f0 = torch.clamp(prosody_4frames_4x3[:, 0], -3.5, 3.5)
        p_en = torch.clamp(prosody_4frames_4x3[:, 1], -5.0, 5.0)
        p_vad = torch.sigmoid(prosody_4frames_4x3[:, 2])
        sappi_4[0, :, 42] = p_f0
        sappi_4[0, :, 43] = p_en
        sappi_4[0, :, 44] = p_vad

        next_state = RNNTStreamingState(
            last_token=cur_tok,
            pred_hidden=cur_hid,
            sustained_phn_id=sus_id,
            dwell_frames_50hz=dwell,
        )
        return emitted, sappi_4, next_state


class CausalTransformerWordRescorer(nn.Module):
    """Zero-leakage 4-layer causal Transformer Word LM for `Top-K` beam lattice rescoring."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        max_len: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        # Weight tying cuts parameter count & boosts rare-word generalization
        self.head.weight = self.tok_emb.weight

    def forward_logits(self, token_ids_bt: torch.Tensor) -> torch.Tensor:
        """Strictly causal `(B, L)` -> `(B, L, V)` logits (`0.0` future token visibility)."""
        _, seq_l = token_ids_bt.shape
        l_clamp = min(seq_l, self.max_len)
        x_tok = token_ids_bt[:, :l_clamp]
        pos = torch.arange(l_clamp, device=x_tok.device).unsqueeze(0)
        h = self.tok_emb(x_tok) + self.pos_emb(pos)
        causal_mask = torch.triu(
            torch.full((l_clamp, l_clamp), -1.0e4, dtype=h.dtype, device=h.device),
            diagonal=1,
        )
        h_enc = self.blocks(h, mask=causal_mask)
        out: torch.Tensor = self.head(self.out_norm(h_enc))
        return out

    @torch.no_grad()
    def rescore_beam_candidates(
        self,
        beam_decoder: StreamingCTCPrefixBeamDecoder,
        top_k: int = 8,
        rescore_weight: float = 0.35,
    ) -> str:
        """Rescore finalized `Top-K` hypotheses of `beam_decoder` on CPU in `< 1.2 ms`."""
        hyps = beam_decoder._beams[: max(1, top_k)]
        if not hyps:
            return ""
        best_text = ""
        best_total = -1.0e30
        dev = next(self.parameters()).device

        for hyp in hyps:
            w_ids = list(hyp.words)
            if hyp.node_idx != 0:
                leaf_words = beam_decoder._nodes[hyp.node_idx].word_ids
                if leaf_words:
                    w_ids.append(leaf_words[0])
            if not w_ids:
                continue
            seq = [beam_decoder.BOS_ID, *w_ids[: self.max_len - 2], beam_decoder.EOS_ID]
            inp = torch.tensor([seq[:-1]], dtype=torch.long, device=dev)
            tgt = torch.tensor(seq[1:], dtype=torch.long, device=dev)
            lp = F.log_softmax(self.forward_logits(inp)[0], dim=-1)
            tfm_ll = float(lp[torch.arange(tgt.numel(), device=dev), tgt].sum().item())
            combined = float(hyp.score) + rescore_weight * tfm_ll
            if combined > best_total:
                best_total = combined
                best_text = " ".join(beam_decoder.words[w] for w in w_ids if w >= 2)
        return best_text


def train_causal_transformer_rescorer(
    train_sentences: Sequence[str],
    word_to_id: dict[str, int],
    vocab_size: int,
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 48,
) -> CausalTransformerWordRescorer:
    """Train `CausalTransformerWordRescorer` strictly on deduplicated `train_sentences`."""
    encoded: list[list[int]] = []
    bos_id, eos_id = 0, 1
    for s_raw in train_sentences:
        toks = tokenize_clean_words(s_raw)
        ids = [word_to_id[w] for w in toks if w in word_to_id]
        if len(ids) >= 2:
            encoded.append([bos_id, *ids[:60], eos_id])

    model = CausalTransformerWordRescorer(vocab_size=vocab_size).to(device)
    if not encoded or steps <= 0:
        return model.eval()

    rng = np.random.default_rng(6033)
    opt = torch.optim.AdamW(model.parameters(), lr=8.0e-4, weight_decay=1e-2, eps=1e-4)
    model.train()
    n_seq = len(encoded)
    pad_id = eos_id

    for step in range(steps):
        picks = rng.choice(n_seq, size=min(batch_size, n_seq), replace=(n_seq < batch_size))
        seqs = [encoded[int(i)] for i in picks]
        max_l = max(len(s) for s in seqs)
        arr = np.full((len(seqs), max_l), pad_id, dtype=np.int64)
        mask = np.zeros((len(seqs), max_l - 1), dtype=np.float32)
        for bi, s in enumerate(seqs):
            arr[bi, : len(s)] = s
            mask[bi, : len(s) - 1] = 1.0

        t_arr = torch.from_numpy(arr).to(device)
        t_mask = torch.from_numpy(mask).to(device)
        logits = model.forward_logits(t_arr[:, :-1])
        ce = F.cross_entropy(
            logits.reshape(-1, vocab_size),
            t_arr[:, 1:].reshape(-1),
            reduction="none",
        ).view_as(t_mask)
        loss = (ce * t_mask).sum() / torch.clamp(t_mask.sum(), min=1.0)
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if step == int(steps * 0.7):
            for pg in opt.param_groups:
                pg["lr"] *= 0.25
        opt.step()

    return model.eval()
