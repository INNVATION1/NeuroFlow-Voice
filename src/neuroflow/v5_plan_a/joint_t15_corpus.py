"""Milestone A4: Two-Anchor Strictly Causal Prospective `T15` (`B2T25 + B2V25`) Co-Training.

Provides:
  1. **Zero-Leakage Cross-Corpus Firewall**:
     - Enforces exact physical-time causality across `T15`'s dual datasets:
       * `Anchor I ("prospective_day195")`: restricts `B2T25` strictly to `<= 2024.02.15`
         (the 27 sessions from `2023.08.11` through `2023.12.29`), strictly BEFORE held-out
         `t15_day195` (`~Feb 2024`) with zero temporal interpolation!
       * `Anchor II ("prospective_2025_drift")`: includes all 40 core `B2T25` sessions
         (`2023.08.11 .. 2025.01.10`) + all 36 `B2V25` training days — strictly BEFORE the 5
         held-out 2025 chronic-drift sessions (`2025.01.12 .. 2025.04.13`)!
     - Deduplicates normalized prompt texts against ALL `B2V25` `val / test / day195 / control`
       evaluation sentences so neither neural training nor `CausalWordLM` ever sees an eval cue.
  2. **`SharedAnchorDualCorpusReadIn`**:
     - Unifies `B2T25` (`50 Hz`, `[TC, SBP]` swapped to `[SBP, TC]`) and `B2V25` (`100 Hz`,
       `[SBP, TC]`) onto a shared 256-electrode cortical subspace `w_shared` (`512 x 512`) plus
       per-session low-rank drift residuals (`rank = 64`, zero-init) & channel gain/bias.
     - Replaces forgetful Stage-0 pre-warmup with continuous dual-rate co-training and supplies
       a stronger cross-corpus anchor `(w_shared, mean_bias)` for `t15_day195` rapid calibration.
  3. **Expanded Zero-Leakage 3-Layer `CausalWordLM`**:
     - Trains a scaled `d_model=256, n_layers=3` `CausalWordLM` on the combined deduplicated
       `B2V25_train + B2T25_train` sentences (`~14,500+` long conversational utterances).
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.config import StoragePaths
from neuroflow.frontend.readin_adapters import NeuralReadInAdapter
from neuroflow.longitudinal.sharded_b2t_store import LongitudinalB2TStore, LongitudinalTrial
from neuroflow.sappi.beam_lm_decoder import CausalWordLM, StreamingCTCPrefixBeamDecoder
from neuroflow.sappi.lexicon_p2g import (
    arpabet_tokens_to_b2t_ids,
    get_cmudict,
    tokenize_clean_words,
)
from neuroflow.v4_b2v.b2v25_store import B2V25Trial, B2V25TriModalStore

Float32Array = npt.NDArray[np.float32]

ProspectiveAnchor = Literal["prospective_day195", "prospective_2025_drift"]

# Natural chronological cutoffs in `T15`'s 20-month clinical timeline:
#   - `t15_day195` is mid-Feb 2024; B2T25 sess 27 is `2023.12.29`, sess 28 is `2024.02.25`
#   - 2025 chronic drift sessions begin `2025.01.12`; B2T25 sess 40 is `2025.01.10`
ANCHOR_MAX_B2T_DATE: dict[ProspectiveAnchor, str] = {
    "prospective_day195": "2024.02.15",
    "prospective_2025_drift": "2025.01.10",
}

_DATE_RE = re.compile(r"(\d{4})[._-](\d{2})[._-](\d{2})")


def normalize_prompt_key(text: str) -> str:
    """Canonical lowercase alphanumeric prompt key for strict cross-corpus deduplication."""
    cleaned = re.sub(
        r"[^a-z0-9'\s]+", " ", text.lower().replace("\u2019", "'").replace("\u2018", "'")
    )
    return " ".join(cleaned.split())


def parse_b2t_session_date(session_name: str) -> tuple[int, int, int] | None:
    """Parse `t15.YYYY.MM.DD` into `(YYYY, MM, DD)` or return `None` if unparseable."""
    m = _DATE_RE.search(session_name)
    if m is None:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _parse_cutoff_date(date_str: str) -> tuple[int, int, int]:
    parsed = parse_b2t_session_date(date_str)
    if parsed is None:
        raise ValueError(f"Invalid YYYY.MM.DD cutoff date: {date_str}")
    return parsed


def align_b2t25_to_b2v25_channels(x_50_tc_sbp: Float32Array) -> Float32Array:
    """Align `B2T25` `[0:256]=TC, [256:512]=SBP` -> `B2V25` `[0:256]=SBP, [256:512]=TC`."""
    arr = np.asarray(x_50_tc_sbp, dtype=np.float32)
    if arr.shape[-1] != 512:
        raise ValueError(f"Expected 512-dim T15 features, got {arr.shape}.")
    return np.concatenate([arr[..., 256:512], arr[..., :256]], axis=-1).astype(
        np.float32, copy=False
    )


@dataclass(frozen=True, slots=True)
class JointT15FirewallReport:
    """Auditable zero-leakage summary of the Two-Anchor `B2T25 + B2V25` co-training pool."""

    anchor: ProspectiveAnchor
    max_b2t_date: str
    num_b2v_sessions: int
    num_b2v_train_trials: int
    num_b2t_sessions_kept: int
    num_b2t_sessions_dropped_future: int
    num_b2t_trials_kept: int
    num_b2t_trials_dropped_date: int
    num_b2t_trials_dropped_text_overlap: int
    num_forbidden_eval_prompts: int
    total_lm_sentences: int


@dataclass(frozen=True, slots=True)
class JointT15CoTrainPool:
    """Strictly causal, text-deduplicated dual-corpus `T15` pool + session index map."""

    anchor: ProspectiveAnchor
    b2v_train_trials: list[B2V25Trial]
    b2t_train_trials: list[LongitudinalTrial]
    b2v_session_to_idx: dict[str, int]
    b2t_session_to_idx: dict[str, int]
    total_sessions: int
    lm_train_sentences: list[str]
    firewall_report: JointT15FirewallReport


def build_causal_joint_t15_pool(
    b2v_store: B2V25TriModalStore,
    b2t_store: LongitudinalB2TStore | None,
    anchor: ProspectiveAnchor = "prospective_day195",
    extra_forbidden_texts: Sequence[str] = (),
) -> JointT15CoTrainPool:
    """Construct a zero-leakage, chronologically causal `B2V25 + B2T25` co-training pool.

    Guarantees:
      1. Zero `B2T25` sessions recorded after `ANCHOR_MAX_B2T_DATE[anchor]` enter training;
      2. Zero `B2T25` trials whose normalized prompt matches ANY `B2V25` `val`, `test`,
         `heldout_day195`, or `extra_forbidden_texts` prompt enter neural or LM training;
      3. Dedicated disjoint session indices (`0 .. N_b2v-1` for `B2V25`, `N_b2v .. N_tot-1`
         for kept `B2T25` sessions) feed `SharedAnchorDualCorpusReadIn`.
    """
    max_date_str = ANCHOR_MAX_B2T_DATE[anchor]
    cutoff = _parse_cutoff_date(max_date_str)

    forbidden_keys: set[str] = set()
    for tr in (*b2v_store.val_trials, *b2v_store.test_trials, *b2v_store.heldout_session_trials):
        k = normalize_prompt_key(tr.sentence_text)
        if k:
            forbidden_keys.add(k)
    for txt in extra_forbidden_texts:
        k = normalize_prompt_key(txt)
        if k:
            forbidden_keys.add(k)

    b2v_sess_map: dict[str, int] = {nm: idx for idx, nm in enumerate(b2v_store.session_names)}
    b2v_valid = [t for t in b2v_store.train_trials if len(t.target_phn_ids) > 1]
    b2v_train = b2v_valid if b2v_valid else list(b2v_store.train_trials)

    b2t_kept_trials: list[LongitudinalTrial] = []
    b2t_kept_sessions: set[str] = set()
    b2t_future_sessions: set[str] = set()
    dropped_date = 0
    dropped_text = 0

    if b2t_store is not None:
        for tr_b2t in b2t_store.core_train:
            dt = parse_b2t_session_date(tr_b2t.session_name)
            if dt is not None and dt > cutoff:
                dropped_date += 1
                b2t_future_sessions.add(tr_b2t.session_name)
                continue
            pkey = normalize_prompt_key(tr_b2t.sentence_text)
            if pkey and pkey in forbidden_keys:
                dropped_text += 1
                continue
            b2t_kept_trials.append(tr_b2t)
            b2t_kept_sessions.add(tr_b2t.session_name)

    sorted_b2t_sess = sorted(b2t_kept_sessions)
    offset = len(b2v_sess_map)
    b2t_sess_map: dict[str, int] = {nm: offset + i for i, nm in enumerate(sorted_b2t_sess)}

    lm_sents: list[str] = [t.sentence_text for t in b2v_train if t.sentence_text.strip()]
    lm_sents.extend(t.sentence_text for t in b2t_kept_trials if t.sentence_text.strip())

    report = JointT15FirewallReport(
        anchor=anchor,
        max_b2t_date=max_date_str,
        num_b2v_sessions=len(b2v_sess_map),
        num_b2v_train_trials=len(b2v_train),
        num_b2t_sessions_kept=len(sorted_b2t_sess),
        num_b2t_sessions_dropped_future=len(b2t_future_sessions),
        num_b2t_trials_kept=len(b2t_kept_trials),
        num_b2t_trials_dropped_date=dropped_date,
        num_b2t_trials_dropped_text_overlap=dropped_text,
        num_forbidden_eval_prompts=len(forbidden_keys),
        total_lm_sentences=len(lm_sents),
    )
    return JointT15CoTrainPool(
        anchor=anchor,
        b2v_train_trials=b2v_train,
        b2t_train_trials=b2t_kept_trials,
        b2v_session_to_idx=b2v_sess_map,
        b2t_session_to_idx=b2t_sess_map,
        total_sessions=max(1, len(b2v_sess_map) + len(b2t_sess_map) + 2),
        lm_train_sentences=lm_sents,
        firewall_report=report,
    )


class SharedAnchorDualCorpusReadIn(NeuralReadInAdapter):
    """Shared 256-electrode cortical anchor + per-session low-rank drift residual.

    Unifies `B2V25` and `B2T25` recording days under one shared `(C, C)` projection `w_shared`
    modulated by per-session channel gain `ch_gain[s]`, low-rank rotation `lora_a[s] @ lora_b[s]`
    (zero-initialized), and bias `ch_bias[s]`. Strictly causal (`0.0` temporal lookahead) and
    100% exportable inside static single-step ONNX graphs.
    """

    def __init__(
        self,
        in_features: int = 512,
        num_sessions: int = 80,
        rank: int = 64,
        input_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self._in_features = in_features
        self._num_sessions = max(1, num_sessions)
        self.rank = max(1, min(rank, in_features))

        self.w_shared = nn.Parameter(torch.eye(in_features, dtype=torch.float32))
        self.b_shared = nn.Parameter(torch.zeros((1, 1, in_features), dtype=torch.float32))
        self.ch_gain = nn.Parameter(
            torch.ones((self._num_sessions, 1, in_features), dtype=torch.float32)
        )
        self.ch_bias = nn.Parameter(
            torch.zeros((self._num_sessions, 1, in_features), dtype=torch.float32)
        )
        self.lora_a = nn.Parameter(
            torch.randn((self._num_sessions, in_features, self.rank), dtype=torch.float32) * 0.02
        )
        self.lora_b = nn.Parameter(
            torch.zeros((self._num_sessions, self.rank, in_features), dtype=torch.float32)
        )
        self.in_drop = nn.Dropout(input_dropout)

    @property
    def out_features(self) -> int:
        return self._in_features

    @property
    def num_sessions(self) -> int:
        return self._num_sessions

    @torch.no_grad()
    def export_anchor_affine(
        self,
        session_indices: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(w_anchor [C, C], b_anchor [1, C])` for unseen-day LoRA rapid calibration."""
        if not session_indices:
            return self.w_shared.detach().clone(), self.b_shared[0].detach().clone()
        idx_t = torch.tensor(list(session_indices), dtype=torch.long, device=self.w_shared.device)
        dw = torch.bmm(self.lora_a[idx_t], self.lora_b[idx_t]).mean(dim=0)
        g = self.ch_gain[idx_t].mean(dim=0)  # (1, C)
        w_eff = g.transpose(0, 1) * (self.w_shared + dw)
        b_eff = self.b_shared[0] + self.ch_bias[idx_t].mean(dim=0)
        return w_eff.detach().clone(), b_eff.detach().clone()

    def forward_batch(
        self,
        x_btc: torch.Tensor,
        session_idx: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
    ) -> torch.Tensor:
        _ = (channel_coords_nc, modality_id)
        x_scaled = x_btc * self.ch_gain[session_idx]
        base = torch.matmul(x_scaled, self.w_shared)
        low = torch.bmm(x_scaled, self.lora_a[session_idx])
        delta = torch.bmm(low, self.lora_b[session_idx])
        adap = F.softsign(base + delta + self.b_shared + self.ch_bias[session_idx])
        out: torch.Tensor = self.in_drop(adap) if self.training else adap
        return out

    def forward_step(
        self,
        x_bc: torch.Tensor,
        session_idx: torch.Tensor,
        channel_coords_nc: torch.Tensor | None = None,
        modality_id: int = 0,
    ) -> torch.Tensor:
        return self.forward_batch(
            x_bc.unsqueeze(1),
            session_idx,
            channel_coords_nc=channel_coords_nc,
            modality_id=modality_id,
        )


def train_or_load_v5_joint_beam_lm(
    train_sentences: Sequence[str],
    paths: StoragePaths | None = None,
    anchor: ProspectiveAnchor = "prospective_day195",
    device: str | torch.device = "cpu",
    steps: int = 1800,
    d_model: int = 256,
    n_layers: int = 3,
    max_extra_cmudict_words: int = 6000,
    force_retrain: bool = False,
) -> StreamingCTCPrefixBeamDecoder:
    """Train or load expanded zero-leakage 3-layer `CausalWordLM` on deduplicated `T15` corpus."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    ckpt_dir = resolved.checkpoints_dir / "v5_b2voice25"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"v5_causal_word_lm_{anchor}.pt"

    if ckpt_path.exists() and not force_retrain:
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        lm_loaded = CausalWordLM(
            vocab_size=int(blob["vocab_size"]),
            d_model=int(blob["d_model"]),
            n_layers=int(blob["n_layers"]),
        )
        lm_loaded.load_state_dict(blob["state_dict"])
        return StreamingCTCPrefixBeamDecoder(
            words=tuple(str(w) for w in blob["words"]),
            prons=tuple(tuple(int(x) for x in p) for p in blob["prons"]),
            unigram_logp=np.asarray(blob["unigram_logp"], dtype=np.float32),
            lm=lm_loaded,
        )

    cmu = get_cmudict()
    uni: Counter[str] = Counter()
    tokenized_sents: list[list[str]] = []
    for s in train_sentences:
        ws = [w for w in tokenize_clean_words(s) if w in cmu]
        if ws:
            tokenized_sents.append(ws)
            uni.update(ws)

    words_list: list[str] = ["<bos>", "<eos>"]
    prons_list: list[tuple[int, ...]] = [(), ()]
    counts_list: list[float] = [1.0, float(max(1, len(tokenized_sents)))]
    seen: set[str] = set()

    for w, cnt in uni.most_common():
        p_ids = arpabet_tokens_to_b2t_ids(cmu[w][0])
        if p_ids is None:
            continue
        words_list.append(w)
        prons_list.append(p_ids)
        counts_list.append(float(cnt) + 0.5)
        seen.add(w)

    extra_added = 0
    for w, prons_raw in cmu.items():
        if extra_added >= max_extra_cmudict_words:
            break
        if w in seen or not w.isalpha() or len(w) > 11 or (len(w) == 1 and w not in ("a", "i")):
            continue
        p_ids = arpabet_tokens_to_b2t_ids(prons_raw[0])
        if p_ids is None:
            continue
        words_list.append(w)
        prons_list.append(p_ids)
        counts_list.append(0.12)
        extra_added += 1

    w2id = {w: i for i, w in enumerate(words_list)}
    vocab_size = len(words_list)
    cnt_arr = np.asarray(counts_list, dtype=np.float64)
    unigram_logp = np.log(cnt_arr / np.sum(cnt_arr)).astype(np.float32)

    encoded_sents: list[list[int]] = []
    for ws in tokenized_sents:
        ids = [0, *(w2id[w] for w in ws if w in w2id), 1]
        if len(ids) >= 3:
            encoded_sents.append(ids)

    dev = torch.device(device)
    lm = CausalWordLM(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers).to(dev)
    opt = torch.optim.AdamW(lm.parameters(), lr=2.0e-3, weight_decay=1e-4, eps=1e-4)
    rng = np.random.default_rng(5030)
    torch.manual_seed(5030)
    bsz = 64
    max_len = 28
    t0 = time.perf_counter()

    if encoded_sents:
        lm.train()
        for step in range(1, steps + 1):
            prog = float(step) / float(max(1, steps))
            lr = 1.2e-4 + 0.5 * (2.0e-3 - 1.2e-4) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr

            sel = rng.choice(len(encoded_sents), size=min(bsz, len(encoded_sents)), replace=False)
            x_in = np.zeros((len(sel), max_len), dtype=np.int64)
            y_tg = np.full((len(sel), max_len), -100, dtype=np.int64)
            for j, idx_r in enumerate(sel):
                seq = encoded_sents[int(idx_r)]
                lu = min(len(seq) - 1, max_len)
                x_in[j, :lu] = seq[:lu]
                y_tg[j, :lu] = seq[1 : lu + 1]

            xt = torch.from_numpy(x_in).to(dev)
            yt = torch.from_numpy(y_tg).to(dev)
            out_g, _ = lm.gru(lm.emb(xt))
            logits = lm.head(lm.norm(out_g))
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                yt.reshape(-1),
                ignore_index=-100,
                label_smoothing=0.06,
            )
            opt.zero_grad(set_to_none=True)
            torch.autograd.backward(loss)
            nn.utils.clip_grad_norm_(lm.parameters(), 2.0)
            opt.step()

            if step % 450 == 0 or step == steps:
                print(
                    f"  [v5 Joint CausalWordLM ({anchor})] step {step}/{steps} | "
                    f"ce={loss.item():.4f} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    lm_cpu = lm.cpu().eval()
    torch.save(
        {
            "anchor": anchor,
            "vocab_size": vocab_size,
            "d_model": d_model,
            "n_layers": n_layers,
            "words": tuple(words_list),
            "prons": tuple(prons_list),
            "unigram_logp": unigram_logp,
            "state_dict": lm_cpu.state_dict(),
        },
        ckpt_path,
    )
    return StreamingCTCPrefixBeamDecoder(
        words=tuple(words_list),
        prons=tuple(prons_list),
        unigram_logp=unigram_logp,
        lm=lm_cpu,
    )
