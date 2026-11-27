"""Streaming CTC Pronunciation-Trie Beam Search + Train-Only Causal Neural Word LM.

Solves dysarthric (`~35 WPM`) intra-word hesitation word-splitting (`"Not" -> "know at"`,
`"take" -> "to a ache"`) under strict physical causality (`0.0` future lookahead) and
strict zero validation/test leakage (`CausalWordLM` is trained ONLY on `core_train` texts).
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from neuroflow.config import StoragePaths
from neuroflow.sappi.lexicon_p2g import (
    B2T_BLANK_ID,
    B2T_SIL_ID,
    arpabet_tokens_to_b2t_ids,
    get_cmudict,
    tokenize_clean_words,
)

Float32Array = npt.NDArray[np.float32]


class CausalWordLM(nn.Module):
    """Lightweight 2-layer causal GRU word language model trained strictly on `train` texts."""

    def __init__(self, vocab_size: int, d_model: int = 192, n_layers: int = 2) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.emb = nn.Embedding(vocab_size, d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True, dropout=0.15)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def init_hidden(self, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros((self.n_layers, 1, self.d_model), dtype=torch.float32, device=device)

    @torch.inference_mode()
    def step_log_probs(
        self, token_id: int, hidden: torch.Tensor
    ) -> tuple[Float32Array, torch.Tensor]:
        """Advance causal LM by 1 word and return `(log_probs_vocab, next_hidden)`."""
        x = torch.tensor([[token_id]], dtype=torch.long, device=hidden.device)
        out, nxt_h = self.gru(self.emb(x), hidden)
        lp = F.log_softmax(self.head(self.norm(out[0, 0])), dim=-1).cpu().numpy()
        return lp.astype(np.float32), nxt_h


@dataclass(slots=True)
class _TrieNode:
    children: dict[int, int]
    word_ids: list[int]


@dataclass(slots=True)
class _BeamHyp:
    words: tuple[int, ...]
    node_idx: int
    last_sym: int
    score: float
    lm_hidden: torch.Tensor
    next_lm_lp: Float32Array


class StreamingCTCPrefixBeamDecoder:
    """Strictly causal `12.5 Hz` CTC Prefix Trie Beam Decoder with `CausalWordLM` rescoring."""

    BOS_ID: int = 0
    EOS_ID: int = 1

    def __init__(
        self,
        words: tuple[str, ...],
        prons: tuple[tuple[int, ...], ...],
        unigram_logp: Float32Array,
        lm: CausalWordLM,
        beam_size: int = 20,
        lm_weight: float = 0.55,
        word_bonus: float = 1.65,
        hesitation_sil_penalty: float = 1.15,
        commit_lag_words: int = 1,
    ) -> None:
        self.words = words  # index 0="<bos>", 1="<eos>", 2..V-1 = real words
        self.prons = prons
        self.unigram_logp = unigram_logp
        self.lm = lm.eval().cpu()
        self.beam_size = beam_size
        self.lm_weight = lm_weight
        self.word_bonus = word_bonus
        self.hesitation_sil_penalty = hesitation_sil_penalty
        self.commit_lag_words = commit_lag_words

        # Build pronunciation prefix trie over words[2:]
        self._nodes: list[_TrieNode] = [_TrieNode(children={}, word_ids=[])]
        for w_id in range(2, len(words)):
            pron = prons[w_id]
            if not pron:
                continue
            cur = 0
            for pid in pron:
                nxt = self._nodes[cur].children.get(pid)
                if nxt is None:
                    nxt = len(self._nodes)
                    self._nodes.append(_TrieNode(children={}, word_ids=[]))
                    self._nodes[cur].children[pid] = nxt
                cur = nxt
            # Keep up to 3 highest-prior homophones per pronunciation leaf
            if len(self._nodes[cur].word_ids) < 3:
                self._nodes[cur].word_ids.append(w_id)

        self._beams: list[_BeamHyp] = []
        self._committed_count: int = 0
        self._lm_prefix_cache: dict[
            tuple[tuple[int, ...], int], tuple[Float32Array, torch.Tensor]
        ] = {}
        self.reset()

    def reset(self) -> None:
        self._lm_prefix_cache.clear()
        h0 = self.lm.init_hidden("cpu")
        lp0, h1 = self.lm.step_log_probs(self.BOS_ID, h0)
        # Interpolate neural LM with smoothed unigram prior so rare CMUdict words remain reachable
        blended0 = np.logaddexp(lp0 + math.log(0.82), self.unigram_logp + math.log(0.18)).astype(
            np.float32
        )
        self._beams = [
            _BeamHyp(
                words=(),
                node_idx=0,
                last_sym=B2T_BLANK_ID,
                score=0.0,
                lm_hidden=h1,
                next_lm_lp=blended0,
            )
        ]
        self._committed_count = 0

    def _advance_word_lm(
        self, w_id: int, hidden: torch.Tensor
    ) -> tuple[Float32Array, torch.Tensor]:
        lp_raw, nxt_h = self.lm.step_log_probs(w_id, hidden)
        blended = np.logaddexp(lp_raw + math.log(0.82), self.unigram_logp + math.log(0.18)).astype(
            np.float32
        )
        return blended, nxt_h

    def step_patch_12_5hz(self, phn_logits_1d: Float32Array) -> list[tuple[str, tuple[int, ...]]]:
        """Consume one `80 ms` (`12.5 Hz`) CTC logit vector and return newly committed words."""
        shifted = phn_logits_1d.astype(np.float64) - float(np.max(phn_logits_1d))
        lp = (shifted - math.log(float(np.sum(np.exp(shifted))))).astype(np.float32)

        # Prune acoustic phoneme transitions per patch to top-7 active phonemes for <1ms speed
        phn_sub = lp[1:B2T_SIL_ID]
        top_phns = (np.argsort(phn_sub)[-7:] + 1).tolist()
        lp_blank = float(lp[B2T_BLANK_ID])
        lp_sil = float(lp[B2T_SIL_ID])

        merged: dict[tuple[tuple[int, ...], int, int], _BeamHyp] = {}

        def _push(cand: _BeamHyp) -> None:
            key = (cand.words, cand.node_idx, cand.last_sym)
            prev = merged.get(key)
            if prev is None:
                merged[key] = cand
            else:
                # Log-sum-exp path merging while keeping dominant LM state
                hi, lo = (cand, prev) if cand.score >= prev.score else (prev, cand)
                new_sc = hi.score + math.log1p(math.exp(max(-30.0, lo.score - hi.score)))
                hi.score = new_sc
                merged[key] = hi

        # Reuse utterance-level LM prefix cache across consecutive CTC patches!
        lm_step_cache = self._lm_prefix_cache

        for hyp in self._beams:
            node = self._nodes[hyp.node_idx]

            # 1. CTC Blank transition (stays on current trie node)
            _push(
                _BeamHyp(
                    words=hyp.words,
                    node_idx=hyp.node_idx,
                    last_sym=B2T_BLANK_ID,
                    score=hyp.score + lp_blank,
                    lm_hidden=hyp.lm_hidden,
                    next_lm_lp=hyp.next_lm_lp,
                )
            )

            # 2. Repeat of current non-blank symbol (CTC collapses repeats to same node)
            if 0 < hyp.last_sym < B2T_SIL_ID:
                _push(
                    _BeamHyp(
                        words=hyp.words,
                        node_idx=hyp.node_idx,
                        last_sym=hyp.last_sym,
                        score=hyp.score + float(lp[hyp.last_sym]),
                        lm_hidden=hyp.lm_hidden,
                        next_lm_lp=hyp.next_lm_lp,
                    )
                )
            elif hyp.last_sym == B2T_SIL_ID and hyp.node_idx == 0:
                _push(
                    _BeamHyp(
                        words=hyp.words,
                        node_idx=0,
                        last_sym=B2T_SIL_ID,
                        score=hyp.score + lp_sil,
                        lm_hidden=hyp.lm_hidden,
                        next_lm_lp=hyp.next_lm_lp,
                    )
                )

            # 3. Intra-word phoneme advance along Trie edges
            for pid in top_phns:
                if pid == hyp.last_sym:
                    continue
                child_idx = node.children.get(pid)
                if child_idx is not None:
                    _push(
                        _BeamHyp(
                            words=hyp.words,
                            node_idx=child_idx,
                            last_sym=pid,
                            score=hyp.score + float(lp[pid]),
                            lm_hidden=hyp.lm_hidden,
                            next_lm_lp=hyp.next_lm_lp,
                        )
                    )

            # 4. Inter-word `SIL (40)` at root OR dysarthric intra-word hesitation absorption!
            if hyp.node_idx == 0:
                if hyp.last_sym != B2T_SIL_ID:
                    _push(
                        _BeamHyp(
                            words=hyp.words,
                            node_idx=0,
                            last_sym=B2T_SIL_ID,
                            score=hyp.score + lp_sil,
                            lm_hidden=hyp.lm_hidden,
                            next_lm_lp=hyp.next_lm_lp,
                        )
                    )
            else:
                # Absorb 35-WPM mid-word hesitation SIL without breaking unfinished word!
                _push(
                    _BeamHyp(
                        words=hyp.words,
                        node_idx=hyp.node_idx,
                        last_sym=B2T_SIL_ID,
                        score=hyp.score + lp_sil - self.hesitation_sil_penalty,
                        lm_hidden=hyp.lm_hidden,
                        next_lm_lp=hyp.next_lm_lp,
                    )
                )

            # 5. Word completion at leaf/word nodes (`SIL` boundary OR coarticulated next word)
            if node.word_ids:
                for w_id in node.word_ids:
                    rep_pen = -3.0 if (hyp.words and hyp.words[-1] == w_id) else 0.0
                    w_lm_score = (
                        self.lm_weight * float(hyp.next_lm_lp[w_id]) + self.word_bonus + rep_pen
                    )
                    new_words = (*hyp.words, w_id)
                    ckey = (hyp.words, w_id)
                    cached_lm = lm_step_cache.get(ckey)
                    if cached_lm is None:
                        cached_lm = self._advance_word_lm(w_id, hyp.lm_hidden)
                        lm_step_cache[ckey] = cached_lm
                    nxt_lp, nxt_h = cached_lm

                    # 5a. Word completed via explicit `WORD_SIL (40)`
                    _push(
                        _BeamHyp(
                            words=new_words,
                            node_idx=0,
                            last_sym=B2T_SIL_ID,
                            score=hyp.score + lp_sil + w_lm_score,
                            lm_hidden=nxt_h,
                            next_lm_lp=nxt_lp,
                        )
                    )
                    # 5b. Coarticulated transition directly into first phoneme of next word
                    root_children = self._nodes[0].children
                    for pid in top_phns[:4]:
                        if pid == hyp.last_sym:
                            continue
                        c_root = root_children.get(pid)
                        if c_root is not None:
                            _push(
                                _BeamHyp(
                                    words=new_words,
                                    node_idx=c_root,
                                    last_sym=pid,
                                    score=hyp.score + float(lp[pid]) + w_lm_score - 0.55,
                                    lm_hidden=nxt_h,
                                    next_lm_lp=nxt_lp,
                                )
                            )

        ranked = sorted(merged.values(), key=lambda b: b.score, reverse=True)
        self._beams = ranked[: self.beam_size]
        return self._extract_newly_stable_words(flush_all=False)

    def flush(self) -> list[tuple[str, tuple[int, ...]]]:
        """Finalize any partial word at utterance end with `<eos>` scoring and emit remaining."""
        final_cands: list[tuple[float, tuple[int, ...]]] = []
        for hyp in self._beams:
            node = self._nodes[hyp.node_idx]
            if hyp.node_idx == 0:
                eos_s = self.lm_weight * float(hyp.next_lm_lp[self.EOS_ID])
                final_cands.append((hyp.score + eos_s, hyp.words))
            elif node.word_ids:
                for w_id in node.word_ids:
                    rep_pen = -3.0 if (hyp.words and hyp.words[-1] == w_id) else 0.0
                    w_s = self.lm_weight * float(hyp.next_lm_lp[w_id]) + self.word_bonus + rep_pen
                    nxt_lp, _ = self._advance_word_lm(w_id, hyp.lm_hidden)
                    eos_s = self.lm_weight * float(nxt_lp[self.EOS_ID])
                    final_cands.append((hyp.score + w_s + eos_s, (*hyp.words, w_id)))
            else:
                # Penalize stranded mid-word fragments at EOF
                final_cands.append((hyp.score - 3.0, hyp.words))

        if not final_cands:
            return []
        best_words = max(final_cands, key=lambda item: item[0])[1]
        out: list[tuple[str, tuple[int, ...]]] = []
        while self._committed_count < len(best_words):
            wid = best_words[self._committed_count]
            out.append((self.words[wid], self.prons[wid]))
            self._committed_count += 1
        return out

    def _extract_newly_stable_words(self, flush_all: bool) -> list[tuple[str, tuple[int, ...]]]:
        if not self._beams:
            return []
        top_check = self._beams[: min(5, len(self._beams))]
        ref_w = top_check[0].words
        if flush_all:
            stable_len = len(ref_w)
        else:
            max_allow = max(0, len(ref_w) - self.commit_lag_words)
            common = len(ref_w)
            for b in top_check[1:]:
                limit = min(common, len(b.words))
                k = 0
                while k < limit and b.words[k] == ref_w[k]:
                    k += 1
                common = k
            stable_len = min(common, max_allow)

        emitted: list[tuple[str, tuple[int, ...]]] = []
        while self._committed_count < stable_len:
            wid = ref_w[self._committed_count]
            emitted.append((self.words[wid], self.prons[wid]))
            self._committed_count += 1
        return emitted


def train_or_load_beam_lm_decoder(
    train_sentences: Sequence[str],
    paths: StoragePaths | None = None,
    device: str | torch.device = "mps",
    steps: int = 1000,
    max_extra_cmudict_words: int = 5000,
    force_retrain: bool = False,
) -> StreamingCTCPrefixBeamDecoder:
    """Fit `CausalWordLM` strictly on `train_sentences` (`zero test leakage`) & build decoder."""
    resolved = (paths or StoragePaths.resolve()).ensure_dirs()
    ckpt_dir = resolved.checkpoints_dir / "longitudinal_b2t25_40sess"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "causal_word_lm_bundle.pt"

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
    d_model = 192
    n_layers = 2
    lm = CausalWordLM(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers).to(dev)
    opt = torch.optim.AdamW(lm.parameters(), lr=2.4e-3, weight_decay=1e-4)
    rng = np.random.default_rng(3030)
    torch.manual_seed(3030)
    bsz = 64
    max_len = 24
    t0 = time.perf_counter()

    print(
        f"[Route 1 LM] Training train-only CausalWordLM (vocab={vocab_size}, "
        f"{len(encoded_sents)} train sents, {steps} steps on {dev})...",
        flush=True,
    )
    lm.train()
    for step in range(1, steps + 1):
        prog = float(step) / float(max(1, steps))
        lr = 1.5e-4 + 0.5 * (2.4e-3 - 1.5e-4) * (1.0 + math.cos(math.pi * prog))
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

        if step % 250 == 0 or step == steps:
            print(
                f"  [CausalWordLM] step {step}/{steps} | ce_loss={loss.item():.4f} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    lm_cpu = lm.cpu().eval()
    torch.save(
        {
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
    print(f"[Route 1 LM] Saved train-only CausalWordLM bundle -> {ckpt_path}", flush=True)
    return StreamingCTCPrefixBeamDecoder(
        words=tuple(words_list),
        prons=tuple(prons_list),
        unigram_logp=unigram_logp,
        lm=lm_cpu,
    )
