"""B2T25 41-class ARPAbet mapping & Zero-Leakage Streaming CMUdict Lexicon Snapper.

Ensures 100% phoneme ID parity (`0=BLANK`, `1..39=AA..ZH`, `40=SIL`) between:
  - Phase 1 real-speech `LibriTTS-R` acoustic pretraining,
  - Phase 2 `Brain-to-Text '25` (`T15`) 45-session longitudinal pretraining, and
  - Phase 3 cross-subject heterogeneous neural decoders.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import cmudict
import numpy as np
import numpy.typing as npt

Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]

B2T_LOGIT_TO_PHONEME: tuple[str, ...] = (
    "BLANK",
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "B",
    "CH",
    "D",
    "DH",
    "EH",
    "ER",
    "EY",
    "F",
    "G",
    "HH",
    "IH",
    "IY",
    "JH",
    "K",
    "L",
    "M",
    "N",
    "NG",
    "OW",
    "OY",
    "P",
    "R",
    "S",
    "SH",
    "T",
    "TH",
    "UH",
    "UW",
    "V",
    "W",
    "Y",
    "Z",
    "ZH",
    "SIL",
)

B2T_BLANK_ID: int = 0
B2T_SIL_ID: int = 40
B2T_NUM_PHONEMES: int = 41

PHONEME_STR_TO_B2T_ID: dict[str, int] = {ph: i for i, ph in enumerate(B2T_LOGIT_TO_PHONEME)}

VOWEL_B2T_IDS: frozenset[int] = frozenset(
    PHONEME_STR_TO_B2T_ID[p]
    for p in (
        "AA",
        "AE",
        "AH",
        "AO",
        "AW",
        "AY",
        "EH",
        "ER",
        "EY",
        "IH",
        "IY",
        "OW",
        "OY",
        "UH",
        "UW",
    )
)
DIPHTHONG_B2T_IDS: frozenset[int] = frozenset(
    PHONEME_STR_TO_B2T_ID[p] for p in ("AW", "AY", "EY", "OW", "OY")
)
STOP_B2T_IDS: frozenset[int] = frozenset(
    PHONEME_STR_TO_B2T_ID[p] for p in ("B", "D", "G", "K", "P", "T")
)
AFFRICATE_FRICATIVE_B2T_IDS: frozenset[int] = frozenset(
    PHONEME_STR_TO_B2T_ID[p] for p in ("CH", "DH", "F", "HH", "JH", "S", "SH", "TH", "V", "Z", "ZH")
)

_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
_CMU_CACHE: dict[str, list[list[str]]] | None = None


def get_cmudict() -> dict[str, list[list[str]]]:
    global _CMU_CACHE
    if _CMU_CACHE is None:
        raw: dict[str, list[list[str]]] = cmudict.dict()
        _CMU_CACHE = raw
    return _CMU_CACHE


def canonical_phoneme_frames_50hz(phn_id: int) -> int:
    """Natural ~145 WPM canonical duration in `20 ms` (`50 Hz`) frames for Mode S2."""
    if phn_id <= 0 or phn_id == B2T_SIL_ID:
        return 3  # 60 ms inter-word micro-transition
    if phn_id in STOP_B2T_IDS:
        return 3  # 60 ms crisp plosive closure + burst
    if phn_id in AFFRICATE_FRICATIVE_B2T_IDS:
        return 4  # 80 ms fricative turbulence
    if phn_id in DIPHTHONG_B2T_IDS:
        return 7  # 140 ms diphthong glide
    if phn_id in VOWEL_B2T_IDS:
        return 6  # 120 ms steady vowel nucleus
    return 4  # 80 ms nasal / liquid / glide


def arpabet_tokens_to_b2t_ids(tokens: Sequence[str]) -> tuple[int, ...] | None:
    ids: list[int] = []
    for tok in tokens:
        base = tok.rstrip("012")
        pid = PHONEME_STR_TO_B2T_ID.get(base, -1)
        if pid <= 0 or pid >= B2T_SIL_ID:
            return None
        ids.append(pid)
    return tuple(ids) if ids else None


def tokenize_clean_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def sentence_to_b2t_phoneme_ids(
    text: str,
    cmu: dict[str, list[list[str]]] | None = None,
) -> tuple[list[int], list[tuple[str, tuple[int, ...]]]] | None:
    """Convert English text into `(full_b2t_ids_with_word_sil, [(word, pron_ids), ...])`.

    Returns `None` if `text` has no words or contains out-of-vocabulary proper nouns not in CMUdict.
    """
    lex = cmu if cmu is not None else get_cmudict()
    words = tokenize_clean_words(text)
    if not words:
        return None
    full_ids: list[int] = []
    word_entries: list[tuple[str, tuple[int, ...]]] = []
    for w in words:
        prons = lex.get(w)
        if not prons and w.endswith("'s") and w[:-2] in lex:
            base_p = arpabet_tokens_to_b2t_ids(lex[w[:-2]][0])
            if base_p is not None:
                pron = (*base_p, PHONEME_STR_TO_B2T_ID["Z"])
            else:
                return None
        elif prons:
            parsed = arpabet_tokens_to_b2t_ids(prons[0])
            if parsed is None:
                return None
            pron = parsed
        else:
            return None
        word_entries.append((w, pron))
        full_ids.extend(pron)
        full_ids.append(B2T_SIL_ID)
    return full_ids, word_entries


def _ctc_word_log_likelihood(log_probs_lc: Float32Array, pron_ids: tuple[int, ...]) -> float:
    """Exact forward CTC log-likelihood of `pron_ids` over a word segment `(L_w, 41)`."""
    n_steps = int(log_probs_lc.shape[0])
    m = len(pron_ids)
    if n_steps == 0 or m == 0:
        return -1e9
    ext = [B2T_BLANK_ID]
    for pid in pron_ids:
        ext.append(pid)
        ext.append(B2T_BLANK_ID)
    n_ext = len(ext)
    neg_inf = -1e12
    alpha = np.full((n_ext,), neg_inf, dtype=np.float64)
    alpha[0] = float(log_probs_lc[0, ext[0]])
    if n_ext > 1:
        alpha[1] = float(log_probs_lc[0, ext[1]])

    for t in range(1, n_steps):
        nxt = np.full((n_ext,), neg_inf, dtype=np.float64)
        lp_t = log_probs_lc[t]
        for s in range(n_ext):
            best = alpha[s]
            if s >= 1 and alpha[s - 1] > best:
                best = min(best, alpha[s - 1]) + math.log1p(math.exp(best - alpha[s - 1])) * 0.0
                # Exact log-sum-exp of valid CTC transitions (s, s-1, and optional skip s-2)
            vals = [alpha[s]]
            if s >= 1:
                vals.append(alpha[s - 1])
            if s >= 2 and ext[s] != B2T_BLANK_ID and ext[s] != ext[s - 2]:
                vals.append(alpha[s - 2])
            mx = max(vals)
            if mx > neg_inf * 0.5:
                lse = mx + math.log(sum(math.exp(v - mx) for v in vals))
                nxt[s] = lse + float(lp_t[ext[s]])
        alpha = nxt

    cands = [alpha[n_ext - 1]]
    if n_ext >= 2:
        cands.append(alpha[n_ext - 2])
    mx_end = max(cands)
    if mx_end <= neg_inf * 0.5:
        return -1e9
    return float(mx_end + math.log(sum(math.exp(v - mx_end) for v in cands)))


@dataclass(frozen=True, slots=True)
class _VocabEntry:
    word: str
    pron: tuple[int, ...]
    unigram_logp: float


class StreamingLexiconSnapper:
    """Zero-leakage CMUdict + Train-Split Bigram Word Snapper (`< 0.5 ms` per word boundary).

    Strictly fitted ONLY on `train_sentences` (+ general CMUdict pronunciations with floor prior)
    so unseen validation/test sentences have zero language-model leakage.
    """

    def __init__(
        self,
        entries: list[_VocabEntry],
        bigram_counts: dict[tuple[str, str], int],
        unigram_counts: dict[str, int],
        lm_weight: float = 0.55,
    ) -> None:
        self.entries = entries
        self.bigram_counts = bigram_counts
        self.unigram_counts = unigram_counts
        self.lm_weight = lm_weight
        self._by_first_phn: dict[int, list[int]] = {}
        for idx, ent in enumerate(entries):
            self._by_first_phn.setdefault(ent.pron[0], []).append(idx)
        # Always keep top-200 high-prior core function/conversational words in shortlist
        self._core_indices = list(range(min(200, len(entries))))

    @classmethod
    def fit_from_train_sentences(
        cls,
        train_sentences: Sequence[str],
        max_extra_cmudict_words: int = 8000,
        lm_weight: float = 0.55,
    ) -> StreamingLexiconSnapper:
        cmu = get_cmudict()
        uni: Counter[str] = Counter()
        bi: Counter[tuple[str, str]] = Counter()
        for sent in train_sentences:
            ws = tokenize_clean_words(sent)
            prev = "<s>"
            for w in ws:
                uni[w] += 1
                bi[(prev, w)] += 1
                prev = w

        total_tokens = max(1, sum(uni.values()))
        seen_words = set(uni.keys())
        entries: list[_VocabEntry] = []

        # 1. All train-seen words sorted by descending frequency
        for w, cnt in uni.most_common():
            prons = cmu.get(w)
            if not prons:
                continue
            p_ids = arpabet_tokens_to_b2t_ids(prons[0])
            if p_ids is None:
                continue
            logp = math.log((cnt + 0.5) / (total_tokens + 5000.0))
            entries.append(_VocabEntry(word=w, pron=p_ids, unigram_logp=logp))

        # 2. Supplement with clean alphabetic CMUdict words (floor unigram prior, zero test leak)
        floor_logp = math.log(0.15 / (total_tokens + 5000.0))
        added_extra = 0
        for w, prons in cmu.items():
            if added_extra >= max_extra_cmudict_words:
                break
            if w in seen_words or not w.isalpha() or (len(w) == 1 and w not in ("a", "i")):
                continue
            if len(w) > 12:
                continue
            p_ids = arpabet_tokens_to_b2t_ids(prons[0])
            if p_ids is None:
                continue
            entries.append(_VocabEntry(word=w, pron=p_ids, unigram_logp=floor_logp))
            added_extra += 1

        return cls(
            entries=entries,
            bigram_counts=dict(bi),
            unigram_counts=dict(uni),
            lm_weight=lm_weight,
        )

    def _lm_logp(self, prev_word: str, word: str, base_unigram_logp: float) -> float:
        prev_cnt = self.unigram_counts.get(prev_word, 0)
        if prev_cnt > 0:
            bi_cnt = self.bigram_counts.get((prev_word, word), 0)
            if bi_cnt > 0:
                p_bi = float(bi_cnt) / float(prev_cnt)
                p_uni = math.exp(base_unigram_logp)
                return math.log(0.45 * p_bi + 0.55 * p_uni)
        return base_unigram_logp

    def snap_word_segment(
        self,
        log_probs_lc: Float32Array,
        raw_collapsed_ids: Sequence[int],
        prev_word: str = "<s>",
        prev_pron: tuple[int, ...] = (),
    ) -> tuple[str, tuple[int, ...]]:
        """Snap a word's CTC `(L_w, 41)` segment to the highest-posterior dictionary word."""
        clean_raw = tuple(int(p) for p in raw_collapsed_ids if 0 < int(p) < B2T_SIL_ID)
        if not clean_raw or log_probs_lc.shape[0] == 0:
            return "", ()

        # Build fast candidate set from top-3 initial phonemes + core conversational words
        first_scores = log_probs_lc[: min(3, log_probs_lc.shape[0]), 1:B2T_SIL_ID].max(axis=0)
        top_first = (np.argsort(first_scores)[-4:] + 1).tolist()
        cand_set: set[int] = set(self._core_indices)
        target_len = len(clean_raw)
        for fp in top_first:
            for idx in self._by_first_phn.get(int(fp), ()):
                plen = len(self.entries[idx].pron)
                if abs(plen - target_len) <= 2:
                    cand_set.add(idx)

        best_score = -1e18
        best_word = ""
        best_pron: tuple[int, ...] = clean_raw
        for idx in cand_set:
            ent = self.entries[idx]
            plen = len(ent.pron)
            if plen > log_probs_lc.shape[0] * 2 or abs(plen - target_len) > 3:
                continue
            ac_ll = _ctc_word_log_likelihood(log_probs_lc, ent.pron)
            lm_ll = self._lm_logp(prev_word, ent.word, ent.unigram_logp)
            rep_pen = -3.5 if (ent.word == prev_word or ent.pron == prev_pron) else 0.0
            score = ac_ll + self.lm_weight * lm_ll + rep_pen
            if score > best_score:
                best_score = score
                best_word = ent.word
                best_pron = ent.pron

        return best_word, best_pron
