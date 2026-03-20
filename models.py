"""
R_10 OVER/UNDER SIGNAL ENGINE
================================
Four models + entropy gate + volatility filter + best expiry selector.

PIPELINE:
  1. Entropy Gate        — is there any exploitable structure?
  2. Volatility Filter   — is price stable enough to trust digit patterns?
  3. Model A: Z-Score Bias (multi-window, recency-weighted)
  4. Model B: Chi-Square Bias Test (full 0-9 distribution)
  5. Model C: Multinomial Frequency (recency-weighted digit counts)
  6. Model D: Markov Transition (digit-to-digit patterns)
  7. Confluence          — 3-of-4 + confidence gates
  8. Best Expiry         — pick optimal tick count (1-10)
  9. Direction           — OVER or UNDER

TRUE PROBABILITIES (baseline):
  Over 5  = P(digit ∈ {6,7,8,9}) = 0.40
  Under 5 = P(digit ∈ {0,1,2,3,4}) = 0.40
  Equals 5 = 0.10

The edge exists when the observed digit distribution deviates
significantly from these true probabilities.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple
from scipy import stats

import settings as S


@dataclass
class ModelResult:
    name:       str
    tradeable:  bool
    confidence: float
    direction:  Optional[str]    # "OVER" | "UNDER" | None
    detail:     dict = field(default_factory=dict)


@dataclass
class OUSignal:
    tradeable:   bool
    direction:   Optional[str]   # "OVER" or "UNDER"
    expiry:      int              # tick count 1-10
    confidence:  float
    score:       int
    reasons:     list
    models:      dict = field(default_factory=dict)
    skip_reason: str = ""


# ─────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────

def _last_digits(prices: np.ndarray, n: int) -> np.ndarray:
    """Extract last N digits (0-9) from price array."""
    arr = prices[-n:] if len(prices) >= n else prices
    return np.array([int(round(p * 10)) % 10 for p in arr], dtype=int)


def _recency_weights(n: int, halflife: int = S.RECENCY_HALFLIFE) -> np.ndarray:
    """Exponential decay weights — most recent tick has weight 1.0."""
    alpha = np.log(2) / halflife
    w = np.exp(-alpha * np.arange(n)[::-1])
    return w / w.sum()


def _digit_freqs_weighted(digits: np.ndarray) -> np.ndarray:
    """Weighted frequency of each digit 0-9 using recency decay."""
    n = len(digits)
    w = _recency_weights(n)
    freqs = np.zeros(10)
    for i, d in enumerate(digits):
        freqs[d] += w[i]
    return freqs  # sums to 1.0


# ─────────────────────────────────────────────────────────────────
# PRE-FILTERS
# ─────────────────────────────────────────────────────────────────

def entropy_gate(prices: np.ndarray) -> Tuple[bool, str]:
    """
    Shannon entropy of last ENTROPY_WINDOW digits.
    If entropy > threshold the distribution is near-uniform → no edge.
    Returns (pass: bool, reason: str)
    """
    if len(prices) < S.ENTROPY_WINDOW:
        return True, ""   # not enough data — allow through

    digits = _last_digits(prices, S.ENTROPY_WINDOW)
    counts = np.bincount(digits, minlength=10)
    probs  = counts / counts.sum()
    # Shannon entropy in bits
    probs_nonzero = probs[probs > 0]
    entropy = float(-np.sum(probs_nonzero * np.log2(probs_nonzero)))

    if entropy > S.ENTROPY_MAX_THRESHOLD:
        return False, f"ENTROPY_TOO_HIGH {entropy:.3f}>{S.ENTROPY_MAX_THRESHOLD}"
    return True, ""


def volatility_filter(prices: np.ndarray) -> Tuple[bool, str]:
    """
    Compare recent tick range to baseline range.
    Spike in volatility = unreliable digit patterns.
    """
    if len(prices) < S.VOL_LONG_WINDOW + 1:
        return True, ""

    recent_range   = float(np.max(prices[-S.VOL_SHORT_WINDOW:]) -
                           np.min(prices[-S.VOL_SHORT_WINDOW:]))
    baseline_range = float(np.max(prices[-S.VOL_LONG_WINDOW:]) -
                           np.min(prices[-S.VOL_LONG_WINDOW:]))

    if baseline_range == 0:
        return True, ""

    ratio = recent_range / baseline_range
    if ratio > S.VOL_SPIKE_RATIO:
        return False, f"VOL_SPIKE ratio={ratio:.2f}>{S.VOL_SPIKE_RATIO}"
    return True, ""


# ─────────────────────────────────────────────────────────────────
# MODEL A — Z-Score Bias Detection (multi-window, recency-weighted)
# ─────────────────────────────────────────────────────────────────

def model_zscore(prices: np.ndarray) -> ModelResult:
    """
    Multi-window Z-score scan with recency weighting.
    Tests whether over-rate or under-rate deviates significantly
    from their true probabilities (0.40 each).

    Scans ZSCORE_WINDOWS and picks the window with highest |Z|.
    Requires minimum window of ZSCORE_MIN_WINDOW ticks.
    """
    name = "zscore"
    fail = ModelResult(name, False, 0.0, None)

    if len(prices) < S.ZSCORE_MIN_WINDOW + 5:
        return fail

    best_z       = 0.0
    best_dir     = None
    best_window  = 0
    best_p_obs   = 0.0

    for window in S.ZSCORE_WINDOWS:
        if len(prices) < window:
            continue

        digits = _last_digits(prices, window)
        w      = _recency_weights(len(digits))

        # Weighted counts
        w_over  = float(np.sum(w[digits > S.BARRIER]))
        w_under = float(np.sum(w[digits < S.BARRIER]))

        # Z-score for OVER: (p_obs - 0.40) / sqrt(0.40*0.60/n)
        n  = len(digits)
        se = np.sqrt(S.TRUE_PROB_OVER * (1 - S.TRUE_PROB_OVER) / n)

        z_over  = (w_over  - S.TRUE_PROB_OVER)  / (se + 1e-8)
        z_under = (w_under - S.TRUE_PROB_UNDER) / (se + 1e-8)

        z_max = z_over if abs(z_over) > abs(z_under) else z_under
        if abs(z_max) > abs(best_z):
            best_z      = z_max
            best_dir    = "OVER" if z_max == z_over else "UNDER"
            best_window = window
            best_p_obs  = w_over if best_dir == "OVER" else w_under

    if abs(best_z) < S.ZSCORE_THRESHOLD:
        return fail

    # Confidence: how far above threshold is the Z-score?
    conf = float(np.clip(
        (abs(best_z) - S.ZSCORE_THRESHOLD) /
        (S.ZSCORE_STRONG - S.ZSCORE_THRESHOLD + 1e-6),
        0.0, 1.0))

    return ModelResult(name, True, conf, best_dir, {
        "z":       round(best_z, 3),
        "window":  best_window,
        "p_obs":   round(best_p_obs, 4),
        "p_true":  S.TRUE_PROB_OVER,
    })


# ─────────────────────────────────────────────────────────────────
# MODEL B — Chi-Square Bias Test (full 0-9 distribution)
# ─────────────────────────────────────────────────────────────────

def model_chisquare(prices: np.ndarray) -> ModelResult:
    """
    Chi-square goodness-of-fit on the full 0-9 digit distribution.
    Expected: each digit appears 10% of the time (uniform).
    If distribution is significantly non-uniform, check which side
    (over/under 5) has excess frequency.

    P-value < CHISQ_PVALUE_MAX = reject null (uniform) → bias exists.
    """
    name = "chisquare"
    fail = ModelResult(name, False, 0.0, None)

    if len(prices) < S.CHISQ_WINDOW:
        return fail

    digits   = _last_digits(prices, S.CHISQ_WINDOW)
    observed = np.bincount(digits, minlength=10)
    expected = np.full(10, S.CHISQ_WINDOW / 10.0)

    chi2, pvalue = stats.chisquare(observed, f_exp=expected)

    if pvalue > S.CHISQ_PVALUE_MAX:
        return fail

    # Bias direction: which side has excess?
    over_excess  = float(np.sum(observed[6:]) / S.CHISQ_WINDOW - S.TRUE_PROB_OVER)
    under_excess = float(np.sum(observed[:5]) / S.CHISQ_WINDOW - S.TRUE_PROB_UNDER)

    direction = "OVER" if over_excess > under_excess else "UNDER"
    excess    = max(abs(over_excess), abs(under_excess))

    # Confidence from p-value: lower p = higher confidence
    conf = float(np.clip(1.0 - pvalue / S.CHISQ_PVALUE_MAX, 0.0, 1.0))

    return ModelResult(name, True, conf, direction, {
        "chi2":         round(chi2, 3),
        "pvalue":       round(pvalue, 5),
        "excess":       round(excess, 4),
        "over_rate":    round(np.sum(observed[6:]) / S.CHISQ_WINDOW, 4),
        "under_rate":   round(np.sum(observed[:5]) / S.CHISQ_WINDOW, 4),
    })


# ─────────────────────────────────────────────────────────────────
# MODEL C — Multinomial Frequency (recency-weighted)
# ─────────────────────────────────────────────────────────────────

def model_multinomial(prices: np.ndarray) -> ModelResult:
    """
    Recency-weighted digit frequency model.
    Measures how far the weighted over/under rates deviate
    from their true probabilities.

    Unlike Z-score (which uses raw counts), this uses exponential
    decay weights so recent digits count more — responds faster
    to regime shifts.
    """
    name = "multinomial"
    fail = ModelResult(name, False, 0.0, None)

    window = min(len(prices), 150)
    if window < S.WARMUP_TICKS:
        return fail

    digits = _last_digits(prices, window)
    freqs  = _digit_freqs_weighted(digits)  # weighted, sums to 1.0

    over_freq  = float(np.sum(freqs[6:]))   # digits 6,7,8,9
    under_freq = float(np.sum(freqs[:5]))   # digits 0,1,2,3,4

    over_dev  = over_freq  - S.TRUE_PROB_OVER
    under_dev = under_freq - S.TRUE_PROB_UNDER

    # Need at least 3% deviation to vote
    min_deviation = 0.03
    if max(abs(over_dev), abs(under_dev)) < min_deviation:
        return fail

    direction = "OVER" if over_dev > under_dev else "UNDER"
    deviation = max(abs(over_dev), abs(under_dev))

    # Confidence: scale from min_deviation to 0.15 (strong bias)
    conf = float(np.clip(
        (deviation - min_deviation) / (0.15 - min_deviation + 1e-6),
        0.0, 1.0))

    return ModelResult(name, True, conf, direction, {
        "over_freq":  round(over_freq, 4),
        "under_freq": round(under_freq, 4),
        "over_dev":   round(over_dev, 4),
        "under_dev":  round(under_dev, 4),
    })


# ─────────────────────────────────────────────────────────────────
# MODEL D — Markov Transition (recency-weighted)
# ─────────────────────────────────────────────────────────────────

def model_markov(prices: np.ndarray) -> ModelResult:
    """
    Digit-to-digit transition probability matrix.
    Under a uniform random generator each digit follows any
    other with probability 0.10.

    We test whether the CURRENT digit's outgoing transitions
    are biased toward over or under digits.

    If from the current digit, the weighted transition probability
    toward over digits (6-9) significantly exceeds 0.40, vote OVER.
    Vice versa for UNDER.

    Recency weighting: recent transitions count more.
    """
    name = "markov"
    fail = ModelResult(name, False, 0.0, None)

    window = min(len(prices), S.MARKOV_WINDOW)
    if window < 40:
        return fail

    digits = _last_digits(prices, window)
    n      = len(digits)
    if n < 2:
        return fail

    # Build recency-weighted 10x10 transition matrix
    w      = _recency_weights(n - 1)
    matrix = np.zeros((10, 10))

    for i in range(n - 1):
        from_d = digits[i]
        to_d   = digits[i + 1]
        matrix[from_d][to_d] += w[i]

    # Normalize rows
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    matrix /= row_sums

    # Current digit
    current = int(digits[-1])
    row     = matrix[current]

    # Probability of next digit being over or under
    p_over  = float(np.sum(row[6:]))    # digits 6,7,8,9
    p_under = float(np.sum(row[:5]))    # digits 0,1,2,3,4

    over_dev  = p_over  - S.TRUE_PROB_OVER
    under_dev = p_under - S.TRUE_PROB_UNDER

    min_deviation = 0.05  # stricter than multinomial
    if max(abs(over_dev), abs(under_dev)) < min_deviation:
        return fail

    direction = "OVER" if over_dev > under_dev else "UNDER"
    deviation = max(abs(over_dev), abs(under_dev))

    conf = float(np.clip(
        (deviation - min_deviation) / (0.20 - min_deviation + 1e-6),
        0.0, 1.0))

    return ModelResult(name, True, conf, direction, {
        "current_digit": current,
        "p_over":        round(p_over, 4),
        "p_under":       round(p_under, 4),
        "over_dev":      round(over_dev, 4),
        "under_dev":     round(under_dev, 4),
    })


# ─────────────────────────────────────────────────────────────────
# BEST EXPIRY SELECTOR
# ─────────────────────────────────────────────────────────────────

def best_expiry(prices: np.ndarray, direction: str) -> int:
    """
    Scan expiry windows 1-10 ticks.
    For each window, compute Z-score of the bias.
    Pick the expiry where the Z-score is strongest.

    Logic: if bias is very strong, shorter expiry captures it
    before the market reverts. If bias is moderate, longer expiry
    gives more time for the digit pattern to manifest.

    Returns optimal expiry in ticks (1-10).
    """
    best_z      = 0.0
    best_exp    = 3   # default

    for exp in range(S.EXPIRY_MIN, S.EXPIRY_MAX + 1):
        window = max(exp * 5, S.ZSCORE_MIN_WINDOW)
        if len(prices) < window:
            continue

        digits = _last_digits(prices, window)
        n      = len(digits)
        w      = _recency_weights(n)

        if direction == "OVER":
            p_obs = float(np.sum(w[digits > S.BARRIER]))
            p_true = S.TRUE_PROB_OVER
        else:
            p_obs = float(np.sum(w[digits < S.BARRIER]))
            p_true = S.TRUE_PROB_UNDER

        se = np.sqrt(p_true * (1 - p_true) / n)
        z  = abs((p_obs - p_true) / (se + 1e-8))

        if z > best_z:
            best_z   = z
            best_exp = exp

    return int(np.clip(best_exp, S.EXPIRY_MIN, S.EXPIRY_MAX))


# ─────────────────────────────────────────────────────────────────
# CONFLUENCE ENGINE
# ─────────────────────────────────────────────────────────────────

def evaluate(prices: np.ndarray) -> OUSignal:
    """
    Full pipeline:
    1. Entropy gate
    2. Volatility filter
    3. Run 4 models
    4. Require direction agreement (can't have OVER and UNDER both voting)
    5. Confluence: 3-of-4 + confidence gates
    6. Best expiry
    7. Return OUSignal
    """
    # ── Pre-filters ───────────────────────────────────────────────
    ok, reason = entropy_gate(prices)
    if not ok:
        return OUSignal(False, None, 3, 0.0, 0, [], skip_reason=reason)

    ok, reason = volatility_filter(prices)
    if not ok:
        return OUSignal(False, None, 3, 0.0, 0, [], skip_reason=reason)

    # ── Run models ────────────────────────────────────────────────
    mA = model_zscore(prices)
    mB = model_chisquare(prices)
    mC = model_multinomial(prices)
    mD = model_markov(prices)

    all_models = {"zscore": mA, "chisquare": mB, "multinomial": mC, "markov": mD}
    passing    = {k: v for k, v in all_models.items() if v.tradeable}
    score      = len(passing)

    if score < S.MODELS_REQUIRED:
        reasons = [f"{k}:{'OK' if v.tradeable else 'NO'}({v.confidence:.2f})"
                   for k, v in all_models.items()]
        return OUSignal(
            False, None, 3, 0.0, score, reasons,
            models={k: v.detail for k, v in all_models.items()},
            skip_reason=f"MODELS_DISAGREE {score}/{len(all_models)}"
        )

    # ── Direction agreement ───────────────────────────────────────
    # All passing models must agree on direction
    directions = [v.direction for v in passing.values() if v.direction]
    if not directions:
        return OUSignal(False, None, 3, 0.0, score, [],
                        skip_reason="NO_DIRECTION")

    over_votes  = directions.count("OVER")
    under_votes = directions.count("UNDER")

    # Require majority agreement (not split)
    if over_votes > 0 and under_votes > 0:
        # Split — only proceed if one side has clear majority
        if abs(over_votes - under_votes) < 2:
            reasons = [f"{k}:{'OK' if v.tradeable else 'NO'}({v.direction},{v.confidence:.2f})"
                       for k, v in all_models.items()]
            return OUSignal(
                False, None, 3, 0.0, score, reasons,
                models={k: v.detail for k, v in all_models.items()},
                skip_reason=f"DIRECTION_SPLIT over={over_votes} under={under_votes}"
            )

    direction = "OVER" if over_votes >= under_votes else "UNDER"

    # ── Confidence ────────────────────────────────────────────────
    # Only count models that agree with the majority direction
    agreeing = {k: v for k, v in passing.items()
                if v.direction == direction}
    if len(agreeing) < S.MODELS_REQUIRED:
        reasons = [f"{k}:{'OK' if v.tradeable else 'NO'}({v.direction},{v.confidence:.2f})"
                   for k, v in all_models.items()]
        return OUSignal(
            False, None, 3, 0.0, score, reasons,
            models={k: v.detail for k, v in all_models.items()},
            skip_reason=f"AGREEMENT_LOW {len(agreeing)}/{S.MODELS_REQUIRED}"
        )

    confs      = [v.confidence for v in agreeing.values()]
    confidence = float(np.mean(confs))

    if confidence < S.CONFIDENCE_MIN:
        reasons = [f"{k}:{'OK' if v.tradeable else 'NO'}({v.direction},{v.confidence:.2f})"
                   for k, v in all_models.items()]
        return OUSignal(
            False, None, 3, 0.0, score, reasons,
            models={k: v.detail for k, v in all_models.items()},
            skip_reason=f"LOW_CONF {confidence:.3f}<{S.CONFIDENCE_MIN}"
        )

    top_conf = max(confs)
    if top_conf < S.TOP_CONF_MIN:
        reasons = [f"{k}:{'OK' if v.tradeable else 'NO'}({v.direction},{v.confidence:.2f})"
                   for k, v in all_models.items()]
        return OUSignal(
            False, None, 3, 0.0, score, reasons,
            models={k: v.detail for k, v in all_models.items()},
            skip_reason=f"NO_STRONG_MODEL top={top_conf:.3f}<{S.TOP_CONF_MIN}"
        )

    # ── Best expiry ───────────────────────────────────────────────
    expiry = best_expiry(prices, direction)

    reasons = [f"{k}:{'OK' if v.tradeable else 'NO'}({v.direction or '-'},{v.confidence:.2f})"
               for k, v in all_models.items()]

    return OUSignal(
        tradeable=True,
        direction=direction,
        expiry=expiry,
        confidence=round(confidence, 4),
        score=score,
        reasons=reasons,
        models={k: v.detail for k, v in all_models.items()}
    )
