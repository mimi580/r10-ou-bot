"""
R_10 OVER/UNDER DIGIT BOT — SETTINGS
======================================
Contract: DIGITOVER / DIGITUNDER on R_10
True probabilities:
  Over 5  (digits 6-9): P = 0.40
  Under 5 (digits 0-4): P = 0.40
  Equals 5:             P = 0.10
"""

import os

# ── Connection ────────────────────────────────────────────────────
DERIV_APP_ID    = "1089"
DERIV_API_TOKEN = os.environ.get("DERIV_API_TOKEN", "")
DERIV_WS_URL    = "wss://ws.derivws.com/websockets/v3"

# ── Contract ──────────────────────────────────────────────────────
SYMBOL          = "R_10"
BARRIER         = 5           # the digit barrier (over/under 5)
TRUE_PROB_OVER  = 0.40        # P(digit in 6,7,8,9)
TRUE_PROB_UNDER = 0.40        # P(digit in 0,1,2,3,4)

# ── Expiry ────────────────────────────────────────────────────────
# Dynamic: chosen per-trade by Best Expiry model (1–10 ticks)
EXPIRY_MIN      = 1
EXPIRY_MAX      = 10

# ── Tick buffer ───────────────────────────────────────────────────
TICK_BUFFER     = 500         # max digits kept in memory
WARMUP_TICKS    = 50          # minimum before any model votes

# ── Entropy gate ─────────────────────────────────────────────────
# Shannon entropy of last 50 digits. Max for uniform 0-9 = 3.322 bits
# If entropy > threshold, distribution is too uniform → no edge
ENTROPY_WINDOW          = 100
ENTROPY_MAX_THRESHOLD   = 3.20    # skip if entropy exceeds this

# ── Z-Score ───────────────────────────────────────────────────────
ZSCORE_WINDOWS          = [20, 35, 50, 75, 100]   # multi-window scan
ZSCORE_MIN_WINDOW       = 20      # absolute minimum window size
ZSCORE_THRESHOLD        = 1.8     # |Z| must exceed this to vote
ZSCORE_STRONG           = 2.5     # above this = strong signal

# ── Chi-Square ────────────────────────────────────────────────────
CHISQ_WINDOW            = 100     # ticks for chi-square test
CHISQ_PVALUE_MAX        = 0.10    # reject null if p < this

# ── Recency weighting (exponential decay) ─────────────────────────
RECENCY_HALFLIFE        = 20      # ticks — recent data weighted more

# ── Markov chain ─────────────────────────────────────────────────
MARKOV_WINDOW           = 150     # ticks for transition matrix

# ── Volatility filter ─────────────────────────────────────────────
VOL_SHORT_WINDOW        = 20      # recent tick range window
VOL_LONG_WINDOW         = 100     # baseline tick range window
VOL_SPIKE_RATIO         = 1.5     # skip if short/long > this

# ── Confluence ────────────────────────────────────────────────────
MODELS_REQUIRED         = 3       # votes needed out of 4 signal models
CONFIDENCE_MIN          = 0.60    # avg confidence of passing models
TOP_CONF_MIN            = 0.70    # at least one model must exceed this

# ── Martingale ────────────────────────────────────────────────────
# $0.35 → $0.66 → $1.25 → $2.36 → reset
FIRST_STAKE             = 0.35
MARTINGALE_FACTOR       = 1.89
MARTINGALE_AFTER        = 2       # consecutive losses before step-up
MARTINGALE_MAX_STEP     = 3

# ── Risk ──────────────────────────────────────────────────────────
TARGET_PROFIT           = 10.0
STOP_LOSS               = 20.0

# ── Breathing cooldown ────────────────────────────────────────────
COOLDOWN_MIN            = 30      # seconds (digits settle faster)
COOLDOWN_MAX            = 60

# ── Reconnect ─────────────────────────────────────────────────────
RECONNECT_BASE          = 3
RECONNECT_MAX           = 60

# ── Telegram ──────────────────────────────────────────────────────
TELEGRAM_TOKEN          = os.environ.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID        = os.environ.get("TELEGRAM_CHAT_ID", "")

# ── Logging ───────────────────────────────────────────────────────
LOG_FILE                = "/tmp/r10_ou_bot.log"
TRADES_FILE             = "/tmp/r10_ou_trades.csv"
STATS_FILE              = "/tmp/r10_ou_stats.json"
