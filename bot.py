"""
R_10 OVER/UNDER DIGIT BOT
===========================
Trades DIGITOVER / DIGITUNDER on R_10 (Volatility 10 Index).

ARCHITECTURE:
  - Entropy gate first — no edge in uniform distribution
  - Volatility filter — spike = unreliable digit patterns
  - 4 models must reach 3-of-4 consensus WITH direction agreement
  - Best expiry chosen dynamically (1-10 ticks)
  - Trade lock: one position at a time, no evaluation during open trade
  - Direct ws.recv() for buy confirmation (same fix as hz10v bot)
  - Breathing cooldown: 30-60s (shorter than ER bot — digits settle in ticks)
  - Fallback poller for settlement

DIGIT CONTRACT MECHANICS:
  DIGITOVER  barrier=5: wins if last digit of price > 5 (digits 6,7,8,9)
  DIGITUNDER barrier=5: wins if last digit of price < 5 (digits 0,1,2,3,4)
  The last digit is the final digit of the price at expiry.
  Expiry is measured in ticks (1-10).
"""

import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import asyncio, json, random, time, uuid
from collections import deque
from typing import Optional

import numpy as np
import websockets
from websockets.exceptions import ConnectionClosed, WebSocketException

import settings as S
from models  import evaluate, OUSignal
from risk    import RiskManager
from logger  import setup_logger, TradeLogger, Telegram

log = setup_logger()


class R10OUBot:

    def __init__(self):
        self.ws:            Optional[websockets.WebSocketClientProtocol] = None
        self.connected      = False
        self.balance        = 0.0
        self.risk:          Optional[RiskManager] = None
        self.tlog           = TradeLogger()
        self.tg             = Telegram()

        # Tick/price buffer — stores full prices (not just digits)
        # Models extract digits internally from prices
        self._prices        = deque(maxlen=S.TICK_BUFFER)
        self._tick_count    = 0

        # Trade state
        self.in_trade       = False
        self._cooldown_until = 0.0
        self._pending       = {}

        # WS
        self._req_id        = 0
        self._msg_buffer    = []

    def _nid(self) -> int:
        self._req_id += 1
        return self._req_id

    def _prices_arr(self) -> np.ndarray:
        return np.array(self._prices, dtype=np.float64)

    # ─── Reconnect loop ───────────────────────────────────────────

    async def run(self):
        log.info("=" * 65)
        log.info("R_10 OVER/UNDER DIGIT BOT")
        log.info(f"Symbol: {S.SYMBOL} | Barrier: {S.BARRIER} | "
                 f"Expiry: {S.EXPIRY_MIN}-{S.EXPIRY_MAX} ticks (dynamic)")
        log.info(f"Models: ZScore + ChiSquare + Multinomial + Markov")
        log.info(f"Gates: Entropy ≤{S.ENTROPY_MAX_THRESHOLD} | "
                 f"Vol ≤{S.VOL_SPIKE_RATIO}× | "
                 f"Warmup {S.WARMUP_TICKS} ticks")
        log.info(f"Confluence: {S.MODELS_REQUIRED}/4 | "
                 f"Conf ≥{S.CONFIDENCE_MIN} | Top ≥{S.TOP_CONF_MIN}")
        log.info("=" * 65)

        delay, attempt = S.RECONNECT_BASE, 0
        while True:
            try:
                attempt += 1
                log.info(f"Connecting (attempt {attempt})...")
                await self._connect()
                delay = S.RECONNECT_BASE; attempt = 0
            except (ConnectionClosed, WebSocketException) as e:
                log.warning(f"WS closed: {e}")
            except asyncio.TimeoutError:
                log.warning("Connection timed out")
            except Exception as e:
                log.error(f"Unexpected error: {e}", exc_info=True)

            self.connected = False
            if self.in_trade:
                log.warning("Disconnected mid-trade — releasing lock")
                self.in_trade = False

            log.info(f"Reconnecting in {delay}s...")
            await asyncio.sleep(delay)
            delay = min(delay * 2, S.RECONNECT_MAX)

    # ─── Connection ───────────────────────────────────────────────

    async def _connect(self):
        url = f"{S.DERIV_WS_URL}?app_id={S.DERIV_APP_ID}"
        async with websockets.connect(
            url, ping_interval=30, ping_timeout=20, close_timeout=5
        ) as ws:
            self.ws        = ws
            self.connected = True

            await self._send_raw({"authorize": S.DERIV_API_TOKEN})
            auth = json.loads(await asyncio.wait_for(ws.recv(), 15.0))
            if auth.get("error"):
                raise Exception(f"Auth failed: {auth['error']['message']}")

            self.balance = float(auth["authorize"]["balance"])
            log.info(f"Authorized | Balance: ${self.balance:.2f}")

            if self.risk is None:
                self.risk = RiskManager(self.balance)
            else:
                self.risk.sync(self.balance)

            await self._send_raw({"balance": 1, "subscribe": 1})
            await self._send_raw({"ticks": S.SYMBOL, "subscribe": 1})
            log.info(f"Subscribed to {S.SYMBOL}")

            self.tg.send(
                f"🎯 <b>R_10 O/U Bot STARTED</b>\n"
                f"Balance: <b>${self.balance:.2f}</b>\n"
                f"Strategy: Over/Under {S.BARRIER} | Dynamic expiry"
            )

            async for raw in ws:
                if not self.connected:
                    break
                try:
                    await self._handle(json.loads(raw))
                except Exception as e:
                    log.error(f"Handle error: {e}", exc_info=True)

                while self._msg_buffer:
                    msg = self._msg_buffer.pop(0)
                    try:
                        await self._handle(msg)
                    except Exception as e:
                        log.error(f"Buffer handle error: {e}", exc_info=True)

    async def _send_raw(self, payload: dict) -> int:
        rid = self._nid()
        payload["req_id"] = rid
        if self.ws and self.connected:
            try:
                await asyncio.wait_for(self.ws.send(json.dumps(payload)), 10.0)
            except Exception as e:
                log.warning(f"Send error: {e}")
        return rid

    # ─── Message router ───────────────────────────────────────────

    async def _handle(self, msg: dict):
        t = msg.get("msg_type")
        if   t == "tick":
            await self._on_tick(msg["tick"])
        elif t == "balance":
            self.balance = float(msg["balance"]["balance"])
            if self.risk:
                self.risk.sync(self.balance)
        elif t == "proposal_open_contract":
            await self._on_contract(msg["proposal_open_contract"])
        elif t == "buy":
            log.debug(f"Stray buy in main loop: req_id={msg.get('req_id')}")
        elif t == "error":
            log.error(f"API error: {msg.get('error', {}).get('message', '?')}")

    # ─── Tick processing ──────────────────────────────────────────

    async def _on_tick(self, tick: dict):
        price = float(tick["quote"])
        self._prices.append(price)
        self._tick_count += 1

        # Log warmup progress
        if self._tick_count < S.WARMUP_TICKS:
            if self._tick_count % 10 == 0:
                log.info(f"Warming up {self._tick_count}/{S.WARMUP_TICKS} ticks")
            return

        # Hard trade lock
        if self.in_trade:
            return

        if not self.risk or not self.risk.bot_active:
            return

        # Breathing cooldown
        now = time.time()
        if now < self._cooldown_until:
            return

        await self._evaluate()

    # ─── Signal evaluation ────────────────────────────────────────

    async def _evaluate(self):
        prices = self._prices_arr()
        signal = evaluate(prices)

        if not signal.tradeable:
            sr = signal.skip_reason
            # Only log meaningful skips at INFO level
            if any(k in sr for k in ["LOW_CONF", "NO_STRONG", "SPLIT", "AGREEMENT"]):
                log.info(f"SKIP | {sr}")
            else:
                log.debug(f"SKIP | {sr}")
            return

        stake = self.risk.stake()
        if stake == 0:
            return

        # Lock immediately
        self.in_trade = True

        log.info(
            f"SIGNAL ✅ | {signal.direction} | "
            f"expiry={signal.expiry}t | conf={signal.confidence:.4f} | "
            f"score={signal.score}/4 | stake=${stake:.2f} | "
            f"{' | '.join(signal.reasons)}"
        )

        await self._place_trade(signal, stake)

    # ─── Trade placement ──────────────────────────────────────────

    async def _place_trade(self, signal: OUSignal, stake: float):
        """
        Send buy and read response directly via ws.recv().
        Same pattern as hz10v bot — no blocking the message loop.
        """
        trade_id    = str(uuid.uuid4())[:8].upper()
        rid         = self._nid()
        contract    = "DIGITOVER" if signal.direction == "OVER" else "DIGITUNDER"

        payload = {
            "buy": 1,
            "price": stake,
            "req_id": rid,
            "parameters": {
                "contract_type": contract,
                "symbol":        S.SYMBOL,
                "duration":      signal.expiry,
                "duration_unit": "t",
                "basis":         "stake",
                "amount":        stake,
                "currency":      "USD",
                "barrier":       str(S.BARRIER),
            },
        }

        try:
            await asyncio.wait_for(self.ws.send(json.dumps(payload)), 10.0)
        except Exception as e:
            log.error(f"Send failed: {e} — releasing lock")
            self._release_lock()
            return

        # Direct recv — buffer everything else
        buy_resp = None
        deadline = time.time() + 15.0

        while time.time() < deadline:
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            try:
                raw = await asyncio.wait_for(self.ws.recv(), timeout=remaining)
            except asyncio.TimeoutError:
                break
            except Exception as e:
                log.error(f"WS recv error: {e}")
                break

            msg      = json.loads(raw)
            msg_type = msg.get("msg_type")
            msg_rid  = msg.get("req_id")

            if msg_type == "buy" and msg_rid == rid:
                buy_resp = msg
                break
            else:
                self._msg_buffer.append(msg)

        if buy_resp is None:
            log.error("Buy response timeout — lock released.")
            self._release_lock()
            return

        if "error" in buy_resp:
            err = buy_resp["error"].get("message", "unknown")
            log.error(f"Buy rejected: {err}")
            self._release_lock()
            return

        buy_data    = buy_resp.get("buy", {})
        contract_id = buy_data.get("contract_id")
        if not contract_id:
            log.error("No contract_id in buy response")
            self._release_lock()
            return

        log.info(
            f"PLACED {trade_id} | cid={contract_id} | "
            f"{contract} | barrier={S.BARRIER} | {signal.expiry}t | ${stake:.2f}"
        )

        self.tg.send(
            f"🎯 <b>TRADE PLACED</b> [R_10]\n"
            f"{contract} | barrier={S.BARRIER} | {signal.expiry} ticks\n"
            f"Stake: <b>${stake:.2f}</b> | conf={signal.confidence:.3f}\n"
            f"{' | '.join(signal.reasons[:3])}"
        )

        self._pending = {
            "trade_id":    trade_id,
            "contract_id": contract_id,
            "stake":       stake,
            "signal":      signal,
            "mg_step":     self.risk._mg_step,
        }

        # Subscribe for settlement push
        await self._send_raw({
            "proposal_open_contract": 1,
            "contract_id": contract_id,
            "subscribe": 1,
        })

        # Fallback poller — digit contracts expire in ticks so settle fast
        asyncio.create_task(self._poll(contract_id, signal.expiry))

    def _release_lock(self):
        self.in_trade        = False
        self._cooldown_until = time.time() + S.COOLDOWN_MIN

    # ─── Settlement push ──────────────────────────────────────────

    async def _on_contract(self, contract: dict):
        status = contract.get("status")
        if status not in ("won", "lost", "sold"):
            return
        cid  = contract.get("contract_id")
        meta = self._pending
        if not meta or meta.get("contract_id") != cid:
            return
        await self._settle(contract, meta)

    # ─── Fallback poller ──────────────────────────────────────────

    async def _poll(self, contract_id: str, expiry_ticks: int):
        """
        Digit contracts settle within seconds.
        Start polling after expiry_ticks + 5 second buffer.
        """
        try:
            # Wait for contract to expire
            await asyncio.sleep(expiry_ticks * 2 + 5)

            for attempt in range(1, 20):  # up to 20 attempts
                meta = self._pending
                if not meta or meta.get("contract_id") != contract_id:
                    return   # already settled via push
                if not self.connected:
                    return

                log.debug(f"Polling settlement {contract_id} ({attempt}/20)")
                await self._send_raw({
                    "proposal_open_contract": 1,
                    "contract_id": contract_id,
                })
                await asyncio.sleep(3)

            log.error(f"Contract {contract_id} never settled after polling")
            self._pending = {}
            self._release_lock()

        except asyncio.CancelledError:
            pass
        except Exception as e:
            log.error(f"Poll error: {e}", exc_info=True)
            self._release_lock()

    # ─── Settlement ───────────────────────────────────────────────

    async def _settle(self, contract: dict, meta: dict):
        profit = float(contract.get("profit", 0))
        win    = contract.get("status") == "won"
        stake  = meta["stake"]
        signal = meta["signal"]

        alerts = self.risk.record(profit, win)

        self.tlog.record(
            direction=signal.direction,
            expiry=signal.expiry,
            stake=stake,
            profit=profit,
            win=win,
            confidence=signal.confidence,
            score=signal.score,
            models=signal.models,
            mg_step=meta["mg_step"],
            balance=self.balance,
        )

        icon    = "✅" if win else "❌"
        summary = self.risk.summary_line()
        log.info(f"{icon} {'WIN' if win else 'LOSS'} | "
                 f"P&L ${profit:+.2f} | {summary}")

        self.tg.send(
            f"{icon} <b>{'WIN' if win else 'LOSS'}</b> [R_10 O/U]\n"
            f"P&L: <b>${profit:+.2f}</b> | Bal: ${self.balance:.2f}\n"
            f"{summary}"
        )

        for kind, msg in alerts.items():
            self.tg.send(f"🛑 <b>{kind}</b>: {msg}")

        # Breathing cooldown
        cooldown = random.uniform(S.COOLDOWN_MIN, S.COOLDOWN_MAX)
        self._cooldown_until = time.time() + cooldown
        log.info(f"Breathing {cooldown:.0f}s")

        self._pending = {}
        self.in_trade = False   # unlock AFTER everything

        self._scoreboard(win, profit, signal)

    # ─── Terminal scoreboard ──────────────────────────────────────

    def _scoreboard(self, win: bool, profit: float, signal: OUSignal):
        G = "\033[92m"; R = "\033[91m"; Y = "\033[93m"
        B = "\033[94m"; M = "\033[90m"; X = "\033[0m"; BO = "\033[1m"

        r   = self.risk
        wr  = r.wins / r.total_trades * 100 if r.total_trades else 0
        wc  = G if wr >= 60 else Y if wr >= 52 else R
        pc  = G if r.daily_pnl >= 0 else R
        mgc = R if r._mg_step >= 2 else Y if r._mg_step == 1 else M
        res = f"{G}WIN ✅{X}" if win else f"{R}LOSS ❌{X}"
        pnl = f"{G}+${profit:.2f}{X}" if profit >= 0 else f"{R}-${abs(profit):.2f}{X}"
        dir_c = G if signal.direction == "OVER" else B

        print(f"\n{BO}{'─'*65}{X}")
        print(f"  {BO}[R_10 O/U]{X}  {res}  {dir_c}{signal.direction}{X}  "
              f"exp={signal.expiry}t  P&L {pnl}  Bal {B}${r.balance:.2f}{X}")
        print(f"  {M}{'─'*63}{X}")
        print(f"  {'Trades':>8}  {'Wins':>6}  {'Losses':>7}  "
              f"{'WR':>6}  {'P&L':>9}  {'Stake':>7}  {'MG':>4}")
        print(f"  {r.total_trades:>8}  "
              f"{G}{r.wins:>6}{X}  "
              f"{R}{r.losses:>7}{X}  "
              f"{wc}{wr:>5.1f}%{X}  "
              f"{pc}{r.daily_pnl:>+9.2f}{X}  "
              f"{Y}${r.current_stake:>5.2f}{X}  "
              f"{mgc}{'s'+str(r._mg_step) if r._mg_step else 'base':>4}{X}")
        print(f"{BO}{'─'*65}{X}\n", flush=True)


# ─────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not S.DERIV_API_TOKEN:
        print("ERROR: Set DERIV_API_TOKEN environment variable")
        sys.exit(1)
    try:
        asyncio.run(R10OUBot().run())
    except KeyboardInterrupt:
        log.info("Stopped by user.")
