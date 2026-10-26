"""Market data provider abstraction.

The strategy engine is provider-independent: it only calls get_bars() and
get_quote() and reads the normalized metadata (source, timestamps, freshness,
session, integrity). Concrete providers:

- SimulatedProvider  (kind=SIMULATED) — deterministic demo data. MUST NEVER
  produce an executable live BUY; the engine gates on provider mode.
- UpstoxV3Provider    (kind=LIVE) — official Upstox Market Data Feed V3 REST
  (Analytics Token / access token). No deprecated V2 WebSocket.

Mode state machine (provider-level, enforced by the engine):
  LIVE      — authenticated live feed connected AND freshness+integrity pass
  DEGRADED  — live provider active but data stale / partial / integrity warn
  FAILURE   — live provider active but auth/network/rate-limit failure
  SIMULATED — MockProvider active (demo only)
Only LIVE permits executable BUY.
"""

import gzip
import hashlib
import json
import logging
import os
import threading
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv

# Provider is constructed at import time, so credentials must be loaded here
# (before any other module's dotenv call would run).
load_dotenv(Path(__file__).resolve().parent / ".env")

from universe import UNIVERSE_MAP

IST = timezone(timedelta(hours=5, minutes=30))
N_BARS = 220
QUOTE_MAX_AGE_SEC = int(os.environ.get("QUOTE_MAX_AGE_SEC", "120"))
CANDLE_MAX_AGE_SEC = int(os.environ.get("CANDLE_MAX_AGE_SEC", "90000"))
MIN_VALID_BARS = 100     # minimum VALID candles for the historical-data quality gate
MAX_HISTORY_CHUNKS = 6   # adaptive fetch budget: 6 x 150d ≈ 900 calendar days (~2.5y, post-2020)

# Shared, process-wide cache of still-valid Groww access tokens keyed by API
# key hash. Lets the scan pipeline and post-launch connect/re-verify REUSE a
# valid authenticated session instead of re-authenticating (and burning the
# 5/s · 30/min · 150/day auth quota) on every scan/health/re-verify storm.
_TOKEN_CACHE: dict[str, tuple] = {}
_TOKEN_CACHE_LOCK = threading.Lock()

# Auth 429 cooldown shared by every GrowwV1Provider using the same API key, so a
# fresh instance (connect / re-verify / hot-swap) never re-hits a throttled login.
_AUTH_COOLDOWN: dict[str, tuple[float, int]] = {}  # key hash -> (until_epoch, strikes)
# Why that cooldown is active ("auth rate-limited" after a 429, "authentication failure"
# after rejected credentials), so every caller reports the real reason.
_AUTH_COOLDOWN_REASON: dict[str, str] = {}  # key hash -> reason

# Rejected credentials (login 401/403) do not fix themselves: wait this long before the
# next login instead of retrying on every request (Groww allows 150 logins / 24h).
AUTH_FAILURE_COOLDOWN_SEC = 900

# Process-wide pacing for Groww data calls. A scan fetches candles + a quote for
# every symbol back to back; unpaced, that burst trips Groww's data rate limit
# (429) within seconds and the whole scan falls back to demo data.
GROWW_DATA_RPS = float(os.environ.get("GROWW_DATA_RPS", "4"))
_DATA_PACE_LOCK = threading.Lock()
_DATA_NEXT_SLOT = [0.0]  # monotonic time the next data request may start


def _pace_data_request() -> None:
    import time

    if GROWW_DATA_RPS <= 0:
        return
    with _DATA_PACE_LOCK:
        now = time.monotonic()
        slot = max(now, _DATA_NEXT_SLOT[0])
        _DATA_NEXT_SLOT[0] = slot + 1.0 / GROWW_DATA_RPS
    if slot > now:
        time.sleep(slot - now)

logger = logging.getLogger("provider")


def _key_hash(api_key: str) -> str:
    return hashlib.sha256((api_key or "").encode()).hexdigest()[:24]


# Persistent copy of the access token (Mongo, Fernet-encrypted like the stored broker
# credentials) so a restart / redeploy reuses today's session instead of logging in
# again. Groww allows only 150 token requests per 24h; tokens expire daily 06:00 IST.
_TOKEN_STORE = None


def _token_store():
    global _TOKEN_STORE
    if _TOKEN_STORE is None:
        from db import get_sync_collection

        _TOKEN_STORE = get_sync_collection("groww_token_cache")
    return _TOKEN_STORE


def _next_token_rollover(now: datetime | None = None) -> datetime:
    """Next 06:00 IST (Groww's daily access-token expiry), in UTC."""
    now_ist = (now or datetime.now(timezone.utc)).astimezone(IST)
    roll = now_ist.replace(hour=6, minute=0, second=0, microsecond=0)
    if now_ist >= roll:
        roll += timedelta(days=1)
    return roll.astimezone(timezone.utc)


def _token_usable(expiry: datetime | None, now: datetime | None = None) -> bool:
    """Whether a token with this expiry should still be used rather than re-minted.
    Normally refresh 5 min early; but a token due at the upcoming 06:00 IST rollover
    is used until it actually expires, since a token minted now would expire at the
    same 06:00 (re-minting there just logs in again on every request)."""
    if expiry is None:
        return True
    now = now or datetime.now(timezone.utc)
    if abs((expiry - _next_token_rollover(now)).total_seconds()) <= 60:
        return now < expiry
    return now < expiry - timedelta(minutes=5)


def load_persisted_token(key_hash: str):
    """(token, expiry) saved by an earlier process if still valid for >5 min, else None.
    Best effort: any store/decrypt problem just means a normal login."""
    try:
        doc = _token_store().find_one({"_id": key_hash})
        if not doc:
            return None
        exp = datetime.fromisoformat(doc["expiry"])
        if not _token_usable(exp):
            return None
        import routes_groww

        return routes_groww.decrypt(doc["token_enc"]), exp
    except Exception:
        return None


def persist_token(key_hash: str, token: str, expiry: datetime) -> None:
    try:
        import routes_groww

        _token_store().replace_one(
            {"_id": key_hash},
            {"_id": key_hash, "token_enc": routes_groww.encrypt(token), "expiry": expiry.isoformat(),
             "saved_at": datetime.now(timezone.utc).isoformat()},
            upsert=True,
        )
    except Exception:
        pass


def forget_persisted_token(key_hash: str) -> None:
    try:
        _token_store().delete_one({"_id": key_hash})
    except Exception:
        pass


def auth_cooldown_until(api_key: str) -> float:
    """Epoch seconds until which Groww auth for this key must not be retried (0 = free)."""
    if not api_key:
        return 0.0
    with _TOKEN_CACHE_LOCK:
        return _AUTH_COOLDOWN.get(_key_hash(api_key), (0.0, 0))[0]


def _retry_after_seconds(response) -> float:
    """Parse a Retry-After header (delta-seconds or HTTP-date). 0 when absent."""
    try:
        raw = (response.headers or {}).get("Retry-After")
    except AttributeError:
        return 0.0
    if not raw:
        return 0.0
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        pass
    try:
        from email.utils import parsedate_to_datetime

        return max(0.0, (parsedate_to_datetime(raw) - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return 0.0


class ProviderError(Exception):
    """Raised when a live provider cannot return trustworthy data."""


# Non-numeric sentinels Groww (or any feed) may send for an absent value.
_NULLISH = {"", "-", "--", "n/a", "na", "null", "none", "nan", "inf", "-inf", "+inf"}


def to_num(x):
    """Safely coerce a feed value to a finite float, or None.

    Handles int/float, numeric strings (incl. thousands separators and stray
    whitespace), and common null sentinels. NEVER raises and NEVER fabricates:
    an unparseable/absent value becomes None (caller decides how to treat a
    genuinely missing field). bool is rejected (True/False are not prices)."""
    import math

    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        f = float(x)
        return f if math.isfinite(f) else None
    if isinstance(x, str):
        s = x.strip().replace(",", "").replace("\u202f", "").replace(" ", "")
        if not s or s.lower() in _NULLISH:
            return None
        try:
            f = float(s)
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def to_vol(x) -> int:
    """Safely coerce a feed volume to a non-negative int. NEVER raises; a
    missing/invalid volume is 0 (absence of data), never fabricated."""
    f = to_num(x)
    if f is None or f < 0:
        return 0
    return int(f)


def _seed(symbol: str) -> int:
    return int(hashlib.sha256(symbol.encode()).hexdigest(), 16) % (2**32)


def _session_status(now_ist: datetime) -> str:
    if now_ist.weekday() >= 5:
        return "CLOSED"
    mins = now_ist.hour * 60 + now_ist.minute
    if 9 * 60 <= mins < 9 * 60 + 15:
        return "PRE_OPEN"
    return "OPEN" if 9 * 60 + 15 <= mins <= 15 * 60 + 30 else "CLOSED"


def check_bar_integrity(bars: list) -> list:
    """Return a list of integrity issues; empty means clean."""
    issues = []
    prev_ts = None
    for i, b in enumerate(bars):
        if b["high"] < b["low"]:
            issues.append(f"bar{i}: high<low")
        o = b.get("open")  # None for Groww daily candles (no open supplied)
        if min(x for x in (o, b["high"], b["low"], b["close"]) if x is not None) <= 0:
            issues.append(f"bar{i}: non-positive price")
        if not ((o is None or b["low"] <= o <= b["high"]) and b["low"] <= b["close"] <= b["high"]):
            issues.append(f"bar{i}: OHLC out of range")
        if prev_ts is not None and b["date"] < prev_ts:
            issues.append(f"bar{i}: timestamp moved backwards")
        prev_ts = b["date"]
    return issues


def check_quote_integrity(q: dict) -> list:
    issues = []
    if q.get("ltp") in (None, 0):
        issues.append("missing LTP")
        return issues
    if q.get("prev_close", 0) <= 0:
        issues.append("invalid previous close")
    if q.get("day_high", 0) < q.get("day_low", 0):
        issues.append("high<low")
    try:
        if not (q["day_low"] <= q["ltp"] <= q["day_high"]):
            issues.append("LTP outside day range")
    except (KeyError, TypeError):
        issues.append("malformed quote")
    # impossible jump vs previous close (>35% intraday is suspicious)
    if q.get("prev_close"):
        move = abs(q["ltp"] - q["prev_close"]) / q["prev_close"]
        if move > 0.35:
            issues.append("impossible price jump vs prev close")
    return issues


class MarketDataProvider(ABC):
    name = "base"
    kind = "SIMULATED"

    @abstractmethod
    def get_bars(self, symbol: str):
        ...

    @abstractmethod
    def get_quote(self, symbol: str):
        ...

    def health(self) -> dict:
        return {"mode": "SIMULATED", "verified": False, "detail": "base"}

    def get_index_quote(self, trading_symbol: str) -> dict | None:
        """Live level + day change for an exchange index (e.g. NIFTY, INDIAVIX), or
        None when this feed has no index data. Never derived from stock prices."""
        return None


# --------------------------------------------------------------------------
# Simulated / demo provider (deterministic). DEMO ONLY — never executable.
# --------------------------------------------------------------------------
class SimulatedProvider(MarketDataProvider):
    name = "mock-sim-v1"
    kind = "SIMULATED"

    def __init__(self):
        self._bars_cache: dict[str, dict] = {}

    def _generate_bars(self, symbol: str) -> list:
        rng = np.random.default_rng(_seed(symbol))
        base_price = float(rng.uniform(180, 3800))
        trend_bias = float(rng.uniform(-0.0010, 0.0018))
        vol = float(rng.uniform(0.012, 0.030))
        t = np.arange(N_BARS)
        wave = 0.0009 * np.sin(t / 18.0 + rng.uniform(0, 6.28)) + 0.0006 * np.sin(t / 7.0)
        rets = rng.normal(trend_bias, vol, N_BARS) + wave
        closes = base_price * np.cumprod(1 + rets)
        opens = np.empty(N_BARS)
        opens[0] = closes[0] * (1 - rets[0])
        opens[1:] = closes[:-1] * (1 + rng.normal(0, vol * 0.25, N_BARS - 1))
        highs = np.maximum(opens, closes) * (1 + np.abs(rng.normal(0, vol * 0.6, N_BARS)))
        lows = np.minimum(opens, closes) * (1 - np.abs(rng.normal(0, vol * 0.6, N_BARS)))
        base_vol = float(rng.uniform(4e5, 1.4e7))
        volumes = base_vol * (1 + np.abs(rng.normal(0, 0.45, N_BARS)))
        if rng.random() < 0.5:
            volumes[-3:] *= rng.uniform(1.4, 2.6)
        today = datetime.now(IST).date()
        dates = [(today - timedelta(days=int(N_BARS - 1 - i))).isoformat() for i in range(N_BARS)]
        return [
            {
                "date": dates[i],
                "open": round(float(opens[i]), 2),
                "high": round(float(max(highs[i], opens[i], closes[i])), 2),
                "low": round(float(min(lows[i], opens[i], closes[i])), 2),
                "close": round(float(closes[i]), 2),
                "volume": int(volumes[i]),
            }
            for i in range(N_BARS)
        ]

    def get_bars(self, symbol: str):
        if symbol not in self._bars_cache:
            self._bars_cache[symbol] = self._generate_bars(symbol)
        return self._bars_cache[symbol]

    def get_quote(self, symbol: str):
        bars = self.get_bars(symbol)
        last, prev = bars[-1], bars[-2]
        now_ist = datetime.now(IST)
        rng = np.random.default_rng((_seed(symbol) + now_ist.hour * 60 + now_ist.minute) % (2**32))
        ltp = round(last["close"] * (1 + float(rng.normal(0, 0.004))), 2)
        ts = datetime.now(timezone.utc)
        return {
            "symbol": symbol,
            "ltp": ltp,
            "open": last["open"],
            "prev_close": prev["close"],
            "day_high": round(max(last["high"], ltp), 2),
            "day_low": round(min(last["low"], ltp), 2),
            "volume": last["volume"],
            "source": self.name,
            "exchange_timestamp": None,
            "provider_timestamp": ts.isoformat(),
            "received_at": ts.isoformat(),
            "timestamp": ts.isoformat(),
            "age_seconds": 0,
            "session": _session_status(now_ist),
            "quality": "SIMULATED",
            "fresh": True,
            "simulated": True,
        }

    def health(self) -> dict:
        return {"mode": "SIMULATED", "verified": False, "detail": "Deterministic demo feed — not live exchange data."}


# --------------------------------------------------------------------------
# Upstox Market Data Feed V3 (official REST). Analytics Token / access token.
# STATUS: INACTIVE / NOT CONFIGURED — the user's broker is Groww. This adapter
# is kept for reference/reuse but is NEVER selected by _build_provider().
# --------------------------------------------------------------------------
class UpstoxV3Provider(MarketDataProvider):
    name = "upstox-v3"
    kind = "LIVE"
    BASE = "https://api.upstox.com"
    INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"

    def __init__(self, token: str):
        self.token = token
        self._h = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        self._keymap: dict[str, str] = {}
        self._bars_cache: dict[str, list] = {}
        self._bars_day = None

    # -- instrument mapping (trading_symbol -> instrument_key, NSE_EQ) --
    def _ensure_instruments(self):
        if self._keymap:
            return
        raw = requests.get(self.INSTRUMENTS_URL, timeout=30).content
        rows = json.loads(gzip.decompress(raw))
        for x in rows:
            if x.get("segment") == "NSE_EQ" and x.get("trading_symbol"):
                self._keymap[x["trading_symbol"].upper()] = x["instrument_key"]

    def _key(self, symbol: str) -> str:
        self._ensure_instruments()
        key = self._keymap.get(symbol.upper())
        if not key:
            raise ProviderError(f"No NSE instrument_key for {symbol}")
        return key

    def _get(self, path: str, **params):
        try:
            r = requests.get(self.BASE + path, headers=self._h, params=params, timeout=15)
        except requests.RequestException as e:
            raise ProviderError(f"network: {e}")
        if r.status_code == 401:
            raise ProviderError("authentication failure (401)")
        if r.status_code == 429:
            raise ProviderError("rate limit (429)")
        if r.status_code >= 400:
            raise ProviderError(f"http {r.status_code}")
        try:
            return r.json()
        except ValueError:
            raise ProviderError("malformed response")

    def market_status(self, exchange: str = "NSE") -> str:
        try:
            d = self._get(f"/v2/market/status/{exchange}")
            return (d.get("data") or {}).get("status", "UNKNOWN")
        except ProviderError:
            return "UNKNOWN"

    def get_bars(self, symbol: str):
        today = datetime.now(IST).date()
        if self._bars_day != today:
            self._bars_cache.clear()
            self._bars_day = today
        if symbol in self._bars_cache:
            return self._bars_cache[symbol]
        key = self._key(symbol)
        to_date = today.isoformat()
        from_date = (today - timedelta(days=330)).isoformat()
        d = self._get(f"/v3/historical-candle/{requests.utils.quote(key, safe='')}/days/1/{to_date}/{from_date}")
        candles = ((d.get("data") or {}).get("candles") or [])
        if not candles:
            raise ProviderError(f"no candles for {symbol}")
        # candles: [ts, open, high, low, close, volume, oi]; Upstox returns desc
        rows = sorted(candles, key=lambda c: c[0])
        bars = [
            {
                "date": str(c[0])[:10],
                "open": round(float(c[1]), 2),
                "high": round(float(c[2]), 2),
                "low": round(float(c[3]), 2),
                "close": round(float(c[4]), 2),
                "volume": int(c[5]),
            }
            for c in rows
        ][-N_BARS:]
        issues = check_bar_integrity(bars)
        if issues:
            raise ProviderError("candle integrity: " + "; ".join(issues[:3]))
        self._bars_cache[symbol] = bars
        return bars

    def get_quote(self, symbol: str):
        key = self._key(symbol)
        d = self._get("/v3/market-quote/ohlc", instrument_key=key, interval="I1")
        data = (d.get("data") or {})
        node = data.get(key) or next(iter(data.values()), {}) if data else {}
        live = node.get("live_ohlc") or node.get("ohlc") or {}
        prev = node.get("prev_ohlc") or {}
        ltp = node.get("last_price") or live.get("close")
        now = datetime.now(timezone.utc)
        now_ist = datetime.now(IST)
        session = self.market_status("NSE")
        session_norm = "OPEN" if "OPEN" in session.upper() else ("PRE_OPEN" if "PRE" in session.upper() else "CLOSED")
        ex_ts = node.get("timestamp") or live.get("timestamp")
        age = 0
        try:
            if ex_ts:
                ex_dt = datetime.fromisoformat(str(ex_ts).replace("Z", "+00:00"))
                age = max(0, int((now - ex_dt.astimezone(timezone.utc)).total_seconds()))
        except (ValueError, TypeError):
            age = 0
        quote = {
            "symbol": symbol,
            "ltp": round(float(ltp), 2) if ltp is not None else None,
            "open": round(float(live.get("open") or 0), 2),
            "prev_close": round(float(prev.get("close") or 0), 2),
            "day_high": round(float(live.get("high") or 0), 2),
            "day_low": round(float(live.get("low") or 0), 2),
            "volume": int(node.get("volume") or live.get("volume") or 0),
            "source": self.name,
            "exchange_timestamp": ex_ts,
            "provider_timestamp": now.isoformat(),
            "received_at": now.isoformat(),
            "timestamp": now.isoformat(),
            "age_seconds": age,
            "session": session_norm,
            "quality": "OK",
            "simulated": False,
        }
        issues = check_quote_integrity(quote)
        # freshness: during OPEN session require recent tick; CLOSED uses official close
        stale = session_norm == "OPEN" and age > QUOTE_MAX_AGE_SEC
        quote["integrity_issues"] = issues
        quote["fresh"] = not issues and not stale
        if issues:
            quote["quality"] = "INTEGRITY_FAIL"
        elif stale:
            quote["quality"] = "STALE"
        return quote

    def health(self) -> dict:
        # lightweight verification: resolve instruments + one LTP + market status
        try:
            status = self.market_status("NSE")
            q = self.get_quote("RELIANCE")
            if q.get("integrity_issues"):
                return {"mode": "DEGRADED", "verified": False, "detail": "Integrity issue: " + "; ".join(q["integrity_issues"][:2]), "session": q["session"]}
            if not q.get("fresh"):
                return {"mode": "DEGRADED", "verified": False, "detail": f"Feed stale (age {q.get('age_seconds')}s)", "session": q["session"]}
            return {"mode": "LIVE", "verified": True, "detail": f"Upstox V3 connected · NSE {status}", "session": q["session"]}
        except ProviderError as e:
            return {"mode": "FAILURE", "verified": False, "detail": f"Upstox feed failure: {e}"}


# --------------------------------------------------------------------------
# Groww official Trading API (read-only market data, no order placement).
# Auth (groww.in/trade-api/docs/curl):
#   1. API Key + TOTP (RFC 6238 code from the TOTP secret, key_type=totp) — the
#      login used by the app. The API Key + Secret (approval) flow is NOT supported.
#   2. Direct Access Token (user-issued, expires daily ~06:00 IST)
# Tokens generated via TOTP are refreshed automatically before expiry and on
# 401/403 once. A direct access token cannot self-refresh — an
# expired/revoked token yields 401/403 -> FAILURE -> safe mode (never stale LIVE).
# Credentials are server-side only (env), never returned to the client,
# never logged. Historical data uses the CURRENT official endpoint
# GET /v1/historical/candles (the old /v1/historical/candle/range is
# deprecated per Groww docs and is not used).
# --------------------------------------------------------------------------
class GrowwV1Provider(MarketDataProvider):
    name = "groww-v1"
    kind = "LIVE"
    BASE = "https://api.groww.in"
    INSTRUMENTS_URL = "https://growwapi-assets.groww.in/instruments/instrument.csv"

    def __init__(self, api_key: str = "", totp_secret: str = "", access_token: str = ""):
        self.api_key = api_key
        self._direct_token = access_token or None
        self._totp_secret = totp_secret or None
        self._token: str | None = None
        self._expiry: datetime | None = None
        self._bars_cache: dict[str, list] = {}
        self._bars_day = None
        self._inst_map: dict[str, str] = {}  # NSE CASH trading_symbol -> groww_symbol
        self._inst_day = None
        self._token_lock = threading.Lock()  # one in-flight auth per instance
        self._token_cooldown_until = 0.0     # auth 429 backoff (Retry-After aware)
        self._rl_strikes = 0                 # consecutive auth 429s
        self._data_cooldown_until = 0.0      # data-endpoint 429 backoff
        self._data_rl_strikes = 0            # consecutive data 429s
        self._last_bars_meta: dict = {}      # candle fetched/valid/skipped stats

    # -- token lifecycle --
    def _totp_code(self) -> str:
        """RFC 6238 TOTP (SHA-1, 30s step, 6 digits) from a base32 secret — stdlib only."""
        import base64
        import hmac
        import struct
        import time

        secret = "".join(self._totp_secret.split()).upper().rstrip("=")
        key = base64.b32decode(secret + "=" * (-len(secret) % 8))
        digest = hmac.new(key, struct.pack(">Q", int(time.time()) // 30), hashlib.sha1).digest()
        off = digest[-1] & 0x0F
        return f"{(struct.unpack('>I', digest[off:off + 4])[0] & 0x7FFFFFFF) % 1000000:06d}"

    def _cache_key(self) -> str:
        return _key_hash(self.api_key)

    def _auth_cooldown_until(self) -> float:
        return max(self._token_cooldown_until, auth_cooldown_until(self.api_key))

    def _auth_backoff_error(self) -> "ProviderError":
        import time

        reason = getattr(self, "_auth_block_reason", None) or "auth rate-limited"
        if self.api_key:
            with _TOKEN_CACHE_LOCK:
                reason = _AUTH_COOLDOWN_REASON.get(self._cache_key(), reason)
        return ProviderError(f"{reason} — backing off {int(self._auth_cooldown_until() - time.time())}s")

    def _evict_cached_token(self) -> None:
        if self.api_key:
            with _TOKEN_CACHE_LOCK:
                _TOKEN_CACHE.pop(self._cache_key(), None)
            forget_persisted_token(self._cache_key())

    def _new_token(self) -> str:
        import time

        with self._token_lock:  # collapse duplicate concurrent auth requests
            now = datetime.now(timezone.utc)
            # Reuse a still-valid token minted by a concurrent caller.
            if self._token and _token_usable(self._expiry, now):
                return self._token
            # Reuse a still-valid shared session (e.g. just minted by a
            # connect/re-verify) instead of re-authenticating and burning quota.
            if self.api_key:
                with _TOKEN_CACHE_LOCK:
                    cached = _TOKEN_CACHE.get(self._cache_key())
                if cached and _token_usable(cached[1], now):
                    self._token, self._expiry = cached
                    return self._token
                # Session saved by an earlier process (restart / redeploy): no new login.
                persisted = load_persisted_token(self._cache_key())
                if persisted:
                    self._token, self._expiry = persisted
                    with _TOKEN_CACHE_LOCK:
                        _TOKEN_CACHE[self._cache_key()] = persisted
                    return self._token
            if time.time() < self._auth_cooldown_until():
                raise self._auth_backoff_error()
            if not self._totp_secret:
                raise ProviderError("authentication failure (TOTP secret not configured)")
            try:
                payload = {"key_type": "totp", "totp": self._totp_code()}
            except ValueError:  # not valid base32 (binascii.Error); never sent to Groww
                raise ProviderError("authentication failure (invalid TOTP secret)")
            try:
                r = requests.post(
                    f"{self.BASE}/v1/token/api/access",
                    headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                    json=payload,
                    timeout=15,
                )
            except requests.RequestException as e:
                raise ProviderError(f"network: {e}")
            logger.log(
                logging.INFO if r.status_code < 400 else logging.WARNING,
                "Groww login attempt: HTTP %s (retry-after=%s)",
                r.status_code, (getattr(r, "headers", None) or {}).get("Retry-After"),
            )
            if r.status_code in (401, 403):
                self._evict_cached_token()
                self._auth_block_reason = "authentication failure (invalid credentials)"
                self._token_cooldown_until = time.time() + AUTH_FAILURE_COOLDOWN_SEC
                if self.api_key:
                    with _TOKEN_CACHE_LOCK:
                        _AUTH_COOLDOWN[self._cache_key()] = (self._token_cooldown_until, self._rl_strikes)
                        _AUTH_COOLDOWN_REASON[self._cache_key()] = self._auth_block_reason
                raise ProviderError(
                    f"authentication failure (HTTP {r.status_code}, invalid credentials) "
                    f"— backing off {AUTH_FAILURE_COOLDOWN_SEC}s"
                )
            if r.status_code == 429:
                # Respect Groww's auth rate limit (5/s · 30/min · 150/day):
                # Retry-After when provided, else exponential backoff (30-min cap).
                wait = _retry_after_seconds(r)
                if self.api_key:
                    with _TOKEN_CACHE_LOCK:
                        shared = _AUTH_COOLDOWN.get(self._cache_key(), (0.0, 0))[1]
                    self._rl_strikes = max(self._rl_strikes, shared)
                if wait <= 0:
                    wait = min(120.0 * (2 ** self._rl_strikes), 1800.0)
                wait = min(wait, 6 * 3600.0)
                self._rl_strikes += 1
                self._token_cooldown_until = time.time() + wait
                self._auth_block_reason = "auth rate-limited"
                if self.api_key:
                    with _TOKEN_CACHE_LOCK:
                        _AUTH_COOLDOWN[self._cache_key()] = (self._token_cooldown_until, self._rl_strikes)
                        _AUTH_COOLDOWN_REASON[self._cache_key()] = self._auth_block_reason
                raise ProviderError(f"auth rate-limited (429) — backing off {int(wait)}s")
            if r.status_code >= 400:
                raise ProviderError(f"token http {r.status_code}")
            body = r.json()
            token = body.get("token")
            if not token:
                raise ProviderError("no token in response")
            self._token = token
            self._token_minted_at = time.time()
            try:
                if body.get("expiry"):
                    exp = datetime.fromisoformat(str(body["expiry"]).replace("Z", "+00:00"))
                    if exp.tzinfo is None:
                        exp = exp.replace(tzinfo=IST)  # Groww token expiry is IST-local
                    self._expiry = exp.astimezone(timezone.utc)
                else:
                    self._expiry = _next_token_rollover()  # no expiry in response: Groww's daily 06:00 IST
            except (ValueError, AttributeError):
                self._expiry = _next_token_rollover()
            self._rl_strikes = 0
            if self.api_key:
                with _TOKEN_CACHE_LOCK:
                    _AUTH_COOLDOWN.pop(self._cache_key(), None)
                    _AUTH_COOLDOWN_REASON.pop(self._cache_key(), None)
            if self.api_key and self._expiry:
                with _TOKEN_CACHE_LOCK:
                    _TOKEN_CACHE[self._cache_key()] = (token, self._expiry)
                persist_token(self._cache_key(), token, self._expiry)
            return token

    def _token_value(self) -> str:
        import time

        if self._direct_token:
            # User-issued token: cannot self-refresh. If it is expired/revoked,
            # Groww returns 401/403 -> ProviderError -> FAILURE -> safe mode.
            return self._direct_token
        now = datetime.now(timezone.utc)
        if not self._token or not _token_usable(self._expiry, now):
            if time.time() < self._auth_cooldown_until():
                raise self._auth_backoff_error()
            return self._new_token()
        return self._token

    def _apply_data_cooldown(self, response) -> None:
        """Retry-After-aware exponential backoff for data endpoints (cap 1h)."""
        import time

        wait = _retry_after_seconds(response)
        if wait <= 0:
            wait = min(60.0 * (2 ** self._data_rl_strikes), 900.0)
        self._data_rl_strikes += 1
        self._data_cooldown_until = time.time() + min(wait, 3600.0)
        self._data_block_reason = None

    def _get(self, path: str, params: dict):
        import time

        # Data-endpoint throttle: fail fast while rate-limited instead of
        # hammering the feed (prevents scan / re-verify request storms).
        if time.time() < self._data_cooldown_until:
            raise ProviderError(getattr(self, "_data_block_reason", None) or "data rate-limited — backing off")

        # circuit breaker: after repeated failures, back off briefly
        cb = getattr(self, "_cb", {"fails": 0, "open_until": 0.0})
        self._cb = cb
        if time.time() < cb["open_until"]:
            raise ProviderError("circuit open (recent failures) — backing off")

        def call():
            _pace_data_request()
            return requests.get(
                self.BASE + path,
                params=params,
                headers={
                    "Authorization": f"Bearer {self._token_value()}",
                    "Accept": "application/json",
                    "X-API-VERSION": "1.0",
                },
                timeout=15,
            )

        last_err = None
        reauthed = False
        for attempt in range(3):  # bounded retries, capped exponential backoff
            try:
                r = call()
                fresh = (time.time() - getattr(self, "_token_minted_at", 0.0) < 120
                         and _token_usable(self._expiry))  # a just-expired token (06:00 rollover) may re-auth
                if r.status_code in (401, 403) and not self._direct_token and not reauthed and not fresh:
                    # Token rejected: drop the cached/shared token, re-auth ONCE per request.
                    reauthed = True
                    self._evict_cached_token()
                    self._token = None
                    self._new_token()
                    r = call()
                if r.status_code in (401, 403):
                    # Still rejected with a fresh token: not an expired session (e.g. live
                    # data not enabled on the Groww plan). Stop re-authenticating and back off.
                    if r.status_code == 401:
                        self._evict_cached_token()
                    self._data_block_reason = (
                        f"live data unavailable (HTTP {r.status_code} from Groww data API with a fresh token) "
                        "— check the Groww plan includes live data; backing off"
                    )
                    self._data_cooldown_until = time.time() + 900
                    raise ProviderError(self._data_block_reason)
                if r.status_code == 429:
                    self._apply_data_cooldown(r)
                    raise ProviderError(f"data rate limit (429) — backing off {int(self._data_cooldown_until - time.time())}s")
                if r.status_code >= 400:
                    raise ProviderError(f"http {r.status_code}")
                body = r.json()
                if isinstance(body, dict) and body.get("status") == "FAILURE":
                    err = body.get("error")
                    msg = str(err.get("message") if isinstance(err, dict) else (err or "groww failure"))
                    if "rate limit" in msg.lower():
                        self._apply_data_cooldown(r)
                        raise ProviderError(f"data rate limit — backing off {int(self._data_cooldown_until - time.time())}s")
                    raise ProviderError(msg)
                cb["fails"] = 0
                self._data_rl_strikes = 0
                return body
            except (requests.RequestException, ValueError, ProviderError) as e:
                last_err = ProviderError(str(e)) if not isinstance(e, ProviderError) else e
                m = str(last_err).lower()
                if ("rate limit" in m or "rate-limited" in m or "live data unavailable" in m
                        or "authentication failure" in m):
                    raise last_err  # throttled / not entitled / bad credentials: fail fast, never re-login
                time.sleep(min(0.4 * (2 ** attempt), 2.0))
        cb["fails"] += 1
        if cb["fails"] >= 3:
            cb["open_until"] = time.time() + 30  # open circuit for 30s
        raise last_err or ProviderError("request failed")

    # -- instrument master (exchange-token / groww_symbol mapping validation) --
    def _ensure_instruments(self):
        today = datetime.now(IST).date()
        if self._inst_map and self._inst_day == today:
            return
        import csv
        import io

        try:
            r = requests.get(self.INSTRUMENTS_URL, timeout=60)
            r.raise_for_status()
        except requests.RequestException as e:
            raise ProviderError(f"instrument master fetch: {e}")
        m: dict[str, str] = {}
        for row in csv.DictReader(io.StringIO(r.text)):
            if row.get("segment") == "CASH" and row.get("exchange") == "NSE" and row.get("instrument_type") == "EQ":
                ts = (row.get("trading_symbol") or "").strip().upper()
                gs = (row.get("groww_symbol") or "").strip()
                if ts and gs:
                    m[ts] = gs
        if not m:
            raise ProviderError("instrument master empty")
        self._inst_map = m
        self._inst_day = today

    def _groww_symbol(self, symbol: str) -> str:
        self._ensure_instruments()
        gs = self._inst_map.get(symbol.upper())
        if not gs:
            raise ProviderError(f"No NSE instrument mapping for {symbol}")
        return gs

    # -- data --
    @staticmethod
    def _parse_candle(c) -> dict | None:
        """Validate + normalize ONE Groww candle row. Returns None for any
        malformed/partial row (null/missing/non-finite OHLC, bad timestamp,
        truncated row) so the caller SKIPS it and keeps processing valid
        candles. float(None)/float(bool) can never occur. Missing values are
        NEVER fabricated, interpolated or guessed; a null/absent volume is
        recorded as 0 (absence of data), never invented."""
        import math

        if isinstance(c, dict):
            ts = c.get("timestamp") or c.get("time") or c.get("date")
            ohlc = (c.get("open"), c.get("high"), c.get("low"), c.get("close"))
            vol = c.get("volume")
        elif isinstance(c, (list, tuple)) and len(c) >= 5:
            ts = c[0]
            ohlc = (c[1], c[2], c[3], c[4])
            vol = c[5] if len(c) > 5 else None
        else:
            return None
        if ts is None or isinstance(ts, bool):
            return None

        def _num(x):  # validate BEFORE converting to numeric
            if x is None or isinstance(x, bool):
                return None
            try:
                f = float(x)
            except (TypeError, ValueError):
                return None
            return f if math.isfinite(f) else None

        # Groww's daily candles carry no open (index 1 is null on every row), so
        # high/low/close are required but open is kept as None, never guessed.
        o, h, l, cl = (_num(x) for x in ohlc)
        if h is None or l is None or cl is None:
            return None
        date = str(ts)[:10]
        try:
            datetime.strptime(date, "%Y-%m-%d")  # must be a real calendar date
        except (TypeError, ValueError):
            return None
        try:
            v = int(float(vol)) if vol is not None and not isinstance(vol, bool) else 0
        except (TypeError, ValueError):
            v = 0
        return {"date": date, "open": round(o, 2) if o is not None else None, "high": round(h, 2),
                "low": round(l, 2), "close": round(cl, 2), "volume": max(v, 0)}

    @staticmethod
    def _parse_ohlc(raw) -> dict:
        """OHLC may arrive as a dict, or as a pseudo-JSON string like
        '{open: 149.50,high: 150.50,low: 148.50,close: 149.50}'."""
        if isinstance(raw, dict):
            return raw
        out: dict = {}
        if isinstance(raw, str):
            import re

            for k, v in re.findall(r"(open|high|low|close)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", raw):
                out[k] = float(v)
        return out

    def get_bars(self, symbol: str):
        today = datetime.now(IST).date()
        if self._bars_day != today:
            self._bars_cache.clear()
            self._bars_day = today
        if symbol in self._bars_cache:
            return self._bars_cache[symbol]
        gsym = self._groww_symbol(symbol)
        end_dt = datetime.now(IST)
        bars: list[dict] = []
        seen: set[str] = set()
        fetched = skipped = 0
        requests_used = 0
        empty_streak = 0
        stop_reason = "max_budget"
        # Adaptive fetch over the CURRENT official endpoint. 1day candles:
        # max 180 days per request, so each chunk is a 150-day window. Keep
        # fetching older chunks until at least MIN_VALID_BARS valid candles
        # are collected, Groww has no more history, or the hard budget
        # (MAX_HISTORY_CHUNKS requests) is reached — early-stopping also
        # SAVES quota for healthy symbols (1-2 requests instead of 3 fixed).
        # Auth is reused via _token_value (lock + shared cache); the 429
        # cooldowns / Retry-After / circuit breaker in _get apply per chunk.
        for chunk in range(MAX_HISTORY_CHUNKS):
            chunk_end = end_dt - timedelta(days=150 * chunk)
            chunk_start = chunk_end - timedelta(days=150)
            body = self._get(
                "/v1/historical/candles",
                {
                    "exchange": "NSE",
                    "segment": "CASH",
                    "groww_symbol": gsym,
                    "start_time": chunk_start.strftime("%Y-%m-%d 09:15:00"),
                    "end_time": chunk_end.strftime("%Y-%m-%d %H:%M:%S"),
                    "candle_interval": "1day",
                },
            )
            requests_used += 1
            rows = (body.get("payload") or {}).get("candles") or []
            fetched += len(rows)
            if not rows:
                empty_streak += 1
                if empty_streak >= 2:
                    stop_reason = "no_more_history"
                    break  # Groww has no older data — do not keep hammering
                continue
            empty_streak = 0
            for c in rows:
                # Current API candle: [ts, open, high, low, close, volume, oi?]
                # (oi null for equities). A partial/null row (e.g. the current,
                # not-yet-formed day) is SKIPPED — it must never crash the
                # request, and its missing values are never fabricated.
                bar = self._parse_candle(c)
                if bar is None:
                    skipped += 1
                    continue
                if bar["date"] in seen:
                    continue
                seen.add(bar["date"])
                bars.append(bar)
            if len(bars) >= MIN_VALID_BARS:
                stop_reason = "min_valid_reached"
                break
        self._last_bars_meta = {"symbol": symbol, "fetched": fetched,
                                "valid": len(bars), "skipped": skipped,
                                "requests": requests_used, "stop": stop_reason}
        if not bars:
            raise ProviderError(
                f"data quality failure: no valid candles for {symbol} "
                f"({fetched} fetched, {skipped} null/malformed skipped — none fabricated)"
            )
        bars = sorted(bars, key=lambda b: b["date"])[-N_BARS:]
        issues = check_bar_integrity(bars)
        if issues:
            raise ProviderError("candle integrity: " + "; ".join(issues[:3]))
        self._bars_cache[symbol] = bars
        return bars

    def get_index_quote(self, trading_symbol: str) -> dict | None:
        body = self._get(
            "/v1/live-data/quote",
            {"exchange": "NSE", "segment": "CASH", "trading_symbol": trading_symbol},
        )
        p = body.get("payload") or {}
        value, change = to_num(p.get("last_price")), to_num(p.get("day_change_perc"))
        if not value or change is None:
            return None
        return {"value": round(value, 2), "change_pct": round(change, 2)}

    def get_quote(self, symbol: str):
        body = self._get(
            "/v1/live-data/quote",
            {"exchange": "NSE", "segment": "CASH", "trading_symbol": symbol.upper()},
        )
        p = body.get("payload") or {}
        o = self._parse_ohlc(p.get("ohlc"))
        # Safe numeric coercion for EVERY field: Groww may return a value as a
        # number, a numeric string, a thousands-separated string, or a null
        # sentinel — none of which may crash the request with a raw ValueError.
        open_ = to_num(o.get("open")) or to_num(p.get("open")) or 0.0
        high_ = to_num(o.get("high")) or to_num(p.get("high")) or 0.0
        low_ = to_num(o.get("low")) or to_num(p.get("low")) or 0.0
        close_ = to_num(o.get("close")) or to_num(p.get("close")) or 0.0
        ltp = to_num(p.get("last_price"))
        if ltp is None:
            # Price genuinely missing/invalid for this symbol — classify as a
            # ProviderError (NOT a raw ValueError) with the exact bad field, so
            # the caller surfaces a precise DATA VERIFICATION FAILED message and
            # the existing safe-mode path applies. No value is fabricated.
            raise ProviderError(
                f"quote data unavailable for {symbol}: last_price missing/invalid "
                f"(got {p.get('last_price')!r})"
            )
        vol = p.get("volume")
        if vol is None:
            vol = p.get("total_quantity_traded") or p.get("day_volume")
        now = datetime.now(timezone.utc)
        now_ist = datetime.now(IST)
        session = _session_status(now_ist)
        quote = {
            "symbol": symbol,
            "ltp": round(ltp, 2),
            "open": round(open_, 2),
            "prev_close": round(close_, 2),
            "day_high": round(high_, 2),
            "day_low": round(low_, 2),
            "volume": to_vol(vol),
            "source": self.name,
            "exchange_timestamp": p.get("last_trade_time") or p.get("trade_timestamp"),
            "provider_timestamp": now.isoformat(),
            "received_at": now.isoformat(),
            "timestamp": now.isoformat(),
            "age_seconds": 0,
            "session": session,
            "quality": "OK",
            "simulated": False,
        }
        issues = check_quote_integrity(quote)
        quote["integrity_issues"] = issues
        quote["fresh"] = not issues
        if issues:
            quote["quality"] = "INTEGRITY_FAIL"
        return quote

    def health(self) -> dict:
        try:
            body = self._get("/v1/live-data/ltp", {"segment": "CASH", "exchange_symbols": "NSE_RELIANCE"})
            if not ((body.get("payload") or {}).get("NSE_RELIANCE")):
                return {"mode": "DEGRADED", "verified": False, "detail": "No LTP payload", "session": _session_status(datetime.now(IST))}
            # LIVE also requires instrument mapping validation (groww_symbol map).
            self._ensure_instruments()
            if "RELIANCE" not in self._inst_map:
                return {"mode": "DEGRADED", "verified": False, "detail": "Instrument mapping validation failed", "session": _session_status(datetime.now(IST))}
            return {"mode": "LIVE", "verified": True, "detail": "Groww connected (read-only market data)", "session": _session_status(datetime.now(IST))}
        except ProviderError as e:
            return {"mode": "FAILURE", "verified": False, "detail": f"Groww feed failure: {e}"}


# --------------------------------------------------------------------------
# Provider selection + global status (configurable, server-side only)
# --------------------------------------------------------------------------
class _SafeLiveProvider(MarketDataProvider):
    """Wraps a live provider with strict safe mode: if the live feed is
    missing/invalid/expired/forbidden (FAILURE), data falls back to the
    deterministic SIMULATED feed and kind/mode report SIMULATED, so no
    executable BUY can ever be produced and no stale/fake LIVE is shown.
    When the live feed recovers, live data flows automatically again."""

    def __init__(self, live: MarketDataProvider):
        self._live = live
        self._sim = SimulatedProvider()
        self._feed_down_until = 0.0  # short memo: feed confirmed down (avoid re-probing per symbol)

    @property
    def name(self) -> str:
        return self._live.name

    @property
    def kind(self) -> str:
        try:
            return "LIVE" if current_health().get("mode") in ("LIVE", "DEGRADED") else "SIMULATED"
        except Exception:
            return "SIMULATED"

    def _feed_is_down(self) -> bool:
        """Whole-feed health, memoized ~30s so a scan doesn't re-probe (and
        burn quota) once per failing symbol."""
        import time

        now = time.time()
        if now < self._feed_down_until:
            return True
        try:
            down = self._live.health().get("mode") == "FAILURE"
        except ProviderError:
            down = True
        if down:
            self._feed_down_until = now + 30
        return down

    def get_bars(self, symbol: str):
        try:
            return self._live.get_bars(symbol)
        except ProviderError:
            # Whole feed down -> deterministic SIMULATED fallback (app-wide DEMO,
            # RED, no executable BUY). Feed healthy but THIS symbol's data can't
            # be verified -> propagate: never silently substitute sim data into
            # a live analysis.
            if self._feed_is_down():
                return self._sim.get_bars(symbol)
            raise

    def get_quote(self, symbol: str):
        try:
            return self._live.get_quote(symbol)
        except ProviderError:
            if self._feed_is_down():
                return self._sim.get_quote(symbol)
            raise

    def get_index_quote(self, trading_symbol: str) -> dict | None:
        try:
            return self._live.get_index_quote(trading_symbol)
        except ProviderError:
            return None  # shown as unavailable; never replaced by a simulated index

    def health(self) -> dict:
        h = self._live.health()
        if h.get("mode") == "FAILURE":
            s = self._sim.health()
            s["detail"] = f"Live feed blocked ({h.get('detail')}) — SIMULATED/DEMO fallback."
            return s
        return h


def _build_provider():
    choice = os.environ.get("MARKET_PROVIDER", "auto").lower()
    # UPSTOX: DISABLED / NOT CONFIGURED — user has no Upstox account. The
    # UpstoxV3Provider class above is intentionally never selected.
    gkey = (os.environ.get("GROWW_API_KEY") or "").strip()
    gtok = (os.environ.get("GROWW_ACCESS_TOKEN") or "").strip()
    gtotp = (os.environ.get("GROWW_TOTP_SECRET") or "").strip()
    if choice in ("groww", "auto"):
        try:
            if gtok and "<" not in gtok:
                return _SafeLiveProvider(GrowwV1Provider(access_token=gtok))  # direct access token
            if gkey and "<" not in gkey and gtotp:
                return _SafeLiveProvider(GrowwV1Provider(api_key=gkey, totp_secret=gtotp))  # key + TOTP
        except Exception:
            return SimulatedProvider()
    return SimulatedProvider()


PROVIDER: MarketDataProvider = _build_provider()

_HEALTH_CACHE = {"ts": 0.0, "value": None}


def activate_user_live(api_key: str, totp_secret: str) -> None:
    """Hot-swap the live provider with freshly verified user credentials —
    post-launch connect/reconnect without any redeploy. Safe-mode wrapper is
    preserved, so a later expiry/revocation falls back to SIMULATED again."""
    global PROVIDER
    live = GrowwV1Provider(api_key=api_key, totp_secret=totp_secret)
    if isinstance(PROVIDER, _SafeLiveProvider):
        PROVIDER._live = live
    else:
        PROVIDER = _SafeLiveProvider(live)
    _HEALTH_CACHE.update(ts=0.0, value=None)  # force immediate re-check


def reset_to_env() -> None:
    """Revert the pipeline to the environment-configured provider."""
    global PROVIDER
    PROVIDER = _build_provider()
    _HEALTH_CACHE.update(ts=0.0, value=None)


def current_health(force: bool = False) -> dict:
    import time

    now = time.time()
    if not force and _HEALTH_CACHE["value"] and now - _HEALTH_CACHE["ts"] < 30:
        return _HEALTH_CACHE["value"]
    h = PROVIDER.health()
    h["provider"] = PROVIDER.name
    # Publish BEFORE resolving kind: _SafeLiveProvider.kind re-enters
    # current_health(); without a fresh cache value that re-entry recurses.
    _HEALTH_CACHE.update(ts=now, value=h)
    h["kind"] = PROVIDER.kind
    h["checked_at"] = datetime.now(timezone.utc).isoformat()
    _HEALTH_CACHE.update(ts=now, value=h)
    return h


def current_mode() -> str:
    """LIVE | DEGRADED | FAILURE | SIMULATED."""
    if PROVIDER.kind == "SIMULATED":
        return "SIMULATED"
    return current_health().get("mode", "FAILURE")


def executable_allowed() -> bool:
    """Executable BUY is permitted ONLY on a verified live feed."""
    return current_mode() == "LIVE"


def status_payload() -> dict:
    h = current_health()
    mode = current_mode()
    labels = {
        "LIVE": "LIVE — VERIFIED",
        "DEGRADED": "LIVE — DEGRADED",
        "FAILURE": "DATA FEED FAILURE",
        "SIMULATED": "SIMULATED / DEMO",
    }
    return {
        "provider": PROVIDER.name,
        "kind": PROVIDER.kind,
        "mode": mode,
        "label": labels.get(mode, mode),
        "verified": mode == "LIVE",
        "executable_allowed": mode == "LIVE",
        "simulated": PROVIDER.kind == "SIMULATED",
        "detail": h.get("detail"),
        "session": h.get("session"),
        "checked_at": h.get("checked_at"),
        "note": None if PROVIDER.kind == "LIVE" else "SIMULATED / DEMO DATA — LIVE DATA REQUIRED, NO EXECUTABLE SETUP.",
    }
