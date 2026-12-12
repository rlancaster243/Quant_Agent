"""
Walk-forward evaluation for QuantAgent decisions.

Timing
    The decider sees only bars with index <= t. Nothing after t is in the
    window. Steps are `horizon` bars apart, so the positions do not overlap.

    execution="close" is the walk_forward default, and it is what the original
    forward-return and long-equals-buy-and-hold checks measure:
        decide on bars through t, enter at Close[t], exit at Close[t+horizon].
        The scheduled forward return is Close[t+horizon] / Close[t] - 1.
        The entry bar's high and low printed before that close, so they are
        not a post-trade path. Stop and target checks start at bar t+1 and
        run through bar t+horizon, which is included.

    execution="next_open" is the CLI default:
        decide on bars through t, enter at Open[t+1], exit at Close[t+horizon]
        unless a stop or target fills first. No look-ahead: Open[t+1] is not
        in the decision window. The entry bar is part of the holding path,
        starting at its open.

Stops and targets
    Off unless use_stops / --stops is set. Suggestions are absolute prices.
    A missing, non-finite, or non-positive suggestion is "no level". A level
    is armed only on the correct side of the entry price (long: stop < entry
    < target; short: target < entry < stop). On each checked bar, including
    the next_open entry bar: a gap through the stop fills at that bar's open
    (worse than the stop). A gap through the target fills at the target
    limit before that bar's low or high can reach the stop. If the bar's
    range touches both stop and target, fill the stop; otherwise fill the
    level that was touched. If neither is
    touched, exit at the scheduled close. ATR, when a decision method declares
    an `atr` parameter, is in price units. Volatility, when a decision method
    declares `volatility`, is the per-bar close-return standard deviation as a
    decimal, not a percent.

Costs
    fee_bps and slippage_bps are each charged on entry and on exit, as
    bps/10000 of entry notional, and subtracted from the signed price return.
    Shorts also pay borrow_bps per bar held. Bars held are
    exit_index - entry_index, which is 0 when a fill happens on the entry
    bar. Longs pay no borrow. HOLD and failed steps pay nothing. Every trade
    row records gross_return, fee_cost, slippage_cost, borrow_cost, and
    strategy_return = gross_return - fee_cost - slippage_cost - borrow_cost.

Benchmark and drawdown
    Buy-and-hold runs from the first eligible entry price to the last eligible
    scheduled exit close. Close-to-close entry is Close[first t], so an
    always-long book of non-overlapping forward returns matches that span.
    Next-open entry is Open[first t+1], so a gap between an exit close and the
    next entry open stays in the benchmark. Max drawdown uses equity that
    starts at 1.0 before the first tradable return.

Failed steps
    String deciders return LONG, SHORT, or HOLD. A mapping decider may return
    decision, stop_loss_suggestion, take_profit_suggestion, and status. Only
    status "ok" (or a string decision, which is "ok") is tradable. status
    "api_error" or "parse_error", and any exception, is recorded on the row
    and left out of hit rate, coverage, Sharpe, and the equity curve. It is
    not a HOLD signal. Those results are never written to the LLM disk cache.
    The current DecisionAgent reports those failures as HOLD plus key_factors
    API_ERROR or PARSING_ERROR; the adapter maps that shape onto the statuses
    above.

Deciders
    consensus    IndicatorAgent and TrendAgent must agree. The indicator call
                 is the legacy contrarian analyze(window), with no regime.
    trend        TrendAgent direction only: Bullish -> LONG, Bearish -> SHORT,
                 any other direction -> HOLD.
    regime       Trend direction selects the indicator regime when
                 IndicatorAgent.analyze explicitly accepts `regime`
                 (Bullish -> uptrend, Bearish -> downtrend, otherwise range).
                 If that parameter is absent, or the call raises TypeError,
                 the fallback is the trend direction itself. The legacy
                 contrarian forecast is not used, because that is the
                 disagreement the regime is meant to avoid.
    llm          DecisionAgent, with no chart rendering. PatternAgent.analyze
                 is called with render_chart=False when that parameter exists.
                 If the keyword is missing or rejected, the private pattern
                 helpers already used by this decider run instead.
                 current_price, interval, and horizon are forwarded when the
                 decision signature accepts them (including via **kwargs).
                 The disk cache key is the hash of model, temperature, max
                 tokens, prompt version, symbol, interval, horizon, and the
                 visible window's endpoints and exact close values.
    always_long, random
                 Naive baselines.

Usage:
    python -m evaluation.backtest --symbols AAPL MSFT SPY --period 5y --horizon 5
    python -m evaluation.backtest --symbols AAPL --deciders consensus trend regime --execution close
    python -m evaluation.backtest --symbols AAPL --deciders llm --max-steps 40
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.indicator_agent import IndicatorAgent  # noqa: E402
from agents.trend_agent import TrendAgent  # noqa: E402

DecisionValue = Union[str, Mapping[str, Any]]
Decider = Callable[[pd.DataFrame], DecisionValue]
DIRECTION = {"LONG": 1, "SHORT": -1, "HOLD": 0}
FAILED_STATUSES = {"api_error", "parse_error", "exception"}
PROMPT_VERSION = "1"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_TOKENS = 1000
# Same default the on-branch DecisionAgent uses. Kept here so the cache key
# does not import the groq client.
DEFAULT_LLM_MODEL = "moonshotai/kimi-k2-instruct-0905"
_CONTEXT_KWARGS = ("current_price", "interval", "horizon")

TRADE_COLUMNS = [
    "date",
    "entry_date",
    "exit_date",
    "decision",
    "status",
    "entry_price",
    "exit_price",
    "scheduled_exit_price",
    "exit_reason",
    "forward_return",
    "gross_return",
    "fee_cost",
    "slippage_cost",
    "borrow_cost",
    "strategy_return",
    "stop_loss",
    "take_profit",
    "holding_bars",
    "error",
]


# --------------------------------------------------------------------------- deciders
def direction_to_regime(direction: str) -> str:
    """Map TrendAgent direction onto the indicator regime names."""
    if direction == "Bullish":
        return "uptrend"
    if direction == "Bearish":
        return "downtrend"
    return "range"


def forecast_to_decision(forecast: str) -> str:
    if forecast == "Bullish":
        return "LONG"
    if forecast == "Bearish":
        return "SHORT"
    return "HOLD"


def _explicit_parameter_names(fn: Any) -> Optional[set]:
    """Explicit parameter names, or None when the signature cannot be inspected.

    A bound method's signature does not include self. **kwargs is not an
    explicit name: a future `regime` or `render_chart` parameter has to be
    declared, not merely absorbed.
    """
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    names = set()
    for name, param in signature.parameters.items():
        if name == "self":
            continue
        if param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            names.add(name)
    return names


def _has_var_keyword(fn: Any) -> bool:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(
        param.kind is inspect.Parameter.VAR_KEYWORD
        for param in signature.parameters.values()
    )


def call_indicator(indicator: Any, window: pd.DataFrame, regime: Optional[str] = None) -> Mapping[str, Any]:
    """Call IndicatorAgent.analyze, passing regime only when it is declared.

    Fallback, used when `regime` is not an explicit parameter or the call
    raises TypeError: legacy analyze(window). The regime name is not applied.
    """
    fn = indicator.analyze
    if regime is None:
        return fn(window)
    names = _explicit_parameter_names(fn)
    if names is None:
        try:
            return fn(window, regime=regime)
        except TypeError:
            return fn(window)
    if "regime" not in names:
        return fn(window)
    try:
        return fn(window, regime=regime)
    except TypeError:
        return fn(window)


def call_pattern(pattern: Any, window: pd.DataFrame, symbol: str) -> Dict[str, Any]:
    """Pattern analysis without rendering a chart.

    Uses PatternAgent.analyze(..., render_chart=False) when that parameter is
    declared. If the keyword is absent or the call raises TypeError, uses the
    private helpers the llm decider already used on this branch.
    """
    fn = pattern.analyze
    names = _explicit_parameter_names(fn)
    if names is None or "render_chart" in names:
        try:
            return fn(window, symbol=symbol, render_chart=False)
        except TypeError:
            pass
    patterns = dict(pattern._analyze_patterns(window))
    support = pattern._calculate_support_resistance(window)
    patterns["support_resistance"] = support
    return {
        "pattern_description": pattern._generate_pattern_description(window, patterns, support),
        "visual_summary": pattern._get_visual_summary(window, patterns),
        "support_resistance": support,
        "patterns": patterns,
    }


def _filter_call_kwargs(fn: Any, candidates: Mapping[str, Any]) -> Dict[str, Any]:
    names = _explicit_parameter_names(fn)
    if names is None:
        return dict(candidates)
    allow_context = _has_var_keyword(fn)
    selected = {}
    for key, value in candidates.items():
        if key in names or (allow_context and key in _CONTEXT_KWARGS):
            selected[key] = value
    return selected


def call_decision(
    agent: Any,
    indicator_analysis: Mapping[str, Any],
    pattern_analysis: Mapping[str, Any],
    trend_analysis: Mapping[str, Any],
    *,
    symbol: str,
    current_price: float,
    interval: str,
    horizon: int,
    atr: float,
    volatility: float,
) -> Any:
    """Call DecisionAgent.analyze, forwarding prices only when accepted.

    current_price, interval, and horizon are passed when they are explicit
    parameters or the method accepts **kwargs. atr (price units) and
    volatility (decimal per bar) are passed only when those names are
    explicit parameters.
    """
    fn = agent.analyze
    kwargs = _filter_call_kwargs(
        fn,
        {
            "current_price": current_price,
            "interval": interval,
            "horizon": horizon,
            "atr": atr,
            "volatility": volatility,
        },
    )
    inspected = _explicit_parameter_names(fn) is not None
    try:
        return fn(
            indicator_analysis,
            pattern_analysis,
            trend_analysis,
            symbol=symbol,
            **kwargs,
        )
    except TypeError:
        if inspected or not kwargs:
            raise
        return fn(indicator_analysis, pattern_analysis, trend_analysis, symbol=symbol)


def average_true_range(data: pd.DataFrame, window: int = 14) -> float:
    """Simple average of the last `window` true ranges, in price units."""
    high = data["High"].to_numpy(dtype=float)
    low = data["Low"].to_numpy(dtype=float)
    close = data["Close"].to_numpy(dtype=float)
    if len(close) == 0:
        return 0.0
    previous = np.roll(close, 1)
    previous[0] = close[0]
    true_range = np.maximum(
        high - low,
        np.maximum(np.abs(high - previous), np.abs(low - previous)),
    )
    if len(true_range) >= window:
        return float(np.mean(true_range[-window:]))
    return float(np.mean(true_range))


def bar_volatility(data: pd.DataFrame) -> float:
    """Sample standard deviation of close-to-close returns, as a decimal per bar."""
    close = data["Close"].to_numpy(dtype=float)
    if len(close) < 3:
        return 0.0
    returns = np.diff(close) / close[:-1]
    returns = returns[np.isfinite(returns)]
    if len(returns) < 2:
        return 0.0
    return float(np.std(returns, ddof=1))


def consensus_decider() -> Decider:
    indicator, trend = IndicatorAgent(), TrendAgent()

    def decide(window: pd.DataFrame) -> str:
        forecast = indicator.analyze(window)["forecast"]
        direction = trend.analyze(window)["direction"]
        if forecast == direction == "Bullish":
            return "LONG"
        if forecast == direction == "Bearish":
            return "SHORT"
        return "HOLD"

    return decide


def trend_decider() -> Decider:
    """LONG/SHORT/HOLD from TrendAgent direction alone."""
    trend = TrendAgent()

    def decide(window: pd.DataFrame) -> str:
        direction = str(trend.analyze(window).get("direction", ""))
        return forecast_to_decision(direction)

    return decide


def regime_decider() -> Decider:
    """Indicator forecast under the trend regime, with a trend-only fallback.

    When IndicatorAgent.analyze does not declare `regime`, the contrarian
    oscillator vote is not consulted. The decision follows the trend.
    """
    indicator, trend = IndicatorAgent(), TrendAgent()
    regime_supported = "regime" in (_explicit_parameter_names(indicator.analyze) or set())

    def decide(window: pd.DataFrame) -> str:
        direction = str(trend.analyze(window).get("direction", ""))
        if not regime_supported:
            return forecast_to_decision(direction)
        try:
            analysis = indicator.analyze(window, regime=direction_to_regime(direction))
        except TypeError:
            return forecast_to_decision(direction)
        return forecast_to_decision(str(analysis.get("forecast", "")))

    return decide


def always_long_decider() -> Decider:
    return lambda window: "LONG"


def random_decider(seed: int = 0) -> Decider:
    rng = np.random.default_rng(seed)
    return lambda window: str(rng.choice(["LONG", "SHORT"]))


def _optional_price(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(price) or price <= 0:
        return None
    return price


def _infer_status(raw: Mapping[str, Any]) -> str:
    """Map the on-branch DecisionAgent error shape onto failed statuses.

    That agent returns decision HOLD with key_factors API_ERROR or
    PARSING_ERROR. Those are not HOLD signals.
    """
    factors = raw.get("key_factors") or []
    if not isinstance(factors, list):
        factors = [factors]
    labels = {str(factor).strip().upper() for factor in factors}
    justification = str(raw.get("justification") or "")
    if "API_ERROR" in labels or justification.startswith("LLM API error"):
        return "api_error"
    if "PARSING_ERROR" in labels or justification.startswith("Failed to parse"):
        return "parse_error"
    return "ok"


def normalize_decision(raw: DecisionValue) -> Dict[str, Any]:
    """Normalize a string or mapping decider result.

    status "ok" is tradable. api_error, parse_error, and exception are not
    rewritten into HOLD.
    """
    if isinstance(raw, str):
        decision = raw.strip().upper()
        if decision not in DIRECTION:
            decision = "HOLD"
        return {
            "decision": decision,
            "stop_loss_suggestion": None,
            "take_profit_suggestion": None,
            "status": "ok",
            "error": "",
        }
    if not isinstance(raw, Mapping):
        return {
            "decision": "",
            "stop_loss_suggestion": None,
            "take_profit_suggestion": None,
            "status": "exception",
            "error": f"decider returned {type(raw).__name__}",
        }

    status_raw = raw.get("status")
    if status_raw is None or str(status_raw).strip() == "":
        status = _infer_status(raw)
    else:
        status = str(status_raw).strip().lower()

    decision_raw = raw.get("decision")
    decision = "" if decision_raw is None else str(decision_raw).strip().upper()
    if status == "ok":
        if decision not in DIRECTION:
            decision = "HOLD"
    elif decision not in DIRECTION:
        decision = ""

    error = str(raw.get("error") or "")
    if status != "ok" and not error:
        error = str(raw.get("justification") or "")
    return {
        "decision": decision,
        "stop_loss_suggestion": _optional_price(raw.get("stop_loss_suggestion")),
        "take_profit_suggestion": _optional_price(raw.get("take_profit_suggestion")),
        "status": status,
        "error": error,
    }


def _endpoint_token(value: Any) -> str:
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        return isoformat()
    return str(value)


def window_cache_parts(window: pd.DataFrame) -> Tuple[str, str, List[str]]:
    """Visible-window endpoints and exact close values (float repr, not a rounded price)."""
    if len(window) == 0:
        raise ValueError("window is empty")
    start = _endpoint_token(window.index[0])
    end = _endpoint_token(window.index[-1])
    closes = [repr(float(price)) for price in window["Close"].tolist()]
    return start, end, closes


def llm_cache_payload(
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    prompt_version: str,
    symbol: str,
    interval: str,
    horizon: int,
    window_start: str,
    window_end: str,
    closes: List[str],
) -> Dict[str, Any]:
    return {
        "model": model,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "prompt_version": prompt_version,
        "symbol": symbol,
        "interval": interval,
        "horizon": int(horizon),
        "window_start": window_start,
        "window_end": window_end,
        "closes": list(closes),
    }


def llm_cache_key(**payload_fields: Any) -> str:
    payload = llm_cache_payload(**payload_fields)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _cache_path(cache_dir: str, key: str) -> str:
    if len(key) != 64 or any(char not in "0123456789abcdef" for char in key):
        raise ValueError("cache key must be a sha256 hex digest")
    return os.path.join(cache_dir, f"{key}.json")


def store_llm_cache(cache_dir: str, key: str, result: Mapping[str, Any]) -> bool:
    """Persist an ok decision. api_error, parse_error, and exception are not stored."""
    if str(result.get("status", "")) != "ok":
        return False
    os.makedirs(cache_dir, exist_ok=True)
    path = _cache_path(cache_dir, key)
    body = {
        "result": {
            "decision": result.get("decision"),
            "stop_loss_suggestion": result.get("stop_loss_suggestion"),
            "take_profit_suggestion": result.get("take_profit_suggestion"),
            "status": "ok",
            "error": "",
        }
    }
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(body, handle)
    os.replace(temporary, path)
    return True


def load_llm_cache(cache_dir: str, key: str) -> Optional[Dict[str, Any]]:
    path = _cache_path(cache_dir, key)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        result = payload["result"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return None
    if not isinstance(result, dict) or result.get("status") != "ok":
        return None
    normalized = normalize_decision(result)
    if normalized["status"] != "ok":
        return None
    return normalized


def resolve_cached_decision(
    cache_dir: Optional[str],
    key: str,
    producer: Callable[[], Any],
) -> Dict[str, Any]:
    """Return a cached ok decision, or call producer and cache only status ok."""
    if cache_dir:
        cached = load_llm_cache(cache_dir, key)
        if cached is not None:
            return cached
    try:
        raw = producer()
    except Exception as exc:
        return {
            "decision": "",
            "stop_loss_suggestion": None,
            "take_profit_suggestion": None,
            "status": "exception",
            "error": type(exc).__name__,
        }
    result = normalize_decision(raw)
    if cache_dir:
        store_llm_cache(cache_dir, key, result)
    return result


def decision_client_kwargs(init: Any, *, model: str, temperature: float, max_tokens: int) -> Dict[str, Any]:
    """Forward sampling settings only when the constructor declares them."""
    kwargs: Dict[str, Any] = {"model": model}
    names = _explicit_parameter_names(init) or set()
    if "temperature" in names:
        kwargs["temperature"] = temperature
    if "max_tokens" in names:
        kwargs["max_tokens"] = max_tokens
    return kwargs


def llm_decider(
    symbol: str,
    model: Optional[str] = None,
    interval: str = "1d",
    horizon: int = 5,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    cache_dir: Optional[str] = None,
    prompt_version: str = PROMPT_VERSION,
) -> Decider:
    """Full pipeline including DecisionAgent. Pattern analysis does not render charts.

    The disk cache key covers model, temperature, max tokens, prompt version,
    symbol, interval, horizon, and the exact visible window. api_error,
    parse_error, and exceptions are not cached. Tests should pass a fake
    decider to walk_forward instead of constructing this one.
    """
    # Lazy: DecisionAgent imports the groq client, which the other deciders do not need.
    from agents.decision_agent import DecisionAgent
    from agents.pattern_agent import PatternAgent

    resolved_model = model or DEFAULT_LLM_MODEL
    indicator, trend, pattern = IndicatorAgent(), TrendAgent(), PatternAgent()
    decision_agent = DecisionAgent(
        **decision_client_kwargs(
            DecisionAgent.__init__,
            model=resolved_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    )

    def decide(window: pd.DataFrame) -> Dict[str, Any]:
        window_start, window_end, closes = window_cache_parts(window)
        key = llm_cache_key(
            model=resolved_model,
            temperature=temperature,
            max_tokens=max_tokens,
            prompt_version=prompt_version,
            symbol=symbol,
            interval=interval,
            horizon=horizon,
            window_start=window_start,
            window_end=window_end,
            closes=closes,
        )

        def producer() -> Any:
            return call_decision(
                decision_agent,
                indicator.analyze(window),
                call_pattern(pattern, window, symbol),
                trend.analyze(window),
                symbol=symbol,
                current_price=float(window["Close"].iloc[-1]),
                interval=interval,
                horizon=horizon,
                atr=average_true_range(window),
                volatility=bar_volatility(window),
            )

        return resolve_cached_decision(cache_dir, key, producer)

    return decide


def build_decider(
    name: str,
    symbol: str,
    seed: int,
    model: Optional[str] = None,
    interval: str = "1d",
    horizon: int = 5,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    cache_dir: Optional[str] = None,
    prompt_version: str = PROMPT_VERSION,
) -> Decider:
    if name == "consensus":
        return consensus_decider()
    if name == "trend":
        return trend_decider()
    if name == "regime":
        return regime_decider()
    if name == "always_long":
        return always_long_decider()
    if name == "random":
        return random_decider(seed)
    if name == "llm":
        return llm_decider(
            symbol,
            model=model,
            interval=interval,
            horizon=horizon,
            temperature=temperature,
            max_tokens=max_tokens,
            cache_dir=cache_dir,
            prompt_version=prompt_version,
        )
    raise ValueError(f"Unknown decider: {name}")


# --------------------------------------------------------------------------- execution
def armed_levels(
    direction: int,
    entry: float,
    stop: Optional[float],
    target: Optional[float],
    use_stops: bool,
) -> Tuple[Optional[float], Optional[float]]:
    """Absolute stop and target on the correct side of entry, or (None, None)."""
    if not use_stops or direction == 0:
        return None, None
    stop_price = None
    target_price = None
    if stop is not None and math.isfinite(stop):
        if direction == 1 and stop < entry:
            stop_price = float(stop)
        elif direction == -1 and stop > entry:
            stop_price = float(stop)
    if target is not None and math.isfinite(target):
        if direction == 1 and target > entry:
            target_price = float(target)
        elif direction == -1 and target < entry:
            target_price = float(target)
    return stop_price, target_price


def _bar_fill(
    direction: int,
    open_price: float,
    high: float,
    low: float,
    stop: Optional[float],
    target: Optional[float],
) -> Optional[Tuple[float, str]]:
    """Stop gap, then target gap, then a stop if both levels are touched.

    A gap through the target fills at the target (the limit), not at the
    better open. A gap through the stop fills at the open because that price
    is worse than the stop.
    """
    if not (math.isfinite(open_price) and math.isfinite(high) and math.isfinite(low)):
        return None
    if stop is not None:
        if direction == 1 and open_price <= stop:
            return open_price, "stop_gap"
        if direction == -1 and open_price >= stop:
            return open_price, "stop_gap"
    # The open already traded through the target, so the later low or high of
    # this same bar cannot turn a filled limit into a stop.
    if target is not None:
        if direction == 1 and open_price >= target:
            return target, "target_gap"
        if direction == -1 and open_price <= target:
            return target, "target_gap"
    stop_hit = False
    target_hit = False
    if stop is not None:
        if direction == 1 and low <= stop:
            stop_hit = True
        elif direction == -1 and high >= stop:
            stop_hit = True
    if target is not None:
        if direction == 1 and high >= target:
            target_hit = True
        elif direction == -1 and low <= target:
            target_hit = True
    if stop_hit and target_hit:
        return stop, "stop"
    if stop_hit:
        return stop, "stop"
    if target_hit:
        return target, "target"
    return None


def resolve_exit(
    *,
    execution: str,
    direction: int,
    entry_loc: int,
    exit_loc: int,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    stop: Optional[float],
    target: Optional[float],
    use_stops: bool,
    entry_price: float,
) -> Tuple[float, int, str]:
    """Return (exit_price, exit_location, reason) for one position."""
    scheduled = float(close[exit_loc])
    if direction == 0:
        return scheduled, exit_loc, "flat"
    stop_price, target_price = armed_levels(direction, entry_price, stop, target, use_stops)
    if stop_price is None and target_price is None:
        return scheduled, exit_loc, "horizon"
    # Close fills at the bar close, so bar `entry_loc` is not scanned: its
    # high and low are already in the decision window. Next-open exists from
    # the entry bar's open, so that bar is scanned.
    start = entry_loc if execution == "next_open" else entry_loc + 1
    for loc in range(start, exit_loc + 1):
        fill = _bar_fill(direction, float(open_[loc]), float(high[loc]), float(low[loc]), stop_price, target_price)
        if fill is not None:
            price, reason = fill
            return float(price), loc, reason
    return scheduled, exit_loc, "horizon"


def trade_costs(
    direction: int,
    holding_bars: int,
    fee_bps: float,
    slippage_bps: float,
    borrow_bps: float,
) -> Tuple[float, float, float]:
    """Return (fee_cost, slippage_cost, borrow_cost) as fractions of entry notional."""
    if direction == 0:
        return 0.0, 0.0, 0.0
    fee_cost = 2.0 * float(fee_bps) / 10_000.0
    slippage_cost = 2.0 * float(slippage_bps) / 10_000.0
    borrow_cost = 0.0
    if direction < 0:
        borrow_cost = max(int(holding_bars), 0) * float(borrow_bps) / 10_000.0
    return fee_cost, slippage_cost, borrow_cost


# --------------------------------------------------------------------------- engine
@dataclass
class BacktestResult:
    decider: str
    symbol: str
    steps: int
    trades: int
    failed: int
    coverage: float
    hit_rate: Optional[float]
    hit_rate_p_value: Optional[float]
    mean_trade_return: Optional[float]
    strategy_total_return: float
    buy_hold_total_return: float
    excess_vs_buy_hold: float
    sharpe_annualized: Optional[float]
    max_drawdown: float


def walk_forward(
    data: pd.DataFrame,
    decide: Decider,
    horizon: int = 5,
    warmup: int = 60,
    max_steps: Optional[int] = None,
    execution: str = "close",
    use_stops: bool = False,
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
    borrow_bps: float = 0.0,
) -> pd.DataFrame:
    """One row per evaluation point.

    `execution` defaults to close-to-close. The CLI passes next_open instead.
    See the module docstring for fills, stops, costs, and failed steps.
    """
    if horizon < 1 or warmup < 30:
        raise ValueError("horizon must be >= 1 and warmup >= 30 (indicators need history)")
    if execution not in ("close", "next_open"):
        raise ValueError("execution must be 'close' or 'next_open'")
    if fee_bps < 0 or slippage_bps < 0 or borrow_bps < 0:
        raise ValueError("fee_bps, slippage_bps, and borrow_bps must be >= 0")
    missing = [name for name in ("Open", "High", "Low", "Close") if name not in data.columns]
    if missing:
        raise ValueError(f"data missing columns: {missing}")

    open_ = data["Open"].to_numpy(dtype=float)
    high = data["High"].to_numpy(dtype=float)
    low = data["Low"].to_numpy(dtype=float)
    close = data["Close"].to_numpy(dtype=float)
    rows: List[Dict[str, Any]] = []
    for t in range(warmup, len(data) - horizon, horizon):
        if max_steps is not None and len(rows) >= max_steps:
            break
        window = data.iloc[: t + 1]  # bars 0..t inclusive, nothing after t
        try:
            raw = decide(window)
        except Exception as exc:
            raw = {
                "decision": "",
                "status": "exception",
                "error": type(exc).__name__,
            }
        decision = normalize_decision(raw)
        if execution == "close":
            entry_loc = t
            entry_price = float(close[t])
        else:
            entry_loc = t + 1
            entry_price = float(open_[entry_loc])
        exit_loc = t + horizon
        scheduled_exit = float(close[exit_loc])
        if entry_price <= 0 or not math.isfinite(entry_price) or not math.isfinite(scheduled_exit):
            raise ValueError("entry and scheduled exit prices must be finite and entry must be positive")
        forward_return = scheduled_exit / entry_price - 1.0
        status = decision["status"]
        tradable = status == "ok"
        side = DIRECTION.get(decision["decision"], 0) if tradable else 0

        if not tradable:
            exit_price = scheduled_exit
            actual_exit = exit_loc
            reason = "failed"
            gross = np.nan
            fee_cost = slippage_cost = borrow_cost = 0.0
            strategy_return = np.nan
            holding_bars = 0
            armed_stop = armed_target = None
        else:
            armed_stop, armed_target = armed_levels(
                side,
                entry_price,
                decision["stop_loss_suggestion"],
                decision["take_profit_suggestion"],
                use_stops,
            )
            exit_price, actual_exit, reason = resolve_exit(
                execution=execution,
                direction=side,
                entry_loc=entry_loc,
                exit_loc=exit_loc,
                open_=open_,
                high=high,
                low=low,
                close=close,
                stop=decision["stop_loss_suggestion"],
                target=decision["take_profit_suggestion"],
                use_stops=use_stops,
                entry_price=entry_price,
            )
            holding_bars = 0 if side == 0 else int(actual_exit - entry_loc)
            if side == 0:
                gross = 0.0
            else:
                gross = side * (exit_price / entry_price - 1.0)
            fee_cost, slippage_cost, borrow_cost = trade_costs(
                side, holding_bars, fee_bps, slippage_bps, borrow_bps
            )
            strategy_return = gross - fee_cost - slippage_cost - borrow_cost

        rows.append({
            "date": data.index[t],
            "entry_date": data.index[entry_loc],
            "exit_date": data.index[actual_exit],
            "decision": decision["decision"],
            "status": status,
            "entry_price": entry_price,
            "exit_price": float(exit_price),
            "scheduled_exit_price": scheduled_exit,
            "exit_reason": reason,
            "forward_return": float(forward_return),
            "gross_return": gross,
            "fee_cost": float(fee_cost),
            "slippage_cost": float(slippage_cost),
            "borrow_cost": float(borrow_cost),
            "strategy_return": strategy_return,
            "stop_loss": np.nan if armed_stop is None else armed_stop,
            "take_profit": np.nan if armed_target is None else armed_target,
            "holding_bars": int(holding_bars),
            "error": decision["error"],
        })
    return pd.DataFrame(rows, columns=TRADE_COLUMNS)


def summarize(
    trades: pd.DataFrame,
    decider: str,
    symbol: str,
    horizon: int,
    bars_per_year: int = 252,
) -> BacktestResult:
    """Score tradable rows. Failed statuses are not HOLD and are not in coverage.

    Buy-and-hold is last scheduled exit / first entry price - 1, which lines
    up with compounded close-to-close forward returns and, for next_open, with
    the first entry open through the last scheduled exit close. Drawdown is
    taken on equity that starts at 1.0.
    """
    if trades.empty:
        raise ValueError("No evaluation points: series too short for warmup + horizon")
    ok = trades.loc[trades["status"].astype(str).eq("ok")]
    failed = int(len(trades) - len(ok))
    active = ok.loc[ok["decision"].astype(str).ne("HOLD")]
    n_active = len(active)
    n_ok = len(ok)
    hits = int((active["strategy_return"] > 0).sum()) if n_active else 0
    hit_rate = hits / n_active if n_active else None
    p_value = float(stats.binomtest(hits, n_active, 0.5).pvalue) if n_active else None

    if n_ok:
        returns = ok["strategy_return"].to_numpy(dtype=float)
        growth = np.cumprod(1.0 + returns)
        equity = np.concatenate((np.array([1.0]), growth))
        peak = np.maximum.accumulate(equity)
        drawdown = float(np.min(equity / peak - 1.0))
        strat_total = float(growth[-1] - 1.0)
        sharpe = None
        deviation = float(ok["strategy_return"].std(ddof=1)) if n_ok > 1 else 0.0
        if deviation > 0:
            sharpe = float(ok["strategy_return"].mean() / deviation * math.sqrt(bars_per_year / horizon))
    else:
        drawdown = 0.0
        strat_total = 0.0
        sharpe = None

    entry0 = float(trades["entry_price"].iloc[0])
    last_exit = float(trades["scheduled_exit_price"].iloc[-1])
    buy_hold = last_exit / entry0 - 1.0

    return BacktestResult(
        decider=decider,
        symbol=symbol,
        steps=len(trades),
        trades=n_active,
        failed=failed,
        coverage=(n_active / n_ok) if n_ok else 0.0,
        hit_rate=hit_rate,
        hit_rate_p_value=p_value,
        mean_trade_return=float(active["strategy_return"].mean()) if n_active else None,
        strategy_total_return=strat_total,
        buy_hold_total_return=float(buy_hold),
        excess_vs_buy_hold=strat_total - float(buy_hold),
        sharpe_annualized=sharpe,
        max_drawdown=drawdown,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbols", nargs="+", default=["AAPL", "MSFT", "SPY"])
    parser.add_argument("--period", default="5y")
    parser.add_argument("--interval", default="1d", help="bar size passed to the data fetch and the LLM cache key")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--max-steps", type=int, default=None, help="cap steps (use with llm to bound API cost)")
    parser.add_argument(
        "--deciders",
        nargs="+",
        default=["consensus", "always_long", "random"],
        help="consensus, trend, regime, llm, always_long, random",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--execution",
        choices=("close", "next_open"),
        default="next_open",
        help=(
            "next_open (default): decide on bars through t, enter at Open[t+1], "
            "exit at Close[t+horizon]. close: enter at Close[t] and exit at "
            "Close[t+horizon]. The decision window never includes a bar after t."
        ),
    )
    parser.add_argument(
        "--stops",
        action="store_true",
        help="apply absolute stop_loss_suggestion and take_profit_suggestion, including on the next_open entry bar",
    )
    parser.add_argument("--fee-bps", type=float, default=0.0, help="fee in bps charged on entry and on exit")
    parser.add_argument("--slippage-bps", type=float, default=0.0, help="slippage in bps charged on entry and on exit")
    parser.add_argument(
        "--borrow-bps",
        type=float,
        default=0.0,
        help="short borrow in bps per bar held (exit index minus entry index); longs pay 0",
    )
    parser.add_argument("--model", default=None, help="Groq model name for the llm decider")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--cache-dir", default="evaluation/llm_cache", help="LLM decision cache; errors are not stored")
    parser.add_argument("--out", default="evaluation/results")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    from utils.data_fetcher import DataFetcher
    fetcher = DataFetcher(cache_enabled=False)
    os.makedirs(args.out, exist_ok=True)

    results: List[Dict] = []
    for symbol in args.symbols:
        data = fetcher.fetch_data(symbol, args.period, args.interval)
        if data is None or len(data) < args.warmup + args.horizon + 1:
            print(f"[skip] {symbol}: insufficient data")
            continue
        for name in args.deciders:
            trades = walk_forward(
                data,
                build_decider(
                    name,
                    symbol,
                    args.seed,
                    model=args.model,
                    interval=args.interval,
                    horizon=args.horizon,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    cache_dir=args.cache_dir,
                ),
                horizon=args.horizon,
                warmup=args.warmup,
                max_steps=args.max_steps,
                execution=args.execution,
                use_stops=args.stops,
                fee_bps=args.fee_bps,
                slippage_bps=args.slippage_bps,
                borrow_bps=args.borrow_bps,
            )
            res = summarize(trades, name, symbol, args.horizon)
            results.append(asdict(res))
            trades.to_csv(os.path.join(args.out, f"trades_{symbol}_{name}.csv"), index=False)
            hr = f"{res.hit_rate:.3f} (p={res.hit_rate_p_value:.3f})" if res.hit_rate is not None else "n/a"
            print(
                f"{symbol:6s} {name:12s} trades={res.trades:4d} failed={res.failed:3d} hit={hr:20s} "
                f"strat={res.strategy_total_return:+.3f} buy&hold={res.buy_hold_total_return:+.3f}"
            )

    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump({"config": vars(args), "results": results}, handle, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
