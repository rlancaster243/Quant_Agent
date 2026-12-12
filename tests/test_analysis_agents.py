import os

import numpy as np
import pandas as pd
import pytest

from agents.indicator_agent import IndicatorAgent
from agents.pattern_agent import PatternAgent
from agents.trend_agent import TrendAgent

SIGNALS = {"Bullish", "Bearish", "Neutral"}


def test_indicator_agent_output_contract(ohlcv):
    result = IndicatorAgent().analyze(ohlcv)
    assert {"indicators", "signals", "summary", "forecast", "evidence", "trigger"} <= result.keys()
    assert result["forecast"] in SIGNALS
    assert 0 <= result["indicators"]["rsi"] <= 100
    assert "\\n" not in result["summary"], "summary must contain real newlines, not escaped ones"


@pytest.mark.parametrize("agent", [IndicatorAgent(), TrendAgent()])
def test_agents_reject_missing_columns(agent, ohlcv):
    with pytest.raises(ValueError):
        agent.analyze(ohlcv.drop(columns=["Volume"]))


def test_trend_agent_detects_up_and_down_trends(uptrend, downtrend):
    agent = TrendAgent()
    up, down = agent.analyze(uptrend), agent.analyze(downtrend)
    assert up["direction"] == "Bullish"
    assert down["direction"] == "Bearish"
    assert 0.0 <= up["confidence"] <= 1.0


def test_oscillators_are_contrarian_in_strong_trends(uptrend):
    """Documents a design property: RSI/Stochastic/Williams %R read an extended rally as
    overbought (Bearish) while TrendAgent reads it as Bullish, so the two agents disagree
    exactly when trends are strongest. The backtest's consensus decider HOLDs in that case."""
    result = IndicatorAgent().analyze(uptrend)
    assert result["signals"]["rsi"] == "Bearish"
    assert result["signals"]["macd"] == "Bullish"
    assert TrendAgent().analyze(uptrend)["direction"] == "Bullish"


def test_pattern_agent_writes_chart(ohlcv, tmp_path):
    agent = PatternAgent(chart_dir=str(tmp_path / "charts"))
    indicators = IndicatorAgent().analyze(ohlcv)["indicators"]
    result = agent.analyze(ohlcv, symbol="TEST", indicators=indicators)
    assert os.path.isfile(result["chart_path"])
    sr = result["support_resistance"]
    assert sr["support"] <= sr["resistance"]
    assert "\\n" not in result["pattern_description"]


def test_agents_do_not_mutate_input(ohlcv):
    before = ohlcv.copy()
    IndicatorAgent().analyze(ohlcv)
    TrendAgent().analyze(ohlcv)
    pd.testing.assert_frame_equal(ohlcv, before)


def _frame(open_, high, low, close) -> pd.DataFrame:
    n = len(close)
    return pd.DataFrame(
        {
            "Open": np.asarray(open_, dtype=float),
            "High": np.asarray(high, dtype=float),
            "Low": np.asarray(low, dtype=float),
            "Close": np.asarray(close, dtype=float),
            "Volume": np.full(n, 1_000_000.0),
        },
        index=pd.bdate_range("2024-01-01", periods=n),
    )


def _steady_rise(n: int = 30, start: float = 100.0, step: float = 1.0):
    """Bullish bodies with strictly rising highs and lows. No swing, doji, hammer, or engulfing."""
    i = np.arange(n, dtype=float)
    open_ = start + step * i
    close = open_ + 0.8 * step
    high = close + 0.15 * step
    low = open_ - 0.15 * step
    return open_, high, low, close


def test_timestamp_indexed_adx_is_finite(uptrend):
    assert isinstance(uptrend.index, pd.DatetimeIndex)
    spiked = uptrend.copy()
    price = float(spiked["Close"].iloc[40])
    for column in ("Open", "High", "Low", "Close"):
        spiked.iloc[40, spiked.columns.get_loc(column)] = price

    result = TrendAgent().analyze(spiked)
    score = result["trend_strength"]["score"]
    assert np.isfinite(score)
    assert score > 20
    assert np.isfinite(result["confidence"])
    assert 0.0 <= result["confidence"] <= 1.0


def test_adx_warmup_and_zero_range_stay_finite():
    close = np.linspace(100.0, 103.0, 20)
    short = TrendAgent().analyze(_frame(close, close + 0.2, close - 0.2, close))
    assert np.isfinite(short["trend_strength"]["score"])
    assert np.isfinite(short["confidence"])
    assert 0.0 <= short["confidence"] <= 1.0

    flat_close = np.full(40, 25.0)
    flat = TrendAgent().analyze(_frame(flat_close, flat_close, flat_close, flat_close))
    assert flat["trend_strength"]["score"] == 0.0
    assert np.isfinite(flat["confidence"])
    assert 0.0 <= flat["confidence"] <= 1.0


def test_trend_slope_unchanged_when_price_path_scaled_by_100(uptrend):
    agent = TrendAgent()
    base = agent.analyze(uptrend)
    scaled = uptrend.copy()
    for column in ("Open", "High", "Low", "Close"):
        scaled[column] = scaled[column] * 100
    other = agent.analyze(scaled)

    assert base["direction"] == other["direction"]
    for timeframe in ("short_term", "medium_term", "long_term"):
        assert other["trend_analysis"][timeframe]["direction"] == base["trend_analysis"][timeframe]["direction"]
        assert other["trend_analysis"][timeframe]["slope"] == pytest.approx(
            base["trend_analysis"][timeframe]["slope"], rel=1e-6, abs=1e-8
        )


def test_same_percentage_path_has_same_direction_at_two_dollars_and_two_hundred():
    growth = np.cumprod(np.full(40, 1.004))

    def priced(start: float) -> pd.DataFrame:
        close = start * growth
        open_ = np.concatenate([[close[0]], close[:-1]])
        high = np.maximum(open_, close) * 1.001
        low = np.minimum(open_, close) * 0.999
        return _frame(open_, high, low, close)

    cheap = TrendAgent().analyze(priced(2.0))
    rich = TrendAgent().analyze(priced(200.0))
    assert cheap["direction"] == rich["direction"] == "Bullish"
    for timeframe in ("short_term", "medium_term", "long_term"):
        assert rich["trend_analysis"][timeframe]["slope"] == pytest.approx(
            cheap["trend_analysis"][timeframe]["slope"], rel=1e-6, abs=1e-8
        )
        assert rich["trend_analysis"][timeframe]["direction"] == "Bullish"


def test_breakout_fires_against_prior_window():
    n = 30
    close = np.full(n, 100.0)
    open_ = np.full(n, 100.0)
    high = np.full(n, 100.0)
    low = np.full(n, 99.0)
    # 0.05% beyond the prior high. Including this bar, or a 0.1% buffer, would miss it.
    close[-1] = 100.05
    high[-1] = 100.05
    low[-1] = 99.4
    breakout = TrendAgent().analyze(_frame(open_, high, low, close))["breakout_analysis"]
    assert breakout["status"] == "Resistance Breakout"
    assert breakout["resistance_level"] == pytest.approx(100.0)
    assert breakout["support_level"] == pytest.approx(99.0)

    close[-1] = 98.95
    open_[-1] = 99.2
    high[-1] = 99.2
    low[-1] = 98.95
    breakdown = TrendAgent().analyze(_frame(open_, high, low, close))["breakout_analysis"]
    assert breakdown["status"] == "Support Breakdown"
    assert breakdown["support_level"] == pytest.approx(99.0)


def test_default_forecast_stays_contrarian_and_uptrend_regime_confirms(uptrend):
    default = IndicatorAgent().analyze(uptrend)
    confirmed = IndicatorAgent().analyze(uptrend, regime="uptrend")

    assert default["signals"]["rsi"] == "Bearish"
    assert default["forecast"] == "Bearish"
    assert confirmed["signals"]["rsi"] == "Bullish"
    assert confirmed["signals"]["stoch"] == "Bullish"
    assert confirmed["signals"]["willr"] == "Bullish"
    assert confirmed["signals"]["macd"] == "Bullish"
    assert confirmed["forecast"] == "Bullish"


def test_downtrend_regime_confirms_oversold(downtrend):
    default = IndicatorAgent().analyze(downtrend)
    confirmed = IndicatorAgent().analyze(downtrend, regime="downtrend")
    assert default["signals"]["rsi"] == "Bullish"
    assert confirmed["signals"]["rsi"] == "Bearish"
    assert confirmed["forecast"] == "Bearish"


def test_midrange_oscillators_stay_neutral_in_every_regime():
    agent = IndicatorAgent()
    indicators = {
        "rsi": 50.0,
        "macd_line": 1.0,
        "macd_signal": 1.0,
        "roc": 0.0,
        "stoch_k": 50.0,
        "willr": -50.0,
    }
    for regime in ("range", "uptrend", "downtrend"):
        signals = agent._classify_signals(indicators, regime)
        assert signals["rsi"] == "Neutral"
        assert signals["stoch"] == "Neutral"
        assert signals["willr"] == "Neutral"


def test_indicator_continuous_fields_are_finite(ohlcv):
    indicators = IndicatorAgent().analyze(ohlcv)["indicators"]
    for key in ("atr_pct", "rsi_slope", "macd_histogram_pct"):
        assert key in indicators
        assert np.isfinite(indicators[key])
    assert indicators["atr_pct"] > 0


def test_render_chart_false_writes_nothing(ohlcv, tmp_path):
    chart_dir = tmp_path / "charts"
    agent = PatternAgent(chart_dir=str(chart_dir))
    assert not chart_dir.exists()

    result = agent.analyze(ohlcv, symbol="TEST", render_chart=False)

    assert result["chart_path"] is None
    assert not chart_dir.exists()
    assert list(tmp_path.rglob("*.png")) == []
    assert "pattern_description" in result
    assert "visual_summary" in result


def test_flat_ohlc_frame_does_not_raise(tmp_path):
    n = 30
    flat_px = np.full(n, 50.0)
    flat = _frame(flat_px, flat_px, flat_px, flat_px)
    chart_dir = tmp_path / "flat-charts"
    result = PatternAgent(chart_dir=str(chart_dir)).analyze(flat, symbol="FLAT", render_chart=False)
    assert result["chart_path"] is None
    assert "pattern_description" in result
    assert "visual_summary" in result
    assert "equal" in result["pattern_description"].lower()
    assert not chart_dir.exists()

    trend = TrendAgent().analyze(flat)
    assert np.isfinite(trend["trend_strength"]["score"])
    assert 0.0 <= trend["confidence"] <= 1.0


def test_candlestick_and_pivot_detections_positive():
    open_, high, low, close = _steady_rise()
    # Doji.
    open_[8], close[8], high[8], low[8] = 108.0, 108.02, 110.0, 106.0
    # Swing high.
    open_[12], close[12], high[12], low[12] = 120.0, 121.0, 140.0, 119.0
    # Swing low.
    open_[18], close[18], high[18], low[18] = 90.0, 88.0, 91.0, 70.0
    # Bullish engulfing completes on bar 23.
    open_[22], close[22], high[22], low[22] = 150.0, 140.0, 151.0, 139.0
    open_[23], close[23], high[23], low[23] = 138.0, 152.0, 153.0, 137.0
    # Hammer.
    open_[27], close[27], high[27], low[27] = 130.0, 131.0, 131.2, 120.0

    found = PatternAgent(chart_dir="unused-charts").analyze(
        _frame(open_, high, low, close), render_chart=False
    )["patterns"]
    assert found["pivots"]["swing_highs"]
    assert found["pivots"]["swing_lows"]
    assert found["candlesticks"]["doji"]
    assert found["candlesticks"]["hammer"]
    assert found["candlesticks"]["bullish_engulfing"]


def test_pattern_description_mentions_only_recent_candles():
    open_, high, low, close = _steady_rise(30)
    open_[0], close[0], high[0], low[0] = 100.0, 100.0, 110.0, 90.0
    open_[28], close[28], high[28], low[28] = 130.0, 131.0, 131.2, 120.0
    result = PatternAgent(chart_dir="unused-charts").analyze(
        _frame(open_, high, low, close), render_chart=False
    )
    description = result["pattern_description"]
    assert "last 5 bars" in description
    assert "hammer" in description
    assert "doji" not in description
    assert result["patterns"]["candlesticks"]["doji"]


def test_candlestick_and_pivot_detections_negative():
    open_, high, low, close = _steady_rise()
    found = PatternAgent(chart_dir="unused-charts").analyze(
        _frame(open_, high, low, close), render_chart=False
    )["patterns"]
    assert found["pivots"]["swing_highs"] == []
    assert found["pivots"]["swing_lows"] == []
    for name in ("bullish_engulfing", "bearish_engulfing", "hammer", "doji"):
        assert found["candlesticks"][name] == []
