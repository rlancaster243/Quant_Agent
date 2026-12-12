import numpy as np
import pandas as pd
import pytest

from evaluation.backtest import consensus_decider, summarize, walk_forward
from tests.conftest import make_ohlcv


def linear_series(n=200, step=1.0):
    close = 100 + step * np.arange(n)
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1, "Close": close, "Volume": 1e6}, index=idx)


def test_no_look_ahead():
    data = make_ohlcv(200)
    seen = []

    def spy(window):
        seen.append(window.index[-1])
        return "LONG"

    trades = walk_forward(data, spy, horizon=5, warmup=60)
    # The decider's last visible bar is exactly the decision date: never a future bar.
    assert list(trades["date"]) == seen
    assert all(data.index.get_loc(d) + 5 < len(data) for d in seen)


def test_non_overlapping_steps_and_forward_return():
    data = linear_series(100)
    trades = walk_forward(data, lambda w: "LONG", horizon=10, warmup=30)
    positions = [data.index.get_loc(d) for d in trades["date"]]
    assert np.all(np.diff(positions) == 10)
    t = positions[0]
    assert trades["forward_return"].iloc[0] == pytest.approx(data.Close.iloc[t + 10] / data.Close.iloc[t] - 1)


def test_metrics_on_deterministic_uptrend():
    data = linear_series(200)
    long_res = summarize(walk_forward(data, lambda w: "LONG"), "long", "X", 5)
    short_res = summarize(walk_forward(data, lambda w: "SHORT"), "short", "X", 5)
    hold_res = summarize(walk_forward(data, lambda w: "HOLD"), "hold", "X", 5)

    assert long_res.hit_rate == 1.0 and short_res.hit_rate == 0.0
    assert long_res.strategy_total_return == pytest.approx(long_res.buy_hold_total_return)
    assert long_res.max_drawdown == 0.0
    assert short_res.strategy_total_return < 0
    assert hold_res.trades == 0 and hold_res.coverage == 0 and hold_res.hit_rate is None
    assert hold_res.strategy_total_return == 0.0


def test_hit_rate_p_value_is_insignificant_for_coin_flip():
    data = make_ohlcv(600, drift=0.0)
    rng = np.random.default_rng(0)
    res = summarize(walk_forward(data, lambda w: rng.choice(["LONG", "SHORT"])), "random", "X", 5)
    assert res.hit_rate_p_value > 0.01


def test_consensus_decider_runs_end_to_end():
    data = make_ohlcv(200)
    trades = walk_forward(data, consensus_decider(), horizon=5, warmup=60)
    assert set(trades["decision"]) <= {"LONG", "SHORT", "HOLD"}
    assert len(trades) == len(range(60, len(data) - 5, 5))


@pytest.mark.parametrize("kw", [{"horizon": 0}, {"warmup": 10}])
def test_invalid_parameters(kw):
    with pytest.raises(ValueError):
        walk_forward(make_ohlcv(100), lambda w: "LONG", **kw)


def test_too_short_series_raises():
    with pytest.raises(ValueError):
        summarize(walk_forward(make_ohlcv(40), lambda w: "LONG", warmup=35, horizon=10), "x", "X", 10)


def _flat(n=40, price=100.0):
    close = np.full(n, price)
    return pd.DataFrame(
        {"Open": close.copy(), "High": close + 1, "Low": close - 1, "Close": close, "Volume": 1e6},
        index=pd.bdate_range("2024-01-01", periods=n),
    )


def test_next_open_uses_the_next_open_and_hides_it_from_the_decider():
    data = linear_series(80)
    seen = []

    def spy(window):
        seen.append(len(window))
        return "LONG"

    trades = walk_forward(data, spy, horizon=5, warmup=30, execution="next_open")
    t = data.index.get_loc(trades["date"].iloc[0])
    assert seen[0] == t + 1
    assert trades["entry_price"].iloc[0] == pytest.approx(data["Open"].iloc[t + 1])
    assert trades["forward_return"].iloc[0] == pytest.approx(
        data["Close"].iloc[t + 5] / data["Open"].iloc[t + 1] - 1
    )


def _stopped(mutate):
    data = _flat()
    mutate(data)
    return data


def test_same_bar_stop_and_target_fills_the_stop():
    data = _flat()
    data.loc[data.index[31], ["High", "Low"]] = [120.0, 80.0]

    def decide(_window):
        return {"decision": "LONG", "status": "ok", "stop_loss_suggestion": 95, "take_profit_suggestion": 110}

    trade = walk_forward(data, decide, horizon=5, warmup=30, use_stops=True).iloc[0]
    assert trade["exit_reason"] == "stop"
    assert trade["exit_price"] == pytest.approx(95.0)
    assert trade["strategy_return"] == pytest.approx(95.0 / 100.0 - 1.0)


def test_target_gap_is_not_turned_into_a_stop():
    data = _flat()
    data.loc[data.index[31], ["Open", "High", "Low"]] = [115.0, 116.0, 90.0]

    def decide(_window):
        return {"decision": "LONG", "status": "ok", "stop_loss_suggestion": 95, "take_profit_suggestion": 110}

    trade = walk_forward(data, decide, horizon=5, warmup=30, use_stops=True).iloc[0]
    assert trade["exit_reason"] == "target_gap"
    assert trade["exit_price"] == pytest.approx(110.0)


def test_stop_gap_fills_at_the_open():
    data = _flat()
    data.loc[data.index[31], ["Open", "High", "Low"]] = [90.0, 100.0, 89.0]

    def decide(_window):
        return {"decision": "LONG", "status": "ok", "stop_loss_suggestion": 95, "take_profit_suggestion": 110}

    trade = walk_forward(data, decide, horizon=5, warmup=30, use_stops=True).iloc[0]
    assert trade["exit_reason"] == "stop_gap"
    assert trade["exit_price"] == pytest.approx(90.0)


def test_costs_are_audited_on_the_row():
    data = linear_series(80, step=1.0)
    trades = walk_forward(data, lambda _w: "LONG", horizon=5, warmup=30, fee_bps=10, slippage_bps=5, borrow_bps=100)
    trade = trades.iloc[0]
    assert trade["fee_cost"] == pytest.approx(0.002)
    assert trade["slippage_cost"] == pytest.approx(0.001)
    assert trade["borrow_cost"] == 0.0
    assert trade["strategy_return"] == pytest.approx(trade["gross_return"] - 0.003)
    short = walk_forward(data, lambda _w: "SHORT", horizon=5, warmup=30, borrow_bps=10).iloc[0]
    assert short["borrow_cost"] == pytest.approx(short["holding_bars"] * 0.001)


def test_drawdown_includes_the_drop_from_initial_equity():
    data = _flat(36)
    data.loc[data.index[35], "Close"] = 90.0
    result = summarize(walk_forward(data, lambda _w: "LONG", horizon=5, warmup=30), "long", "X", 5)
    assert result.strategy_total_return == pytest.approx(-0.1)
    assert result.max_drawdown == pytest.approx(-0.1)


def test_failed_status_is_not_a_hold_signal(tmp_path):
    from evaluation.backtest import resolve_cached_decision

    data = _flat()

    def decide(_window):
        return {"decision": "HOLD", "status": "api_error"}

    trades = walk_forward(data, decide, horizon=5, warmup=30)
    result = summarize(trades, "llm", "X", 5)
    assert result.trades == 0 and result.failed == len(trades) and result.hit_rate is None
    assert set(trades["status"]) == {"api_error"}

    calls = {"n": 0}

    def producer():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("token=secret")
        return {"decision": "LONG", "status": "ok"}

    key = "ab" * 32
    first = resolve_cached_decision(str(tmp_path), key, producer)
    assert first["status"] == "exception" and "secret" not in first["error"]
    second = resolve_cached_decision(str(tmp_path), key, producer)
    third = resolve_cached_decision(str(tmp_path), key, producer)
    assert second["status"] == "ok" and third["decision"] == "LONG"
    assert calls["n"] == 2


def test_indicator_regime_is_passed_only_when_declared():
    from evaluation.backtest import call_indicator

    class Legacy:
        def __init__(self):
            self.kwargs = None

        def analyze(self, window, **kwargs):
            self.kwargs = kwargs
            return {"forecast": "Bearish"}

    class Aware:
        def analyze(self, window, regime="range", **kwargs):
            return {"forecast": regime}

    legacy = Legacy()
    assert call_indicator(legacy, None, "uptrend")["forecast"] == "Bearish"
    assert legacy.kwargs == {}
    assert call_indicator(Aware(), None, "uptrend")["forecast"] == "uptrend"


def test_sampling_kwargs_follow_the_constructor_signature():
    from evaluation.backtest import decision_client_kwargs

    def legacy_init(self, api_key=None, model=None):
        return None

    def current_init(self, api_key=None, model=None, temperature=0.1, max_tokens=1000):
        return None

    assert decision_client_kwargs(legacy_init, model="m", temperature=0.4, max_tokens=20) == {"model": "m"}
    assert decision_client_kwargs(current_init, model="m", temperature=0.4, max_tokens=20) == {
        "model": "m",
        "temperature": 0.4,
        "max_tokens": 20,
    }
