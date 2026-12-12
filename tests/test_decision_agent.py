"""DecisionAgent tests with the Groq client mocked where it is looked up (agents.decision_agent.Groq)."""
import json
import math
from unittest.mock import MagicMock

import pytest

from agents import decision_agent as da

INPUTS = dict(
    indicator_analysis={"summary": "RSI 55", "forecast": "Bullish", "evidence": "e", "trigger": "t"},
    pattern_analysis={"pattern_description": "uptrend", "visual_summary": "higher highs"},
    trend_analysis={"summary": "up", "direction": "Bullish", "confidence": 0.7},
    symbol="AAPL",
)


def _reply(content: str):
    msg = MagicMock()
    msg.choices = [MagicMock(message=MagicMock(content=content))]
    return msg


@pytest.fixture
def groq(monkeypatch):
    client = MagicMock()
    monkeypatch.setattr(da, "Groq", MagicMock(return_value=client))
    return client


def make_agent(**kw):
    return da.DecisionAgent(api_key="test-key", **kw)


def test_requires_api_key():
    with pytest.raises(ValueError):
        da.DecisionAgent()


def test_default_model_used_when_none(groq):
    assert make_agent().model == da.DEFAULT_MODEL
    assert make_agent(model=None).model == da.DEFAULT_MODEL
    assert make_agent(model="custom").model == "custom"


def test_valid_json_decision(groq):
    payload = {"decision": "LONG", "confidence": 0.8, "justification": "aligned",
               "risk_level": "LOW", "key_factors": ["trend"], "stop_loss_suggestion": 95,
               "take_profit_suggestion": 110}
    groq.chat.completions.create.return_value = _reply(json.dumps(payload))
    result = make_agent().analyze(**INPUTS)
    assert result["decision"] == "LONG"
    assert result["confidence"] == 0.8
    assert result["symbol"] == "AAPL"
    prompt = groq.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "AAPL" in prompt and "uptrend" in prompt


@pytest.mark.parametrize("content", [
    '```json\n{"decision":"SHORT","confidence":0.6,"justification":"x","risk_level":"HIGH"}\n```',
    'Here is my analysis:\n{"decision":"SHORT","confidence":0.6,"justification":"x","risk_level":"HIGH"}\nThanks.',
    '```\n{"decision":"short","confidence":"0.6","justification":"x","risk_level":"high"}\n```',
])
def test_tolerates_fences_prose_and_loose_types(groq, content):
    groq.chat.completions.create.return_value = _reply(content)
    result = make_agent().analyze(**INPUTS)
    assert result["decision"] == "SHORT"
    assert result["confidence"] == pytest.approx(0.6)
    assert result["risk_level"] == "HIGH"
    assert result["stop_loss_suggestion"] == 0.0


@pytest.mark.parametrize("content", ["not json", '{"decision": "LONG"}', "[1, 2]", ""])
def test_unparseable_or_incomplete_falls_back_to_hold(groq, content):
    groq.chat.completions.create.return_value = _reply(content)
    result = make_agent().analyze(**INPUTS)
    assert result["decision"] == "HOLD"
    assert result["confidence"] == 0.0
    assert "PARSING_ERROR" in result["key_factors"]


def test_out_of_range_values_are_clamped(groq):
    groq.chat.completions.create.return_value = _reply(
        '{"decision":"BUY","confidence":7,"justification":"x","risk_level":"EXTREME","stop_loss_suggestion":"n/a"}')
    result = make_agent().analyze(**INPUTS)
    assert result["decision"] == "HOLD"
    assert result["confidence"] == 1.0
    assert result["risk_level"] == "MEDIUM"
    assert result["stop_loss_suggestion"] == 0.0


def test_api_error_falls_back_to_hold(groq):
    groq.chat.completions.create.side_effect = RuntimeError("rate limited")
    result = make_agent().analyze(**INPUTS)
    assert result["decision"] == "HOLD"
    assert "API_ERROR" in result["key_factors"]


def test_summary_uses_real_newlines(groq):
    groq.chat.completions.create.return_value = _reply(
        '{"decision":"LONG","confidence":0.5,"justification":"x","risk_level":"LOW","stop_loss_suggestion":"99.5"}')
    agent = make_agent()
    agent.analyze(**INPUTS)
    summary = agent.get_decision_summary()
    assert "\\n" not in summary
    assert "Suggested Stop Loss: 99.50" in summary.splitlines()


def _decision(**overrides) -> str:
    payload = {
        "decision": "LONG",
        "confidence": 0.8,
        "justification": "aligned",
        "risk_level": "LOW",
        "key_factors": ["trend"],
        "stop_loss_suggestion": 95,
        "take_profit_suggestion": 110,
    }
    payload.update(overrides)
    return json.dumps(payload)


def _prompt_of(groq) -> str:
    return groq.chat.completions.create.call_args.kwargs["messages"][1]["content"]


def test_json_mode_temperature_and_max_tokens_are_sent(groq):
    groq.chat.completions.create.return_value = _reply(_decision())
    agent = make_agent()
    assert agent.temperature == 0.1
    assert agent.max_tokens == 1000
    agent.analyze(**INPUTS)
    sent = groq.chat.completions.create.call_args.kwargs
    assert sent["temperature"] == 0.1
    assert sent["max_tokens"] == 1000
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["model"] == da.DEFAULT_MODEL

    custom = make_agent(temperature=0.25, max_tokens=320)
    assert custom.temperature == 0.25
    assert custom.max_tokens == 320
    custom.analyze(**INPUTS)
    sent = groq.chat.completions.create.call_args.kwargs
    assert sent["temperature"] == 0.25
    assert sent["max_tokens"] == 320
    assert sent["response_format"] == {"type": "json_object"}


def test_json_with_trailing_prose_and_extra_brace_still_parses(groq):
    groq.chat.completions.create.return_value = _reply(
        _decision() + "\nNotes: see {appendix}."
    )
    result = make_agent().analyze(**INPUTS)
    assert result["status"] == "ok"
    assert result["decision"] == "LONG"


def test_api_error_does_not_echo_the_exception(groq):
    groq.chat.completions.create.side_effect = RuntimeError("rate limited token=secret")
    result = make_agent().analyze(**INPUTS)
    assert result["status"] == "api_error"
    assert "secret" not in result["justification"]
    assert "rate limited" not in result["justification"]


def test_non_numeric_trend_confidence_does_not_abort(groq):
    groq.chat.completions.create.return_value = _reply(_decision())
    inputs = dict(INPUTS)
    inputs["trend_analysis"] = dict(INPUTS["trend_analysis"], confidence=None)
    result = make_agent().analyze(**inputs)
    assert result["status"] == "ok"
    assert "Confidence: n/a" in _prompt_of(groq)


def test_status_ok_parse_error_and_api_error(groq):
    groq.chat.completions.create.return_value = _reply(_decision())
    ok = make_agent().analyze(**INPUTS)
    assert ok["status"] == "ok"
    assert ok["decision"] == "LONG"
    assert ok["confidence"] == 0.8

    groq.chat.completions.create.return_value = _reply("not json")
    broken = make_agent().analyze(**INPUTS)
    assert broken["status"] == "parse_error"
    assert broken["decision"] == "HOLD"
    assert "PARSING_ERROR" in broken["key_factors"]

    groq.chat.completions.create.side_effect = RuntimeError("rate limited")
    failed = make_agent().analyze(**INPUTS)
    assert failed["status"] == "api_error"
    assert failed["decision"] == "HOLD"
    assert "API_ERROR" in failed["key_factors"]


def test_prompt_names_interval_horizon_and_finite_context(groq):
    groq.chat.completions.create.return_value = _reply(_decision())
    make_agent().analyze(
        **INPUTS,
        interval="1h",
        horizon=12,
        current_price=150.25,
        volatility=0.012,
        atr=2.5,
    )
    prompt = _prompt_of(groq)
    assert "AAPL" in prompt
    assert "uptrend" in prompt
    assert "Interval: 1h" in prompt
    assert "Horizon: 12 bars" in prompt
    assert "Reference price: 150.25" in prompt
    assert "Volatility (decimal return per bar): 0.012" in prompt
    assert "ATR (price units): 2.5" in prompt
    lowered = prompt.lower()
    assert "high-frequency" not in lowered
    assert "high frequency" not in lowered
    assert "30%" not in prompt
    assert "25%" not in prompt
    assert "45%" not in prompt


def test_prompt_omits_nonfinite_price_context(groq):
    groq.chat.completions.create.return_value = _reply(_decision())
    make_agent().analyze(
        **INPUTS,
        interval="1d",
        horizon=5,
        current_price=float("nan"),
        volatility=float("inf"),
        atr=float("-inf"),
    )
    prompt = _prompt_of(groq)
    assert "Interval: 1d" in prompt
    assert "Horizon: 5 bars" in prompt
    assert "AAPL" in prompt and "uptrend" in prompt
    assert "Reference price" not in prompt
    assert "Volatility" not in prompt
    assert "ATR" not in prompt
    assert "nan" not in prompt.lower()


def test_without_current_price_keeps_numeric_levels(groq):
    groq.chat.completions.create.return_value = _reply(
        _decision(stop_loss_suggestion="120", take_profit_suggestion=80)
    )
    result = make_agent().analyze(**INPUTS)
    assert result["status"] == "ok"
    assert result["stop_loss_suggestion"] == 120.0
    assert result["take_profit_suggestion"] == 80.0


@pytest.mark.parametrize(
    ("decision", "stop", "target", "expected_stop", "expected_target"),
    [
        ("LONG", 95, 110, 95.0, 110.0),
        ("LONG", 105, 110, 0.0, 110.0),
        ("LONG", 95, 90, 95.0, 0.0),
        ("LONG", 100, 110, 0.0, 110.0),
        ("LONG", 95, 100, 95.0, 0.0),
        ("LONG", -1, 110, 0.0, 110.0),
        ("SHORT", 110, 90, 110.0, 90.0),
        ("SHORT", 90, 80, 0.0, 80.0),
        ("SHORT", 120, 110, 120.0, 0.0),
        ("SHORT", 100, 90, 0.0, 90.0),
        ("HOLD", 130, 70, 130.0, 70.0),
        ("HOLD", 70, 130, 70.0, 130.0),
    ],
)
def test_rejects_stops_and_targets_on_the_wrong_side_of_price(
    groq, decision, stop, target, expected_stop, expected_target
):
    groq.chat.completions.create.return_value = _reply(
        _decision(decision=decision, stop_loss_suggestion=stop, take_profit_suggestion=target)
    )
    result = make_agent().analyze(**INPUTS, current_price=100)
    assert result["status"] == "ok"
    assert result["decision"] == decision
    assert result["stop_loss_suggestion"] == expected_stop
    assert result["take_profit_suggestion"] == expected_target


@pytest.mark.parametrize("current_price", [0, -10, float("nan"), float("inf")])
def test_unusable_current_price_does_not_reject_levels(groq, current_price):
    groq.chat.completions.create.return_value = _reply(
        _decision(stop_loss_suggestion=120, take_profit_suggestion=80)
    )
    result = make_agent().analyze(**INPUTS, current_price=current_price)
    assert result["stop_loss_suggestion"] == 120.0
    assert result["take_profit_suggestion"] == 80.0


def test_nonfinite_confidence_stop_and_target_become_defaults(groq):
    groq.chat.completions.create.return_value = _reply(
        '{"decision":"LONG","confidence":"NaN","justification":"x","risk_level":"LOW",'
        '"stop_loss_suggestion":"Infinity","take_profit_suggestion":"-Infinity"}'
    )
    bare = make_agent().analyze(**INPUTS)
    priced = make_agent().analyze(**INPUTS, current_price=100)
    for result in (bare, priced):
        assert result["status"] == "ok"
        assert result["confidence"] == 0.0
        assert result["stop_loss_suggestion"] == 0.0
        assert result["take_profit_suggestion"] == 0.0
        assert all(
            math.isfinite(result[key])
            for key in ("confidence", "stop_loss_suggestion", "take_profit_suggestion")
        )
