from unittest.mock import MagicMock

import pandas as pd

from agents import decision_agent as da
from quant_agent_orchestrator import QuantAgentOrchestrator
from utils.config import Config
from utils.data_fetcher import DataFetcher


def test_config_model_default_defers_to_decision_agent(monkeypatch):
    assert Config().get("llm_model") is None
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-20b")
    assert Config().get("llm_model") == "openai/gpt-oss-20b"


def test_only_groq_key_is_required(monkeypatch):
    assert Config().get_missing_keys() == ["groq_api_key"]
    monkeypatch.setenv("GROQ_API_KEY", "groq-secret-value")
    monkeypatch.setenv("OPENBB_PAT", "openbb-secret-value")
    cfg = Config()
    assert cfg.get_missing_keys() == [] and cfg.is_configured()
    assert "secret-value" not in str(cfg), "config repr must not leak secrets"


def test_orchestrator_uses_decision_agent_default_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setattr(da, "Groq", MagicMock())
    orch = QuantAgentOrchestrator()
    assert orch.decision_agent.model == da.DEFAULT_MODEL


def test_pipeline_without_api_key_returns_hold(monkeypatch, ohlcv):
    monkeypatch.setattr(DataFetcher, "fetch_data", lambda self, *a, **k: ohlcv)
    result = QuantAgentOrchestrator().analyze_symbol("TEST")
    assert result["success"] is True
    assert result["decision_analysis"]["decision"] == "HOLD"
    assert result["decision_analysis"]["status"] == "not_configured"
    assert "No model signal available" in result["summary"]["key_insights"]
    assert result["data_points"] == len(ohlcv)
    assert result["summary"]["overall_sentiment"] in {"Bullish", "Bearish", "Neutral"}


def test_pipeline_with_mocked_llm(monkeypatch, ohlcv):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    client = MagicMock()
    client.chat.completions.create.return_value.choices = [MagicMock(message=MagicMock(
        content='{"decision":"LONG","confidence":0.9,"justification":"x","risk_level":"LOW"}'))]
    monkeypatch.setattr(da, "Groq", MagicMock(return_value=client))
    monkeypatch.setattr(DataFetcher, "fetch_data", lambda self, *a, **k: ohlcv)
    result = QuantAgentOrchestrator().analyze_symbol("TEST")
    assert result["decision_analysis"]["decision"] == "LONG"
    assert result["summary"]["final_decision"] == "LONG"


def test_decision_context_uses_decimal_volatility_and_atr_price():
    volatility = QuantAgentOrchestrator._decimal_volatility(
        {"patterns": {"volatility": 2.5}}
    )
    atr = QuantAgentOrchestrator._atr_price({"indicators": {"atr_pct": 0.02}}, 150.0)
    assert volatility == 0.025
    assert atr == 3.0
    assert QuantAgentOrchestrator._decimal_volatility({"patterns": {"volatility": float("nan")}}) is None
    assert QuantAgentOrchestrator._atr_price({"indicators": {"atr_pct": 0.02}}, 0.0) is None
    assert QuantAgentOrchestrator._percent_change(110.0, 100.0) == 10.0
    assert QuantAgentOrchestrator._percent_change(110.0, 0.0) == 0.0


def test_pipeline_uses_fetched_bars_and_configured_llm_settings(monkeypatch, ohlcv, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.23")
    monkeypatch.setenv("LLM_MAX_TOKENS", "321")
    fetch = MagicMock(return_value=ohlcv)
    monkeypatch.setattr(DataFetcher, "fetch_data", fetch)
    groq = MagicMock()
    monkeypatch.setattr(da, "Groq", MagicMock(return_value=groq))
    groq.chat.completions.create.return_value.choices = [MagicMock(message=MagicMock(
        content='{"decision":"HOLD","confidence":0.5,"justification":"x","risk_level":"LOW"}'))]

    result = QuantAgentOrchestrator().analyze_symbol("TEST", "5d", "30m", render_chart=False)

    assert result["success"]
    fetch.assert_called_once_with("TEST", "5d", "30m")
    assert result["data_as_of"] == ohlcv.index[-1]
    pd.testing.assert_frame_equal(result["data"], ohlcv)
    assert result["data"] is not ohlcv
    assert not (tmp_path / "charts").exists()
    assert result["decision_analysis"]["status"] == "ok"
    request = groq.chat.completions.create.call_args.kwargs
    assert request["temperature"] == 0.23
    assert request["max_tokens"] == 321


def test_insufficient_data_is_reported(monkeypatch, ohlcv):
    monkeypatch.setattr(DataFetcher, "fetch_data", lambda self, *a, **k: ohlcv.head(5))
    result = QuantAgentOrchestrator().analyze_symbol("TEST")
    assert result["success"] is False and "Insufficient" in result["error"]
