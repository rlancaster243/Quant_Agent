"""Offline checks for the Streamlit helpers.

streamlit.testing.v1.AppTest is preferred when that module imports. These tests
call the pure helpers in streamlit_app.py so they stay offline and runnable
without a market or model API.
"""
import inspect

import streamlit_app as app


def test_page_config_is_the_first_streamlit_call():
    module_source = inspect.getsource(app)
    main_source = inspect.getsource(app.main)
    before_main = module_source.split("def main", 1)[0]
    assert "st.set_page_config" not in before_main
    assert "initialize_orchestrator = st.cache_resource" not in before_main
    assert main_source.index("set_page_config") < main_source.index("cached_orchestrator(")


def test_image_width_kwargs_follow_the_installed_signature():
    assert app.image_width_kwargs(["use_container_width", "use_column_width"]) == {"use_container_width": True}
    assert app.image_width_kwargs(["use_column_width"]) == {"use_column_width": True}


def test_chart_data_source_is_result_data():
    frame = object()
    other = object()
    result = {"data": frame, "symbol": "AAPL"}

    assert app.chart_data_from_result(result) is frame
    assert app.chart_data_from_result(result) is not other

    chart_source = inspect.getsource(app.render_price_chart)
    module_source = inspect.getsource(app)
    assert "chart_data_from_result" in chart_source
    assert "locals()" not in chart_source
    assert "locals()" not in module_source


def test_popular_symbol_callback_sets_text_input_key():
    state = {}
    app.on_popular_symbol_click("msft", state)

    assert app.SYMBOL_STATE_KEY == "symbol"
    assert state == {"symbol": "MSFT"}

    source = inspect.getsource(app.main)
    welcome = inspect.getsource(app.render_welcome)
    assert "key=SYMBOL_STATE_KEY" in source
    assert "on_click=on_popular_symbol_click" in welcome
    assert "args=(sym,)" in welcome
    assert "render_chart=False" in source
    assert "validate_symbol" not in inspect.getsource(app)


def test_stale_result_cleared_when_inputs_change():
    payload = {"success": True, "current_price": 10.0, "data": object()}
    state = {}
    app.remember_analysis(state, "aapl", "1y", "1d", payload)

    assert app.resolve_visible_analysis(state, "AAPL", "1y", "1d") is payload
    assert app.resolve_visible_analysis(state, "AAPL", "1y", "1d") is payload
    assert app.LAST_ANALYSIS_KEY in state

    assert app.resolve_visible_analysis(state, "MSFT", "1y", "1d") is None
    assert app.LAST_ANALYSIS_KEY not in state

    app.remember_analysis(state, "AAPL", "1y", "1d", payload)
    assert app.resolve_visible_analysis(state, "AAPL", "6mo", "1d") is None
    assert app.LAST_ANALYSIS_KEY not in state

    app.remember_analysis(state, "AAPL", "1y", "1d", payload)
    assert app.resolve_visible_analysis(state, "AAPL", "1y", "1h") is None
    assert app.LAST_ANALYSIS_KEY not in state

    app.remember_analysis(state, "AAPL", "1y", "1d", payload)
    assert app.record_analysis_attempt(
        state, "AAPL", "1y", "1d", {"success": False, "error": "unavailable"}
    ) is None
    assert app.LAST_ANALYSIS_KEY not in state


def test_ok_hold_is_recommendation_and_other_status_is_unavailable():
    held = app.describe_decision({
        "decision": "HOLD",
        "status": "ok",
        "confidence": 0.42,
        "justification": "No edge.",
    })
    assert held["is_recommendation"] is True
    assert held["presentation"] == "recommendation"
    assert held["decision"] == "HOLD"
    assert held["label"] == "HOLD"
    assert "model-reported" in held["confidence_label"].lower()
    assert "validated probability" in held["confidence_label"].lower()
    assert "HOLD" in app.format_decision_color(held["label"])

    heuristic = app.confidence_note("heuristic")
    assert "heuristic" in heuristic.lower()
    assert "validated probability" in heuristic.lower()

    for status in ("api_error", "parse_error", "not_configured", "error", None, "timeout"):
        blocked = app.describe_decision({
            "decision": "HOLD",
            "status": status,
            "confidence": 0.0,
            "justification": "Model did not return a decision.",
        })
        assert blocked["is_recommendation"] is False
        assert blocked["presentation"] == "unavailable"
        assert blocked["label"] == app.UNAVAILABLE_DECISION_LABEL
        assert blocked["label"] != "HOLD"

    unavailable_html = app.format_unavailable_decision()
    assert "unavailable" in unavailable_html.lower()
    assert "HOLD" not in unavailable_html

    long_unavailable = app.describe_decision({"decision": "LONG", "status": "not_configured"})
    assert long_unavailable["is_recommendation"] is False
    assert long_unavailable["label"] == app.UNAVAILABLE_DECISION_LABEL


def test_market_context_shows_period_interval_and_as_of():
    class Stamp:
        def isoformat(self):
            return "2024-06-03T00:00:00"

    text = app.format_market_context({
        "period": "5d",
        "interval": "1h",
        "data_as_of": Stamp(),
    })
    assert "Period 5d" in text
    assert "Interval 1h" in text
    assert "Data as of 2024-06-03T00:00:00" in text


def test_evaluation_snapshot_empty_state_when_file_missing(tmp_path):
    missing = tmp_path / "evaluation" / "results" / "summary.json"
    view = app.evaluation_view(missing)

    assert missing.is_file() is False
    assert view["available"] is False
    assert view["kind"] == "empty"
    assert view["snapshot"] is None
    message = view["message"].lower()
    assert "historical" in message
    assert "not found" in message
    assert "backtest" in message
    loader_source = inspect.getsource(app.evaluation_view)
    assert "analyze_symbol" not in loader_source
    assert "evaluation.backtest" not in loader_source
    assert "json.loads" in loader_source


def test_committed_snapshot_is_labeled_historical():
    path = app.evaluation_summary_path()
    assert path == app.EVALUATION_SUMMARY_PATH
    assert path.parts[-3:] == ("evaluation", "results", "summary.json")
    view = app.evaluation_view(path)

    assert view["available"] is True
    assert view["kind"] == "historical_snapshot"
    assert "historical snapshot" in view["message"].lower()
    assert "not current evidence" in view["message"].lower()
    assert view["snapshot"]["results"]
