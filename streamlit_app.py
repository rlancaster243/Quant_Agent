"""
QuantAgent Streamlit application.

Pure helpers in this module are the offline contract for chart data, the symbol
field, stored results, model decisions, and the historical evaluation snapshot.
"""
import html
import inspect
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# UI and orchestrator imports stay optional so helper tests can import this
# module where Streamlit or market-data libraries are not installed.
try:
    import streamlit as st
except ImportError:
    st = None

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    go = None
    make_subplots = None

try:
    from quant_agent_orchestrator import QuantAgentOrchestrator
except ImportError:
    QuantAgentOrchestrator = None

SYMBOL_STATE_KEY = "symbol"
LAST_ANALYSIS_KEY = "last_analysis"
SAMPLE_SYMBOLS = ("AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "NFLX")
UNAVAILABLE_DECISION_LABEL = "Unavailable"
EVALUATION_SUMMARY_PATH = ROOT / "evaluation" / "results" / "summary.json"
HISTORICAL_SNAPSHOT_LABEL = (
    "Historical snapshot — not current evidence. "
    "This tab reads a committed evaluation file and does not run a backtest or call an API."
)
EMPTY_SNAPSHOT_MESSAGE = (
    "No historical evaluation snapshot is available. "
    "evaluation/results/summary.json was not found. "
    "This tab does not run a backtest or call an API."
)
UNREADABLE_SNAPSHOT_MESSAGE = (
    "The historical evaluation snapshot could not be read. "
    "This tab does not run a backtest or call an API."
)


def normalize_symbol(symbol):
    """Return the symbol text the input, callback, and stored result share."""
    return (symbol or "").strip().upper()


def on_popular_symbol_click(symbol, state=None):
    """Write a popular symbol into the text input's session-state key.

    Streamlit runs an on_click callback before the widgets are instantiated, which
    is the supported way to update the symbol field.
    """
    if state is None:
        if st is None:
            raise RuntimeError("Streamlit session state is unavailable")
        state = st.session_state
    state[SYMBOL_STATE_KEY] = normalize_symbol(symbol)


def remember_analysis(state, symbol, period, interval, result):
    """Store one successful analysis together with the inputs that produced it."""
    state[LAST_ANALYSIS_KEY] = {
        "symbol": normalize_symbol(symbol),
        "period": period,
        "interval": interval,
        "result": result,
    }


def resolve_visible_analysis(state, symbol, period, interval):
    """Return the stored analysis only while symbol, period, and interval match.

    A mismatch removes the stored payload so a later rerun cannot show another
    symbol, period, or interval.
    """
    stored = state.get(LAST_ANALYSIS_KEY)
    if not isinstance(stored, dict):
        return None
    result = stored.get("result")
    matches = (
        stored.get("symbol") == normalize_symbol(symbol)
        and stored.get("period") == period
        and stored.get("interval") == interval
        and isinstance(result, dict)
        and result.get("success") is True
    )
    if not matches:
        state.pop(LAST_ANALYSIS_KEY, None)
        return None
    return result


def record_analysis_attempt(state, symbol, period, interval, result):
    """Keep a successful run and drop any stored run when this attempt failed."""
    if not isinstance(result, dict) or result.get("success") is not True:
        state.pop(LAST_ANALYSIS_KEY, None)
        return None
    remember_analysis(state, symbol, period, interval, result)
    return resolve_visible_analysis(state, symbol, period, interval)


def chart_data_from_result(result):
    """Return the OHLCV frame the Plotly chart must draw.

    The frame is always ``result["data"]`` from the orchestrator payload.
    """
    try:
        return result["data"]
    except (KeyError, TypeError) as exc:
        raise KeyError("result['data']") from exc


def _frame_is_empty(data):
    if data is None:
        return True
    empty = getattr(data, "empty", None)
    if empty is None:
        return False
    return bool(empty)


def confidence_note(kind):
    """Label a confidence figure as heuristic or model-reported, never as a probability."""
    if kind == "heuristic":
        return "Heuristic confidence, not a validated probability."
    if kind == "model":
        return "Model-reported confidence, not a validated probability."
    raise ValueError(f"Unknown confidence kind: {kind}")


def describe_decision(decision_analysis):
    """Separate a real model decision from a HOLD that only means the model is unavailable.

    ``status == "ok"`` is a model decision, including HOLD. Every other status,
    including missing, api_error, parse_error, not_configured, and error, is not
    a recommendation.
    """
    payload = decision_analysis if isinstance(decision_analysis, dict) else {}
    decision = str(payload.get("decision") or "HOLD").strip().upper()
    status = payload.get("status")
    described = {
        "decision": decision,
        "status": status,
        "confidence": payload.get("confidence"),
        "justification": payload.get("justification") or "",
        "risk_level": payload.get("risk_level"),
        "key_factors": payload.get("key_factors") or [],
        "stop_loss_suggestion": payload.get("stop_loss_suggestion") or 0,
        "take_profit_suggestion": payload.get("take_profit_suggestion") or 0,
    }
    if status == "ok":
        described.update({
            "is_recommendation": True,
            "presentation": "recommendation",
            "label": decision,
            "confidence_label": confidence_note("model"),
        })
        return described
    described.update({
        "is_recommendation": False,
        "presentation": "unavailable",
        "label": UNAVAILABLE_DECISION_LABEL,
        "confidence_label": confidence_note("model"),
    })
    return described


def format_market_context(result):
    """Show the period, interval, and bar timestamp the analysis was built from."""
    payload = result if isinstance(result, dict) else {}
    as_of = payload.get("data_as_of")
    if as_of is None:
        as_of_text = "unknown"
    else:
        isoformat = getattr(as_of, "isoformat", None)
        as_of_text = isoformat() if callable(isoformat) else str(as_of)
    return (
        f"Period {payload.get('period')} · Interval {payload.get('interval')} · "
        f"Data as of {as_of_text}"
    )


def evaluation_summary_path(base_dir=None):
    """Path of the committed evaluation snapshot, independent of the process cwd."""
    root = Path(base_dir) if base_dir is not None else ROOT
    return root / "evaluation" / "results" / "summary.json"


def evaluation_view(path=None):
    """Read the committed snapshot. Never starts a backtest or a model call."""
    summary_path = Path(path) if path is not None else evaluation_summary_path()
    if not summary_path.is_file():
        return {
            "available": False,
            "kind": "empty",
            "message": EMPTY_SNAPSHOT_MESSAGE,
            "snapshot": None,
        }
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "available": False,
            "kind": "empty",
            "message": UNREADABLE_SNAPSHOT_MESSAGE,
            "snapshot": None,
        }
    if not isinstance(payload, dict):
        return {
            "available": False,
            "kind": "empty",
            "message": UNREADABLE_SNAPSHOT_MESSAGE,
            "snapshot": None,
        }
    return {
        "available": True,
        "kind": "historical_snapshot",
        "message": HISTORICAL_SNAPSHOT_LABEL,
        "snapshot": payload,
    }


def format_sentiment_color(sentiment):
    """Format sentiment with appropriate color."""
    safe = html.escape(str(sentiment))
    if sentiment == "Bullish":
        return f'<span class="bullish">{safe}</span>'
    if sentiment == "Bearish":
        return f'<span class="bearish">{safe}</span>'
    return f'<span class="neutral">{safe}</span>'


def format_decision_color(decision):
    """Format a real model decision. Callers must not use this for a non-ok status."""
    if decision == "LONG":
        return '<div class="decision-long">🚀 LONG</div>'
    if decision == "SHORT":
        return '<div class="decision-short">📉 SHORT</div>'
    if decision == "HOLD":
        return '<div class="decision-hold">⏸️ HOLD</div>'
    return '<div class="decision-hold">Unrecognized decision</div>'


def image_width_kwargs(parameter_names):
    """Pick the width argument supported by the installed Streamlit image widget."""
    if "use_container_width" in parameter_names:
        return {"use_container_width": True}
    return {"use_column_width": True}


def format_unavailable_decision():
    """Label a non-ok decision so HOLD is not shown as a recommendation."""
    return '<div class="decision-unavailable">Model decision unavailable</div>'


def create_price_chart(data, symbol):
    """Create an interactive price chart using Plotly."""
    if go is None or make_subplots is None or pd is None:
        raise RuntimeError("plotly and pandas are required to draw the price chart")

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=(f"{symbol} Price Chart", "Volume"),
        row_width=[0.7, 0.3]
    )

    fig.add_trace(
        go.Candlestick(
            x=data.index,
            open=data["Open"],
            high=data["High"],
            low=data["Low"],
            close=data["Close"],
            name="Price"
        ),
        row=1, col=1
    )

    ma20 = data["Close"].rolling(window=20).mean()
    ma50 = data["Close"].rolling(window=50).mean()

    fig.add_trace(
        go.Scatter(x=data.index, y=ma20, name="MA20", line=dict(color="blue", width=1)),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=data.index, y=ma50, name="MA50", line=dict(color="orange", width=1)),
        row=1, col=1
    )

    colors = [
        "green" if close >= open_price else "red"
        for close, open_price in zip(data["Close"], data["Open"])
    ]
    fig.add_trace(
        go.Bar(x=data.index, y=data["Volume"], name="Volume", marker_color=colors),
        row=2, col=1
    )

    fig.update_layout(
        title=f"{symbol} Technical Analysis",
        xaxis_rangeslider_visible=False,
        height=600,
        showlegend=True
    )
    return fig


def render_price_chart(result, symbol):
    """Build the overview chart from the orchestrator frame."""
    data = chart_data_from_result(result)
    if _frame_is_empty(data):
        return None
    return create_price_chart(data, symbol)


def _require_runtime():
    missing = []
    if st is None:
        missing.append("streamlit")
    if pd is None:
        missing.append("pandas")
    if go is None or make_subplots is None:
        missing.append("plotly")
    if QuantAgentOrchestrator is None:
        missing.append("quant_agent_orchestrator")
    if missing:
        raise RuntimeError(
            "QuantAgent UI dependencies are not installed: " + ", ".join(missing)
        )


def initialize_orchestrator():
    """Initialize the QuantAgent orchestrator (cached when Streamlit is installed)."""
    if QuantAgentOrchestrator is None:
        raise RuntimeError("QuantAgentOrchestrator is not importable")
    return QuantAgentOrchestrator()


def cached_orchestrator():
    """Cache the orchestrator only after page config, which must be the first Streamlit call."""
    if st is None:
        return initialize_orchestrator()
    return st.cache_resource(initialize_orchestrator)()


def render_evaluation_panel():
    """Show the committed snapshot, or a clear empty state when the file is absent."""
    view = evaluation_view()
    st.info(view["message"])
    if not view["available"]:
        return
    snapshot = view["snapshot"]
    results = snapshot.get("results") or []
    if results:
        st.dataframe(pd.DataFrame(results), use_container_width=True)
    config = snapshot.get("config")
    if isinstance(config, dict):
        st.caption("Snapshot configuration (historical)")
        st.json(config)


def render_decision_block(decision_analysis):
    """Render a model decision, or an unavailable state when status is not ok."""
    view = describe_decision(decision_analysis)
    if not view["is_recommendation"]:
        st.markdown(format_unavailable_decision(), unsafe_allow_html=True)
        status = view["status"] if view["status"] else "missing"
        st.caption(f"No model decision (status: {status}).")
        if view["justification"]:
            st.write(view["justification"])
        return

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(format_decision_color(view["label"]), unsafe_allow_html=True)
    with col2:
        confidence = view["confidence"] if isinstance(view["confidence"], (int, float)) else 0.0
        st.metric("Model-reported confidence", f"{confidence:.1%}")
        st.caption(view["confidence_label"])
    with col3:
        st.write(f"**Risk Level:** {view['risk_level']}")

    st.subheader("Justification")
    st.write(view["justification"])

    if view["key_factors"]:
        st.subheader("Key Factors")
        for factor in view["key_factors"]:
            st.write(f"• {factor}")

    stop = view["stop_loss_suggestion"]
    take = view["take_profit_suggestion"]
    if isinstance(stop, (int, float)) and stop > 0:
        stop_col, take_col = st.columns(2)
        with stop_col:
            st.metric("Suggested Stop Loss", f"${stop:.2f}")
        with take_col:
            if isinstance(take, (int, float)) and take > 0:
                st.metric("Suggested Take Profit", f"${take:.2f}")


def render_analysis(result, symbol):
    """Render one analysis payload. The chart reads result["data"]."""
    st.caption(format_market_context(result))

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            "Current Price",
            f"${result['current_price']:.2f}",
            f"{result['price_change']:+.2f}%"
        )
    with col2:
        sentiment = result["summary"]["overall_sentiment"]
        st.markdown("**Overall Sentiment**")
        st.markdown(format_sentiment_color(sentiment), unsafe_allow_html=True)
    with col3:
        confidence = result["summary"]["overall_confidence"]
        st.metric("Heuristic confidence", f"{confidence:.1%}")
        st.caption(confidence_note("heuristic"))
    with col4:
        view = describe_decision(result.get("decision_analysis"))
        if view["is_recommendation"]:
            st.markdown("**Recommendation**")
            st.markdown(format_decision_color(view["label"]), unsafe_allow_html=True)
        else:
            st.markdown("**Model decision**")
            st.markdown(format_unavailable_decision(), unsafe_allow_html=True)

    tab_overview, tab_indicators, tab_patterns, tab_trends, tab_decision, tab_eval = st.tabs([
        "📈 Overview",
        "📊 Technical Indicators",
        "🎯 Patterns",
        "📉 Trends",
        "🤖 AI Decision",
        "📋 Evaluation",
    ])

    with tab_overview:
        st.subheader("Market Overview")
        fig = render_price_chart(result, symbol)
        if fig is None:
            st.info("No price bars were returned for this analysis.")
        else:
            st.plotly_chart(fig, use_container_width=True)

        chart_path = (result.get("pattern_analysis") or {}).get("chart_path")
        if chart_path and os.path.exists(chart_path):
            st.subheader("Technical Analysis Chart")
            st.image(
                chart_path,
                caption=f"{symbol} Technical Analysis",
                **image_width_kwargs(inspect.signature(st.image).parameters),
            )

        st.subheader("Key Insights")
        for insight in (result.get("summary") or {}).get("key_insights") or []:
            st.write(f"• {insight}")

    with tab_indicators:
        st.subheader("Technical Indicators Analysis")
        indicator_data = result["indicator_analysis"]
        indicators = indicator_data["indicators"]
        signals = indicator_data["signals"]
        indicator_df = pd.DataFrame([
            {"Indicator": "RSI", "Value": f"{indicators['rsi']:.2f}", "Signal": signals["rsi"]},
            {"Indicator": "MACD", "Value": f"{indicators['macd_line']:.4f}", "Signal": signals["macd"]},
            {"Indicator": "Rate of Change", "Value": f"{indicators['roc']:.2f}%", "Signal": signals["roc"]},
            {"Indicator": "Stochastic", "Value": f"{indicators['stoch_k']:.2f}", "Signal": signals["stoch"]},
            {"Indicator": "Williams %R", "Value": f"{indicators['willr']:.2f}", "Signal": signals["willr"]},
        ])
        st.dataframe(indicator_df, use_container_width=True)
        st.subheader("Summary")
        st.write(indicator_data["summary"])
        forecast_col, evidence_col = st.columns(2)
        with forecast_col:
            st.write(f"**Forecast:** {indicator_data['forecast']}")
        with evidence_col:
            st.write(f"**Evidence:** {indicator_data['evidence']}")

    with tab_patterns:
        st.subheader("Chart Patterns Analysis")
        pattern_data = result["pattern_analysis"]
        st.write(pattern_data["pattern_description"])
        support_resistance = pattern_data["support_resistance"]
        if support_resistance["support"] and support_resistance["resistance"]:
            support_col, resistance_col = st.columns(2)
            with support_col:
                st.metric("Support Level", f"${support_resistance['support']:.2f}")
            with resistance_col:
                st.metric("Resistance Level", f"${support_resistance['resistance']:.2f}")
        st.subheader("Visual Analysis")
        st.write(pattern_data["visual_summary"])

    with tab_trends:
        st.subheader("Trend Analysis")
        trend_data = result["trend_analysis"]
        st.write(trend_data["summary"])
        direction_col, confidence_col = st.columns(2)
        with direction_col:
            st.write(f"**Direction:** {trend_data['direction']}")
        with confidence_col:
            st.write(f"**Heuristic confidence:** {trend_data['confidence']:.1%}")
            st.caption(confidence_note("heuristic"))
        trends = trend_data["trend_analysis"]
        trend_df = pd.DataFrame([
            {
                "Timeframe": "Short-term",
                "Direction": trends["short_term"]["direction"],
                "Strength": trends["short_term"]["strength"],
            },
            {
                "Timeframe": "Medium-term",
                "Direction": trends["medium_term"]["direction"],
                "Strength": trends["medium_term"]["strength"],
            },
            {
                "Timeframe": "Long-term",
                "Direction": trends["long_term"]["direction"],
                "Strength": trends["long_term"]["strength"],
            },
        ])
        st.dataframe(trend_df, use_container_width=True)

    with tab_decision:
        st.subheader("AI Trading Decision")
        render_decision_block(result.get("decision_analysis"))

    with tab_eval:
        render_evaluation_panel()


def render_welcome():
    """Intro shown when no analysis matches the current symbol, period, and interval."""
    welcome_tab, evaluation_tab = st.tabs(["Welcome", "📋 Evaluation"])
    with welcome_tab:
        st.markdown("""
        ## Welcome to QuantAgent! 🚀

        QuantAgent is an AI-powered trading analysis assistant that combines multiple specialized agents to provide comprehensive market analysis:

        ### 🔍 **What QuantAgent Does:**
        - **Technical Indicators**: RSI, MACD, Stochastic, Williams %R, and Rate of Change analysis
        - **Chart Patterns**: Visual pattern recognition and support/resistance identification
        - **Trend Analysis**: Multi-timeframe trend assessment with a heuristic confidence score
        - **AI Decision Making**: LLM-powered synthesis of all analyses for trading recommendations

        ### 📊 **How to Use:**
        1. Enter a stock symbol in the sidebar (e.g., AAPL, MSFT, GOOGL)
        2. Select your preferred time period and data interval
        3. Click "Analyze" to get comprehensive market analysis
        4. Review the results across different tabs for detailed insights

        ### ⚙️ **Configuration:**
        - Set your `GROQ_API_KEY` environment variable for AI-powered decisions
        - The system uses yfinance for market data (no API key required)

        **Ready to start? Enter a symbol in the sidebar and click Analyze!**
        """)
        st.subheader("Popular Symbols to Try:")
        cols = st.columns(4)
        for index, sym in enumerate(SAMPLE_SYMBOLS):
            with cols[index % 4]:
                st.button(
                    sym,
                    key=f"sample_{sym}",
                    on_click=on_popular_symbol_click,
                    args=(sym,),
                )
    with evaluation_tab:
        render_evaluation_panel()


def main():
    """Main Streamlit application."""
    _require_runtime()

    st.set_page_config(
        page_title="QuantAgent - AI Trading Assistant",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #1f77b4, #ff7f0e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .bullish { color: #2e8b57; font-weight: bold; }
    .bearish { color: #dc143c; font-weight: bold; }
    .neutral { color: #708090; font-weight: bold; }
    .decision-long {
        background-color: #d4edda;
        color: #155724;
        padding: 0.5rem;
        border-radius: 0.25rem;
        font-weight: bold;
    }
    .decision-short {
        background-color: #f8d7da;
        color: #721c24;
        padding: 0.5rem;
        border-radius: 0.25rem;
        font-weight: bold;
    }
    .decision-hold {
        background-color: #fff3cd;
        color: #856404;
        padding: 0.5rem;
        border-radius: 0.25rem;
        font-weight: bold;
    }
    .decision-unavailable {
        background-color: #e2e3e5;
        color: #383d41;
        padding: 0.5rem;
        border-radius: 0.25rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

    st.markdown('<h1 class="main-header">QuantAgent</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p style="text-align: center; font-size: 1.2rem; color: #666;">'
        "AI-Powered Trading Analysis Assistant</p>",
        unsafe_allow_html=True
    )

    try:
        orchestrator = cached_orchestrator()
    except Exception as exc:
        st.error(f"Failed to initialize QuantAgent: {exc}")
        st.stop()

    st.sidebar.header("📊 Analysis Configuration")
    if SYMBOL_STATE_KEY not in st.session_state:
        st.session_state[SYMBOL_STATE_KEY] = "AAPL"
    symbol = normalize_symbol(st.sidebar.text_input(
        "Trading Symbol",
        key=SYMBOL_STATE_KEY,
        help="Enter a stock symbol (e.g., AAPL, MSFT, GOOGL)"
    ))

    periods = orchestrator.get_available_periods()
    intervals = orchestrator.get_available_intervals()
    period = st.sidebar.selectbox(
        "Time Period",
        periods,
        index=periods.index("1y") if "1y" in periods else 0,
        help="Select the time period for analysis"
    )
    interval = st.sidebar.selectbox(
        "Data Interval",
        intervals,
        index=intervals.index("1d") if "1d" in intervals else 0,
        help="Select the data interval"
    )
    analyze_button = st.sidebar.button("🔍 Analyze", type="primary", use_container_width=True)

    with st.sidebar.expander("🔧 System Status"):
        status = orchestrator.get_system_status()
        st.write("**Components:**")
        for component, info in status.items():
            if component != "config":
                icon = "✅" if info["available"] else "❌"
                st.write(f"{icon} {component.replace('_', ' ').title()}")
        st.write("**API Configuration:**")
        api_status = status["config"]["api_keys_configured"]
        for key, configured in api_status.items():
            icon = "✅" if configured else "❌"
            st.write(f"{icon} {key.replace('_', ' ').title()}")
        if status["config"]["missing_keys"]:
            st.warning(f"Missing API keys: {', '.join(status['config']['missing_keys'])}")

    visible = None
    error = None
    if analyze_button:
        if not symbol:
            error = "Please enter a trading symbol"
        else:
            with st.spinner(f"Analyzing {symbol}... This may take a few moments."):
                started = time.time()
                result = orchestrator.analyze_symbol(
                    symbol, period, interval, render_chart=False
                )
                elapsed = time.time() - started
            visible = record_analysis_attempt(
                st.session_state, symbol, period, interval, result
            )
            if visible is None:
                detail = "Unknown error"
                if isinstance(result, dict):
                    detail = result.get("error", detail)
                error = f"Analysis failed: {detail}"
            else:
                st.success(f"✅ Analysis completed in {elapsed:.1f} seconds")
    else:
        visible = resolve_visible_analysis(st.session_state, symbol, period, interval)

    if error:
        st.error(error)
    if visible:
        render_analysis(visible, symbol)
    elif not error:
        render_welcome()


if __name__ == "__main__":
    main()
