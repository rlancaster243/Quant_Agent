"""
DecisionAgent - Final Trading Decision Synthesis using Groq LLM
"""
import json
import math
import os
from typing import Any, Dict, Optional, Tuple
from groq import Groq
from .base_agent import BaseAgent

DEFAULT_MODEL = "moonshotai/kimi-k2-instruct-0905"


def _as_finite(value: Any) -> Optional[float]:
    """Return a finite float, or None when the value is missing or non-finite."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _to_float(value: Any, default: float = 0.0) -> float:
    """Coerce LLM-provided numbers (which may arrive as strings or null) to float.

    Non-finite values use the same default as values that cannot be converted.
    """
    number = _as_finite(value)
    return default if number is None else number


def _price_on_side(level: float, current_price: float, *, want_below: bool) -> float:
    """Keep a positive absolute price strictly on the required side of current_price."""
    if level <= 0:
        return 0.0
    on_side = level < current_price if want_below else level > current_price
    return level if on_side else 0.0


def _filter_price_levels(
    decision: str,
    stop: float,
    target: float,
    current_price: Any,
) -> Tuple[float, float]:
    """Apply side checks only for a finite positive reference price on LONG or SHORT.

    HOLD has no required prices. Without a usable reference price, numeric
    coercion from the model is left unchanged.
    """
    price = _as_finite(current_price)
    if price is None or price <= 0 or decision not in ("LONG", "SHORT"):
        return stop, target
    long_side = decision == "LONG"
    return (
        _price_on_side(stop, price, want_below=long_side),
        _price_on_side(target, price, want_below=not long_side),
    )


def _format_confidence(value: Any) -> str:
    """Format a confidence figure. Non-numeric values must not abort the prompt."""
    number = _as_finite(value)
    if number is None:
        return "n/a"
    return f"{number:.2f}"


def _market_context_lines(
    interval: Optional[str],
    horizon: Optional[Any],
    current_price: Any,
    volatility: Any,
    atr: Any,
) -> list:
    """Name the supplied bar context. Omit prices that are not finite."""
    lines = []
    if interval is not None and str(interval).strip():
        lines.append(f"Interval: {str(interval).strip()}")
    if horizon is not None and str(horizon).strip():
        lines.append(f"Horizon: {horizon} bars")
    price = _as_finite(current_price)
    if price is not None:
        lines.append(f"Reference price: {price:.6g}")
    vol = _as_finite(volatility)
    if vol is not None:
        lines.append(f"Volatility (decimal return per bar): {vol:.6g}")
    atr_value = _as_finite(atr)
    if atr_value is not None:
        lines.append(f"ATR (price units): {atr_value:.6g}")
    return lines


class DecisionAgent(BaseAgent):
    """
    DecisionAgent synthesizes information from all other agents to make final trading decisions.
    
    This agent uses the Groq API to process structured inputs from:
    - IndicatorAgent: Technical indicators analysis
    - PatternAgent: Chart patterns and visual analysis
    - TrendAgent: Trend and momentum analysis
    
    Output: Structured trading decision (LONG/SHORT) with justification
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1000,
    ):
        super().__init__("DecisionAgent")
        
        # Initialize Groq client
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("Groq API key is required. Set GROQ_API_KEY environment variable.")
        
        self.client = Groq(api_key=self.api_key)
        self.model = model or DEFAULT_MODEL
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._llm_api_failed = False
        
    def analyze(self, indicator_analysis: Dict[str, Any],
                pattern_analysis: Dict[str, Any],
                trend_analysis: Dict[str, Any],
                symbol: str = "UNKNOWN",
                *,
                interval: Optional[str] = None,
                horizon: Optional[Any] = None,
                current_price: Optional[float] = None,
                volatility: Optional[float] = None,
                atr: Optional[float] = None,
                **kwargs) -> Dict[str, Any]:
        """
        Make final trading decision based on all agent analyses.
        
        Args:
            indicator_analysis: Results from IndicatorAgent
            pattern_analysis: Results from PatternAgent
            trend_analysis: Results from TrendAgent
            symbol: Trading symbol
            interval: Bar size supplied by the caller, such as "1h" or "1d"
            horizon: Decision horizon in bars
            current_price: Reference price used to accept or reject absolute stop and target levels
            volatility: Decimal return per bar
            atr: Average true range in price units
            
        Returns:
            Dict[str, Any]: Final trading decision with justification
        """
        
        # Construct comprehensive prompt
        prompt = self._construct_decision_prompt(
            indicator_analysis,
            pattern_analysis,
            trend_analysis,
            symbol,
            interval=interval,
            horizon=horizon,
            current_price=current_price,
            volatility=volatility,
            atr=atr,
        )
        
        # Get LLM decision
        self._llm_api_failed = False
        llm_response = self._query_llm(prompt)
        
        # Parse and validate response
        decision_result = self._parse_llm_response(llm_response, current_price=current_price)
        if self._llm_api_failed:
            decision_result["status"] = "api_error"
        
        # Add metadata
        decision_result.update({
            'agent': self.name,
            'symbol': symbol,
            'input_analyses': {
                'indicator': indicator_analysis,
                'pattern': pattern_analysis,
                'trend': trend_analysis
            }
        })
        
        self.last_analysis = decision_result
        return decision_result
    
    def _construct_decision_prompt(self, indicator_analysis: Dict, pattern_analysis: Dict,
                                 trend_analysis: Dict, symbol: str,
                                 interval: Optional[str] = None,
                                 horizon: Optional[Any] = None,
                                 current_price: Any = None,
                                 volatility: Any = None,
                                 atr: Any = None) -> str:
        """Construct a comprehensive prompt for the LLM."""
        context_lines = _market_context_lines(
            interval, horizon, current_price, volatility, atr
        )
        context_block = ""
        if context_lines:
            context_block = "=== MARKET CONTEXT ===\n" + "\n".join(context_lines) + "\n\n"

        prompt = f"""You are a professional quantitative trading analyst.
Analyze the following market data for {symbol} and provide a structured trading decision.

=== TECHNICAL INDICATORS ANALYSIS ===
{indicator_analysis.get('summary', 'No indicator analysis available')}

Indicator Forecast: {indicator_analysis.get('forecast', 'Unknown')}
Evidence: {indicator_analysis.get('evidence', 'No evidence')}
Trigger: {indicator_analysis.get('trigger', 'No trigger')}

=== CHART PATTERN ANALYSIS ===
{pattern_analysis.get('pattern_description', 'No pattern analysis available')}

Visual Summary: {pattern_analysis.get('visual_summary', 'No visual summary')}

=== TREND ANALYSIS ===
{trend_analysis.get('summary', 'No trend analysis available')}

Overall Direction: {trend_analysis.get('direction', 'Unknown')}
Confidence: {_format_confidence(trend_analysis.get('confidence', 0))}

{context_block}=== DECISION REQUIREMENTS ===
Based on the above analysis, provide a trading decision following these guidelines:

1. Consider the indicator, pattern, and trend analyses together. Weigh each analysis by how specific and consistent its evidence is. Do not apply a fixed percentage split.

2. Account for risk management:
   - Only recommend LONG or SHORT when the evidence supports it
   - Consider conflicting signals
   - Evaluate volatility when a per-bar figure is provided

3. When a reference price is provided, set stop_loss_suggestion and take_profit_suggestion to absolute prices. For LONG, the stop is below that price and the target is above it. For SHORT, the target is below that price and the stop is above it. Use 0 when a level is not warranted. HOLD does not require either price.

4. Provide clear justification for your decision

Respond ONLY with a valid JSON object in this exact format:
{{
    "decision": "LONG" | "SHORT" | "HOLD",
    "confidence": 0.0-1.0,
    "justification": "Clear explanation of the decision reasoning",
    "risk_level": "LOW" | "MEDIUM" | "HIGH",
    "key_factors": ["factor1", "factor2", "factor3"],
    "stop_loss_suggestion": number,
    "take_profit_suggestion": number
}}

Ensure the JSON is valid and complete."""

        return prompt
    
    def _query_llm(self, prompt: str) -> str:
        """Query the Groq LLM with the constructed prompt."""
        try:
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": "You are a professional quantitative trading analyst. Always respond with valid JSON only."
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"},
            )
            
            return chat_completion.choices[0].message.content
            
        except Exception as e:
            # Fallback response in case of API error
            self._llm_api_failed = True
            return json.dumps({
                "decision": "HOLD",
                "confidence": 0.0,
                "justification": "LLM API error. The model did not return a decision.",
                "risk_level": "HIGH",
                "key_factors": ["API_ERROR"],
                "stop_loss_suggestion": 0,
                "take_profit_suggestion": 0
            })
    
    def _parse_llm_response(self, response: str, current_price: Any = None) -> Dict[str, Any]:
        """Parse and validate the LLM response."""
        text = response if isinstance(response, str) else ""
        try:
            # Models often wrap JSON in markdown fences or add prose around it.
            # Decode the first object so a later brace in that prose is not swallowed.
            start = text.find("{")
            if start < 0:
                raise ValueError("No JSON object found in response")
            decision_data, _end = json.JSONDecoder().raw_decode(text[start:])
            if not isinstance(decision_data, dict):
                raise ValueError("Response JSON is not an object")
            
            # Validate required fields
            required_fields = ["decision", "confidence", "justification", "risk_level"]
            for field in required_fields:
                if field not in decision_data:
                    raise ValueError(f"Missing required field: {field}")
            
            # Validate decision values (case-insensitive)
            decision = str(decision_data["decision"]).strip().upper()
            decision_data["decision"] = decision if decision in ("LONG", "SHORT", "HOLD") else "HOLD"
            
            # Validate confidence range. Non-finite input uses the conversion default.
            decision_data["confidence"] = max(0.0, min(1.0, _to_float(decision_data["confidence"])))
            
            # Validate risk level
            risk = str(decision_data["risk_level"]).strip().upper()
            decision_data["risk_level"] = risk if risk in ("LOW", "MEDIUM", "HIGH") else "MEDIUM"
            
            # Normalize optional fields
            factors = decision_data.get("key_factors") or []
            decision_data["key_factors"] = [str(f) for f in factors] if isinstance(factors, list) else [str(factors)]
            decision_data["stop_loss_suggestion"] = _to_float(decision_data.get("stop_loss_suggestion"))
            decision_data["take_profit_suggestion"] = _to_float(decision_data.get("take_profit_suggestion"))
            (
                decision_data["stop_loss_suggestion"],
                decision_data["take_profit_suggestion"],
            ) = _filter_price_levels(
                decision_data["decision"],
                decision_data["stop_loss_suggestion"],
                decision_data["take_profit_suggestion"],
                current_price,
            )
            decision_data["status"] = "ok"
            
            return decision_data
            
        except (json.JSONDecodeError, ValueError, KeyError, TypeError) as e:
            # Return safe fallback decision
            return {
                "decision": "HOLD",
                "confidence": 0.0,
                "justification": f"Failed to parse LLM response: {str(e)}. Response: {text[:200]}...",
                "risk_level": "HIGH",
                "key_factors": ["PARSING_ERROR"],
                "stop_loss_suggestion": 0,
                "take_profit_suggestion": 0,
                "status": "parse_error",
            }
    
    def get_decision_summary(self) -> str:
        """Get a human-readable summary of the last decision."""
        if not self.last_analysis:
            return "No decision made yet."
        
        decision = self.last_analysis
        summary = f"Trading Decision: {decision['decision']}\n"
        summary += f"Confidence: {decision['confidence']:.1%}\n"
        summary += f"Risk Level: {decision['risk_level']}\n"
        summary += f"Justification: {decision['justification']}\n"
        
        if decision['key_factors']:
            summary += f"Key Factors: {', '.join(decision['key_factors'])}\n"
        
        if decision['stop_loss_suggestion'] > 0:
            summary += f"Suggested Stop Loss: {decision['stop_loss_suggestion']:.2f}\n"
        
        if decision['take_profit_suggestion'] > 0:
            summary += f"Suggested Take Profit: {decision['take_profit_suggestion']:.2f}"
        
        return summary
