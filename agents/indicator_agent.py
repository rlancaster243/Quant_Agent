"""
IndicatorAgent - Technical Indicators Analysis
"""
import numpy as np
import pandas as pd
import ta
from typing import Dict, Any, List
from .base_agent import BaseAgent

REGIMES = ("uptrend", "downtrend", "range")


class IndicatorAgent(BaseAgent):
    """
    IndicatorAgent is responsible for calculating and interpreting technical indicators.
    
    Based on the QuantAgent paper, this agent computes:
    - RSI (Relative Strength Index)
    - MACD (Moving Average Convergence Divergence)
    - Rate of Change (RoC)
    - Stochastic Oscillator
    - Williams %R
    """
    
    def __init__(self):
        super().__init__("IndicatorAgent")
        
        # Indicator thresholds for classification
        self.rsi_overbought = 70
        self.rsi_oversold = 30
        self.willr_overbought = -20
        self.willr_oversold = -80
        
    def analyze(self, data: pd.DataFrame, regime: str = "range", **kwargs) -> Dict[str, Any]:
        """
        Calculate technical indicators and classify signals.
        
        Args:
            data (pd.DataFrame): Market data with OHLCV columns
            regime (str): "uptrend", "downtrend", or "range". Default "range" keeps
                contrarian oscillator votes. In an uptrend an overbought oscillator
                confirms bullish; in a downtrend an oversold oscillator confirms bearish.
            
        Returns:
            Dict[str, Any]: Structured analysis with indicators and signals
        """
        if regime not in REGIMES:
            raise ValueError("regime must be 'uptrend', 'downtrend', or 'range'")
        if not self.validate_data(data):
            raise ValueError("Invalid data format. Required columns: Open, High, Low, Close, Volume")
        
        # Calculate technical indicators
        indicators = self._calculate_indicators(data)
        
        # Classify signals
        signals = self._classify_signals(indicators, regime)
        
        # Generate summary
        summary = self._generate_summary(indicators, signals)
        
        analysis_result = {
            'agent': self.name,
            'indicators': indicators,
            'signals': signals,
            'summary': summary,
            'forecast': self._get_forecast(signals),
            'evidence': self._get_evidence(indicators, signals),
            'trigger': self._get_trigger(signals)
        }
        
        self.last_analysis = analysis_result
        return analysis_result
    
    def _calculate_indicators(self, data: pd.DataFrame) -> Dict[str, float]:
        """Calculate all technical indicators using ta library."""
        
        # RSI (14-period)
        rsi = ta.momentum.RSIIndicator(data['Close'], window=14)
        rsi_series = rsi.rsi()
        
        # MACD
        macd = ta.trend.MACD(data['Close'])
        macd_hist = macd.macd_diff()
        
        # Rate of Change (10-period)
        roc = ta.momentum.ROCIndicator(data['Close'], window=10)
        
        # Stochastic Oscillator
        stoch = ta.momentum.StochasticOscillator(data['High'], data['Low'], data['Close'])
        
        # Williams %R
        willr = ta.momentum.WilliamsRIndicator(data['High'], data['Low'], data['Close'])

        atr = ta.volatility.AverageTrueRange(
            data['High'], data['Low'], data['Close'], window=14
        ).average_true_range()
        close = float(data['Close'].iloc[-1]) if len(data) else 0.0
        
        return {
            'rsi': self._last_finite(rsi_series, 50.0),
            'macd_line': self._last_finite(macd.macd(), 0.0),
            'macd_signal': self._last_finite(macd.macd_signal(), 0.0),
            'macd_histogram': self._last_finite(macd_hist, 0.0),
            'roc': self._last_finite(roc.roc(), 0.0),
            'stoch_k': self._last_finite(stoch.stoch(), 50.0),
            'stoch_d': self._last_finite(stoch.stoch_signal(), 50.0),
            'willr': self._last_finite(willr.williams_r(), -50.0),
            'atr_pct': self._as_fraction(self._last_raw(atr), close),
            'rsi_slope': self._series_slope(rsi_series),
            'macd_histogram_pct': self._as_fraction(self._last_raw(macd_hist), close),
        }

    def _last_raw(self, series: pd.Series) -> float:
        if series is None or len(series) == 0:
            return np.nan
        return series.iloc[-1]

    def _last_finite(self, series: pd.Series, default: float) -> float:
        value = self._last_raw(series)
        if not np.isfinite(value):
            return float(default)
        return float(value)

    def _as_fraction(self, value: float, price: float) -> float:
        """Express a price-scaled indicator as a fraction of price."""
        if not np.isfinite(value) or not np.isfinite(price) or price == 0.0:
            return 0.0
        fraction = float(value) / float(price)
        return fraction if np.isfinite(fraction) else 0.0

    def _series_slope(self, series: pd.Series, window: int = 5) -> float:
        """Ordinary least-squares slope of the last `window` finite observations."""
        if series is None or len(series) == 0:
            return 0.0
        values = pd.Series(series, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
        if len(values) < 2:
            return 0.0
        y = values.tail(window).to_numpy(dtype=float)
        x = np.arange(len(y), dtype=float)
        centered = x - x.mean()
        denom = float(np.dot(centered, centered))
        if denom == 0.0:
            return 0.0
        slope = float(np.dot(centered, y - y.mean()) / denom)
        return slope if np.isfinite(slope) else 0.0
    
    def _classify_signals(self, indicators: Dict[str, float], regime: str = "range") -> Dict[str, str]:
        """Classify each indicator as Bullish, Bearish, or Neutral."""
        signals = {}
        
        # RSI classification. Range mode fades extremes; a trend confirms them.
        signals['rsi'] = self._oscillator_signal(
            indicators['rsi'] > self.rsi_overbought,
            indicators['rsi'] < self.rsi_oversold,
            regime,
        )
        
        # MACD classification
        if indicators['macd_line'] > indicators['macd_signal']:
            signals['macd'] = 'Bullish'
        elif indicators['macd_line'] < indicators['macd_signal']:
            signals['macd'] = 'Bearish'
        else:
            signals['macd'] = 'Neutral'
        
        # Rate of Change classification
        if indicators['roc'] > 2:
            signals['roc'] = 'Bullish'
        elif indicators['roc'] < -2:
            signals['roc'] = 'Bearish'
        else:
            signals['roc'] = 'Neutral'
        
        # Stochastic classification
        signals['stoch'] = self._oscillator_signal(
            indicators['stoch_k'] > 80,
            indicators['stoch_k'] < 20,
            regime,
        )
        
        # Williams %R classification
        signals['willr'] = self._oscillator_signal(
            indicators['willr'] > self.willr_overbought,
            indicators['willr'] < self.willr_oversold,
            regime,
        )
        
        return signals

    def _oscillator_signal(self, is_overbought: bool, is_oversold: bool, regime: str) -> str:
        """Map an oscillator extreme to a vote.

        Mid-range readings stay neutral in every regime. Range mode is contrarian.
        An uptrend treats overbought as bullish confirmation; a downtrend treats
        oversold as bearish confirmation. The opposite extreme keeps the contrarian
        vote, which already agrees with that trend.
        """
        if regime == "range":
            if is_overbought:
                return "Bearish"
            if is_oversold:
                return "Bullish"
            return "Neutral"
        if regime == "uptrend":
            if is_overbought:
                return "Bullish"
            if is_oversold:
                return "Bullish"
            return "Neutral"
        if regime == "downtrend":
            if is_oversold:
                return "Bearish"
            if is_overbought:
                return "Bearish"
            return "Neutral"
        raise ValueError("regime must be 'uptrend', 'downtrend', or 'range'")
    
    def _generate_summary(self, indicators: Dict[str, float], signals: Dict[str, str]) -> str:
        """Generate a human-readable summary of the technical analysis."""
        bullish_count = sum(1 for signal in signals.values() if signal == 'Bullish')
        bearish_count = sum(1 for signal in signals.values() if signal == 'Bearish')
        neutral_count = sum(1 for signal in signals.values() if signal == 'Neutral')
        
        summary = f"Technical Analysis Summary:\n"
        summary += f"- RSI ({indicators['rsi']:.2f}): {signals['rsi']}\n"
        summary += f"- MACD ({indicators['macd_line']:.4f}): {signals['macd']}\n"
        summary += f"- Rate of Change ({indicators['roc']:.2f}%): {signals['roc']}\n"
        summary += f"- Stochastic ({indicators['stoch_k']:.2f}): {signals['stoch']}\n"
        summary += f"- Williams %R ({indicators['willr']:.2f}): {signals['willr']}\n\n"
        summary += f"Signal Distribution: {bullish_count} Bullish, {bearish_count} Bearish, {neutral_count} Neutral"
        
        return summary
    
    def _get_forecast(self, signals: Dict[str, str]) -> str:
        """Generate a forecast based on signal consensus."""
        bullish_count = sum(1 for signal in signals.values() if signal == 'Bullish')
        bearish_count = sum(1 for signal in signals.values() if signal == 'Bearish')
        
        if bullish_count > bearish_count:
            return "Bullish"
        elif bearish_count > bullish_count:
            return "Bearish"
        else:
            return "Neutral"
    
    def _get_evidence(self, indicators: Dict[str, float], signals: Dict[str, str]) -> str:
        """Provide evidence for the forecast."""
        evidence_points = []
        
        for indicator, signal in signals.items():
            if signal != 'Neutral':
                value = indicators.get(indicator, indicators.get(f"{indicator}_line", 0))
                evidence_points.append(f"{indicator.upper()}: {signal} ({value:.2f})")
        
        return "; ".join(evidence_points) if evidence_points else "Mixed signals with no clear direction"
    
    def _get_trigger(self, signals: Dict[str, str]) -> str:
        """Identify potential trigger conditions."""
        triggers = []
        
        if signals['rsi'] in ['Bullish', 'Bearish']:
            triggers.append(f"RSI {signals['rsi'].lower()} condition")
        
        if signals['macd'] in ['Bullish', 'Bearish']:
            triggers.append(f"MACD {signals['macd'].lower()} crossover")
        
        return "; ".join(triggers) if triggers else "No clear trigger identified"

