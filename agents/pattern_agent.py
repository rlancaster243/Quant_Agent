"""
PatternAgent - Chart Pattern Recognition
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
import numpy as np
from typing import Dict, Any, List, Tuple
import os
import sys
from .base_agent import BaseAgent

# Add utils to path for importing chart enhancer
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))
from chart_enhancer import ChartEnhancer


class PatternAgent(BaseAgent):
    """
    PatternAgent is responsible for generating candlestick charts and identifying visual patterns.
    
    This agent creates visual representations of price data and identifies:
    - Support and resistance levels
    - Chart patterns (triangles, channels, etc.)
    - Candlestick patterns
    """
    
    def __init__(self, chart_dir: str = "charts"):
        super().__init__("PatternAgent")
        self.chart_dir = chart_dir
        self.chart_enhancer = ChartEnhancer()

    def _ensure_chart_dir(self) -> None:
        """Create the chart directory at render time, not during construction."""
        os.makedirs(self.chart_dir, exist_ok=True)
        
    def analyze(self, data: pd.DataFrame, symbol: str = "UNKNOWN", 
                indicators: Dict[str, Any] = None, render_chart: bool = True,
                **kwargs) -> Dict[str, Any]:
        """
        Generate candlestick chart and analyze visual patterns.
        
        Args:
            data (pd.DataFrame): Market data with OHLCV columns
            symbol (str): Symbol name for chart title
            indicators (Dict): Technical indicators data for enhanced charting
            render_chart (bool): When False, skip directory creation and PNG output.
            
        Returns:
            Dict[str, Any]: Analysis results including chart path and pattern description
        """
        if not self.validate_data(data):
            raise ValueError("Invalid data format. Required columns: Open, High, Low, Close, Volume")
        
        # Analyze patterns
        patterns = self._analyze_patterns(data)
        
        # Calculate support and resistance
        support_resistance = self._calculate_support_resistance(data)
        patterns['support_resistance'] = support_resistance
        
        if render_chart:
            chart_path = self._generate_enhanced_chart(data, symbol, indicators or {}, patterns)
        else:
            chart_path = None
        
        # Generate pattern description
        pattern_description = self._generate_pattern_description(data, patterns, support_resistance)
        
        analysis_result = {
            'agent': self.name,
            'chart_path': chart_path,
            'patterns': patterns,
            'support_resistance': support_resistance,
            'pattern_description': pattern_description,
            'visual_summary': self._get_visual_summary(data, patterns),
            'chart_analysis': self._get_chart_analysis(data, patterns)
        }
        
        self.last_analysis = analysis_result
        return analysis_result
    
    def _generate_enhanced_chart(self, data: pd.DataFrame, symbol: str,
                               indicators: Dict[str, Any], patterns: Dict[str, Any]) -> str:
        """Generate an enhanced candlestick chart using ChartEnhancer."""
        self._ensure_chart_dir()
        chart_filename = f"{symbol.replace('/', '_')}_enhanced_chart.png"
        chart_path = os.path.join(self.chart_dir, chart_filename)
        
        try:
            # Use enhanced charting if indicators are available
            if indicators and any(indicators.values()):
                return self.chart_enhancer.create_enhanced_candlestick_chart(
                    data, symbol, indicators, patterns, chart_path
                )
            else:
                # Fallback to basic chart
                return self._generate_basic_candlestick_chart(data, symbol, chart_path)
        except Exception as e:
            # Fallback to basic chart if enhanced fails
            print(f"Enhanced chart generation failed: {e}, falling back to basic chart")
            return self._generate_basic_candlestick_chart(data, symbol, chart_path)
    
    def _generate_basic_candlestick_chart(self, data: pd.DataFrame, symbol: str, chart_path: str) -> str:
        """Generate a basic candlestick chart (fallback method)."""
        self._ensure_chart_dir()
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), 
                                       gridspec_kw={'height_ratios': [3, 1]})
        
        # Prepare data
        data_copy = data.copy()
        if not isinstance(data_copy.index, pd.DatetimeIndex):
            data_copy.index = pd.to_datetime(data_copy.index)
        
        # Plot candlesticks
        self._plot_candlesticks(ax1, data_copy)
        
        # Add moving averages
        self._add_moving_averages(ax1, data_copy)
        
        # Add support/resistance lines
        support_resistance = self._calculate_support_resistance(data_copy)
        self._add_support_resistance_lines(ax1, data_copy, support_resistance)
        
        # Plot volume
        self._plot_volume(ax2, data_copy)
        
        # Formatting
        ax1.set_title(f'{symbol} - Candlestick Chart with Technical Analysis', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Price', fontsize=12)
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        ax2.set_ylabel('Volume', fontsize=12)
        ax2.set_xlabel('Date', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        # Format x-axis
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return chart_path
    
    def _plot_candlesticks(self, ax, data: pd.DataFrame):
        """Plot candlestick chart."""
        up = data[data['Close'] >= data['Open']]
        down = data[data['Close'] < data['Open']]
        
        # Plot up candles (green)
        ax.bar(up.index, up['Close'] - up['Open'], bottom=up['Open'], 
               color='green', alpha=0.8, width=0.8)
        ax.bar(up.index, up['High'] - up['Close'], bottom=up['Close'], 
               color='green', alpha=0.4, width=0.1)
        ax.bar(up.index, up['Open'] - up['Low'], bottom=up['Low'], 
               color='green', alpha=0.4, width=0.1)
        
        # Plot down candles (red)
        ax.bar(down.index, down['Open'] - down['Close'], bottom=down['Close'], 
               color='red', alpha=0.8, width=0.8)
        ax.bar(down.index, down['High'] - down['Open'], bottom=down['Open'], 
               color='red', alpha=0.4, width=0.1)
        ax.bar(down.index, down['Close'] - down['Low'], bottom=down['Low'], 
               color='red', alpha=0.4, width=0.1)
    
    def _add_moving_averages(self, ax, data: pd.DataFrame):
        """Add moving averages to the chart."""
        # 20-period and 50-period moving averages
        ma20 = data['Close'].rolling(window=20).mean()
        ma50 = data['Close'].rolling(window=50).mean()
        
        ax.plot(data.index, ma20, label='MA20', color='blue', linewidth=1)
        ax.plot(data.index, ma50, label='MA50', color='orange', linewidth=1)
    
    def _add_support_resistance_lines(self, ax, data: pd.DataFrame, support_resistance: Dict):
        """Add support and resistance lines to the chart."""
        if support_resistance['support']:
            ax.axhline(y=support_resistance['support'], color='green', 
                      linestyle='--', alpha=0.7, label=f"Support: {support_resistance['support']:.2f}")
        
        if support_resistance['resistance']:
            ax.axhline(y=support_resistance['resistance'], color='red', 
                      linestyle='--', alpha=0.7, label=f"Resistance: {support_resistance['resistance']:.2f}")
    
    def _plot_volume(self, ax, data: pd.DataFrame):
        """Plot volume bars."""
        colors = ['green' if close >= open_price else 'red' 
                 for close, open_price in zip(data['Close'], data['Open'])]
        ax.bar(data.index, data['Volume'], color=colors, alpha=0.6)
    
    def _analyze_patterns(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze chart patterns."""
        patterns = {
            'trend': self._identify_trend(data),
            'volatility': self._calculate_volatility(data),
            'price_action': self._analyze_price_action(data),
            'pivots': self._find_pivots(data),
            'candlesticks': self._detect_candlesticks(data),
        }
        return patterns

    def _find_pivots(self, data: pd.DataFrame, wing: int = 2) -> Dict[str, List[Dict[str, Any]]]:
        """Swing highs and lows that are strict extrema versus `wing` bars on each side."""
        swing_highs: List[Dict[str, Any]] = []
        swing_lows: List[Dict[str, Any]] = []
        if len(data) < (2 * wing + 1):
            return {"swing_highs": swing_highs, "swing_lows": swing_lows}

        highs = data["High"].to_numpy(dtype=float)
        lows = data["Low"].to_numpy(dtype=float)
        for i in range(wing, len(data) - wing):
            if highs[i] > highs[i - wing:i].max() and highs[i] > highs[i + 1:i + wing + 1].max():
                swing_highs.append({"index": data.index[i], "price": float(highs[i])})
            if lows[i] < lows[i - wing:i].min() and lows[i] < lows[i + 1:i + wing + 1].min():
                swing_lows.append({"index": data.index[i], "price": float(lows[i])})
        return {"swing_highs": swing_highs, "swing_lows": swing_lows}

    def _candle_geometry(self, row: pd.Series) -> Tuple[float, float, float, float]:
        open_ = float(row["Open"])
        high = float(row["High"])
        low = float(row["Low"])
        close = float(row["Close"])
        body = abs(close - open_)
        upper = high - max(open_, close)
        lower = min(open_, close) - low
        span = high - low
        return body, upper, lower, span

    def _is_doji(self, row: pd.Series, max_body_ratio: float = 0.1) -> bool:
        body, _upper, _lower, span = self._candle_geometry(row)
        if span <= 0 or not np.isfinite(span):
            return False
        return body / span <= max_body_ratio

    def _is_hammer(self, row: pd.Series) -> bool:
        body, upper, lower, span = self._candle_geometry(row)
        if span <= 0 or body <= 0 or not np.isfinite(span):
            return False
        return lower >= 2.0 * body and upper <= body

    def _is_bullish_engulfing(self, prev: pd.Series, curr: pd.Series) -> bool:
        prev_open, prev_close = float(prev["Open"]), float(prev["Close"])
        curr_open, curr_close = float(curr["Open"]), float(curr["Close"])
        prev_bearish = prev_close < prev_open
        curr_bullish = curr_close > curr_open
        engulfs = curr_open <= prev_close and curr_close >= prev_open
        return prev_bearish and curr_bullish and engulfs

    def _is_bearish_engulfing(self, prev: pd.Series, curr: pd.Series) -> bool:
        prev_open, prev_close = float(prev["Open"]), float(prev["Close"])
        curr_open, curr_close = float(curr["Open"]), float(curr["Close"])
        prev_bullish = prev_close > prev_open
        curr_bearish = curr_close < curr_open
        engulfs = curr_open >= prev_close and curr_close <= prev_open
        return prev_bullish and curr_bearish and engulfs

    def _detect_candlesticks(self, data: pd.DataFrame) -> Dict[str, List[Any]]:
        """Engulfing, hammer, and doji hits, keyed by the bar where they complete."""
        found: Dict[str, List[Any]] = {
            "bullish_engulfing": [],
            "bearish_engulfing": [],
            "hammer": [],
            "doji": [],
        }
        for i in range(len(data)):
            row = data.iloc[i]
            label = data.index[i]
            if self._is_doji(row):
                found["doji"].append(label)
            if self._is_hammer(row):
                found["hammer"].append(label)
            if i == 0:
                continue
            prev = data.iloc[i - 1]
            if self._is_bullish_engulfing(prev, row):
                found["bullish_engulfing"].append(label)
            if self._is_bearish_engulfing(prev, row):
                found["bearish_engulfing"].append(label)
        return found
    
    def _identify_trend(self, data: pd.DataFrame) -> str:
        """Identify the overall trend."""
        if len(data) < 20:
            return "Insufficient data"
        
        recent_high = data['High'].tail(10).max()
        recent_low = data['Low'].tail(10).min()
        earlier_high = data['High'].head(10).max()
        earlier_low = data['Low'].head(10).min()
        
        if recent_high > earlier_high and recent_low > earlier_low:
            return "Uptrend"
        elif recent_high < earlier_high and recent_low < earlier_low:
            return "Downtrend"
        else:
            return "Sideways"
    
    def _calculate_volatility(self, data: pd.DataFrame) -> float:
        """Calculate price volatility."""
        returns = data['Close'].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        if returns.empty:
            return 0.0
        volatility = float(returns.std() * 100)
        return volatility if np.isfinite(volatility) else 0.0
    
    def _analyze_price_action(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze recent price action."""
        if len(data) < 5:
            return {"pattern": "Insufficient data"}
        
        recent_data = data.tail(5)
        closes = recent_data['Close'].to_numpy(dtype=float)
        
        # Simple pattern recognition
        if all(closes[i] > closes[i-1] for i in range(1, len(closes))):
            pattern = "Strong Bullish"
        elif all(closes[i] < closes[i-1] for i in range(1, len(closes))):
            pattern = "Strong Bearish"
        elif closes[-1] > closes[0]:
            pattern = "Bullish"
        elif closes[-1] < closes[0]:
            pattern = "Bearish"
        else:
            pattern = "Neutral"

        base = float(closes[0])
        if base == 0.0 or not np.isfinite(base):
            price_change = 0.0
        else:
            price_change = ((float(closes[-1]) - base) / base) * 100
            if not np.isfinite(price_change):
                price_change = 0.0
        
        return {
            "pattern": pattern,
            "price_change": price_change
        }
    
    def _calculate_support_resistance(self, data: pd.DataFrame) -> Dict[str, float]:
        """Calculate support and resistance levels."""
        if len(data) < 20:
            return {"support": None, "resistance": None}
        
        # Simple support/resistance calculation using recent highs and lows
        recent_data = data.tail(20)
        
        # Support: lowest low in recent period
        support = recent_data['Low'].min()
        
        # Resistance: highest high in recent period
        resistance = recent_data['High'].max()
        
        return {"support": support, "resistance": resistance}
    
    def _generate_pattern_description(self, data: pd.DataFrame, patterns: Dict, 
                                    support_resistance: Dict) -> str:
        """Generate a textual description of the chart patterns."""
        description = f"Chart Pattern Analysis:\n"
        description += f"- Overall Trend: {patterns['trend']}\n"
        description += f"- Volatility: {patterns['volatility']:.2f}%\n"
        description += f"- Recent Price Action: {patterns['price_action']['pattern']}\n"
        
        if support_resistance['support']:
            description += f"- Support Level: {support_resistance['support']:.2f}\n"
        if support_resistance['resistance']:
            description += f"- Resistance Level: {support_resistance['resistance']:.2f}\n"
        
        current_price = float(data['Close'].iloc[-1])
        support = support_resistance.get('support')
        resistance = support_resistance.get('resistance')
        if support is not None and resistance is not None:
            span = float(resistance) - float(support)
            if span > 0 and np.isfinite(span):
                range_position = ((current_price - float(support)) / span) * 100
                description += f"- Current price is {range_position:.1f}% within the support-resistance range"
            else:
                description += "- Support and resistance are equal"

        candles = patterns.get("candlesticks") or {}
        if candles:
            recent_index = set(data.index[-5:])
            hits = [
                name for name, labels in candles.items()
                if any(label in recent_index for label in labels)
            ]
            description += (
                "\n- Candlestick detections in the last 5 bars: "
                + (", ".join(hits) if hits else "none")
            )
        pivots = patterns.get("pivots") or {}
        if pivots:
            description += (
                f"\n- Swing highs: {len(pivots.get('swing_highs', []))}, "
                f"swing lows: {len(pivots.get('swing_lows', []))}"
            )
        
        return description
    
    def _get_visual_summary(self, data: pd.DataFrame, patterns: Dict) -> str:
        """Generate a visual summary for LLM consumption."""
        summary = f"Visual Chart Summary: "
        summary += f"The chart shows a {patterns['trend'].lower()} pattern with "
        summary += f"{patterns['volatility']:.1f}% volatility. "
        summary += f"Recent price action indicates {patterns['price_action']['pattern'].lower()} momentum."
        
        return summary


    
    def _get_chart_analysis(self, data: pd.DataFrame, patterns: Dict[str, Any]) -> str:
        """Generate detailed chart analysis for LLM consumption."""
        analysis = "Detailed Chart Analysis: "
        
        # Price action analysis
        price_action = patterns.get('price_action', {})
        if price_action:
            pattern_type = price_action.get('pattern', 'Neutral')
            price_change = price_action.get('price_change', 0)
            analysis += f"Recent price action shows {pattern_type.lower()} momentum with {price_change:.2f}% change. "
        
        # Trend analysis
        trend = patterns.get('trend', 'Unknown')
        analysis += f"Overall trend direction is {trend.lower()}. "
        
        # Volatility analysis
        volatility = patterns.get('volatility', 0)
        if volatility > 3:
            vol_desc = "high"
        elif volatility > 1.5:
            vol_desc = "moderate"
        else:
            vol_desc = "low"
        analysis += f"Market volatility is {vol_desc} at {volatility:.2f}%. "
        
        # Support/resistance analysis
        sr = patterns.get('support_resistance', {})
        support = sr.get('support') if isinstance(sr, dict) else None
        resistance = sr.get('resistance') if isinstance(sr, dict) else None
        if support is not None and resistance is not None:
            current_price = float(data['Close'].iloc[-1])
            span = float(resistance) - float(support)
            if span > 0 and float(support) != 0.0 and current_price != 0.0 and np.isfinite(span):
                support_dist = ((current_price - float(support)) / float(support)) * 100
                resistance_dist = ((float(resistance) - current_price) / current_price) * 100
                if np.isfinite(support_dist) and np.isfinite(resistance_dist):
                    analysis += (
                        f"Current price is {support_dist:.1f}% above support and "
                        f"{resistance_dist:.1f}% below resistance."
                    )
            elif span == 0:
                analysis += "Support and resistance are equal."
        
        return analysis

