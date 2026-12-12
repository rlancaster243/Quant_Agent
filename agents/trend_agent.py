"""
TrendAgent - Trend Analysis and Momentum Detection
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
from scipy import stats
from .base_agent import BaseAgent


# Per-bar log-price slope below this is treated as flat. 1e-4 is 0.01% per bar.
_LOG_SLOPE_THRESHOLD = 1e-4


class TrendAgent(BaseAgent):
    """
    TrendAgent is responsible for analyzing trends and momentum across multiple timeframes.
    
    This agent performs:
    - Trend line analysis
    - Momentum calculation
    - Multi-timeframe trend assessment
    - Breakout detection
    """
    
    def __init__(self):
        super().__init__("TrendAgent")
        
    def analyze(self, data: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """
        Analyze trends and momentum in the market data.
        
        Args:
            data (pd.DataFrame): Market data with OHLCV columns
            
        Returns:
            Dict[str, Any]: Comprehensive trend analysis
        """
        if not self.validate_data(data):
            raise ValueError("Invalid data format. Required columns: Open, High, Low, Close, Volume")
        
        # Multi-timeframe trend analysis
        trend_analysis = self._analyze_trends(data)
        
        # Momentum analysis
        momentum_analysis = self._analyze_momentum(data)
        
        # Trend strength calculation
        trend_strength = self._calculate_trend_strength(data)
        
        # Breakout analysis
        breakout_analysis = self._analyze_breakouts(data)
        
        # Generate comprehensive summary
        summary = self._generate_trend_summary(trend_analysis, momentum_analysis, 
                                             trend_strength, breakout_analysis)
        
        analysis_result = {
            'agent': self.name,
            'trend_analysis': trend_analysis,
            'momentum_analysis': momentum_analysis,
            'trend_strength': trend_strength,
            'breakout_analysis': breakout_analysis,
            'summary': summary,
            'direction': self._get_overall_direction(trend_analysis, momentum_analysis),
            'confidence': self._calculate_confidence(trend_analysis, momentum_analysis, trend_strength)
        }
        
        self.last_analysis = analysis_result
        return analysis_result
    
    def _analyze_trends(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze trends across multiple timeframes."""
        trends = {}
        
        # Short-term trend (last 10 periods)
        trends['short_term'] = self._calculate_trend(data.tail(10))
        
        # Medium-term trend (last 20 periods)
        trends['medium_term'] = self._calculate_trend(data.tail(20))
        
        # Long-term trend (all available data)
        trends['long_term'] = self._calculate_trend(data)
        
        return trends
    
    def _calculate_trend(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate trend for a specific timeframe."""
        if len(data) < 3:
            return {"direction": "Insufficient data", "slope": 0, "r_squared": 0}
        
        # Log-price slope is unchanged when the whole path is scaled by a constant.
        prices = data['Close'].to_numpy(dtype=float)
        slope, r_squared = self._scale_invariant_slope(prices)
        
        if slope > _LOG_SLOPE_THRESHOLD:
            direction = "Bullish"
        elif slope < -_LOG_SLOPE_THRESHOLD:
            direction = "Bearish"
        else:
            direction = "Neutral"
        
        return {
            "direction": direction,
            "slope": slope,
            "r_squared": r_squared,
            "strength": self._classify_trend_strength(abs(slope), r_squared)
        }

    def _scale_invariant_slope(self, prices: np.ndarray) -> Tuple[float, float]:
        """Return (per-bar log slope, r²). Dollar slope divided by mean price is the fallback."""
        if len(prices) < 2 or not np.all(np.isfinite(prices)):
            return 0.0, 0.0

        if np.all(prices > 0):
            y = np.log(prices)
        else:
            mean_price = float(np.mean(np.abs(prices)))
            if mean_price == 0.0 or not np.isfinite(mean_price):
                return 0.0, 0.0
            y = prices / mean_price

        if np.allclose(y, y[0]):
            return 0.0, 0.0

        x = np.arange(len(y), dtype=float)
        slope, _intercept, r_value, _p_value, _std_err = stats.linregress(x, y)
        r_squared = r_value ** 2
        if not np.isfinite(slope):
            slope = 0.0
        if not np.isfinite(r_squared):
            r_squared = 0.0
        return float(slope), float(r_squared)
    
    def _classify_trend_strength(self, slope: float, r_squared: float) -> str:
        """Classify the strength of a trend."""
        if r_squared < 0.3:
            return "Weak"
        elif r_squared < 0.6:
            return "Moderate"
        else:
            return "Strong"
    
    def _analyze_momentum(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze price momentum."""
        momentum = {}
        
        # Price momentum (rate of change)
        momentum['price_momentum'] = self._calculate_price_momentum(data)
        
        # Volume momentum
        momentum['volume_momentum'] = self._calculate_volume_momentum(data)
        
        # Acceleration (second derivative of price)
        momentum['acceleration'] = self._calculate_acceleration(data)
        
        return momentum
    
    def _calculate_price_momentum(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate price momentum over different periods."""
        close_prices = data['Close']
        
        momentum_1 = ((close_prices.iloc[-1] - close_prices.iloc[-2]) / close_prices.iloc[-2]) * 100 if len(close_prices) >= 2 else 0
        momentum_5 = ((close_prices.iloc[-1] - close_prices.iloc[-6]) / close_prices.iloc[-6]) * 100 if len(close_prices) >= 6 else 0
        momentum_10 = ((close_prices.iloc[-1] - close_prices.iloc[-11]) / close_prices.iloc[-11]) * 100 if len(close_prices) >= 11 else 0
        
        return {
            "1_period": momentum_1,
            "5_period": momentum_5,
            "10_period": momentum_10,
            "overall": self._classify_momentum(momentum_5)
        }
    
    def _classify_momentum(self, momentum: float) -> str:
        """Classify momentum as strong, moderate, or weak."""
        if abs(momentum) > 5:
            return "Strong " + ("Bullish" if momentum > 0 else "Bearish")
        elif abs(momentum) > 2:
            return "Moderate " + ("Bullish" if momentum > 0 else "Bearish")
        else:
            return "Weak"
    
    def _calculate_volume_momentum(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate volume momentum."""
        if len(data) < 10:
            return {"trend": "Insufficient data", "ratio": 1.0}
        
        recent_volume = data['Volume'].tail(5).mean()
        historical_volume = data['Volume'].head(-5).mean() if len(data) > 10 else recent_volume
        
        volume_ratio = recent_volume / historical_volume if historical_volume > 0 else 1.0
        
        if volume_ratio > 1.5:
            trend = "Increasing"
        elif volume_ratio < 0.7:
            trend = "Decreasing"
        else:
            trend = "Stable"
        
        return {
            "trend": trend,
            "ratio": volume_ratio
        }
    
    def _calculate_acceleration(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate price acceleration (second derivative)."""
        if len(data) < 3:
            return {"value": 0, "direction": "Insufficient data"}
        
        prices = data['Close'].values
        
        # Calculate first derivative (velocity)
        velocity = np.diff(prices)
        
        # Calculate second derivative (acceleration)
        acceleration = np.diff(velocity)
        
        recent_acceleration = acceleration[-1] if len(acceleration) > 0 else 0
        
        if recent_acceleration > 0:
            direction = "Accelerating Up"
        elif recent_acceleration < 0:
            direction = "Accelerating Down"
        else:
            direction = "Constant Velocity"
        
        return {
            "value": recent_acceleration,
            "direction": direction
        }
    
    def _calculate_trend_strength(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate overall trend strength using multiple indicators."""
        if len(data) < 20:
            return {"score": 0, "classification": "Insufficient data"}
        
        # ADX-like calculation (simplified)
        high_low = data['High'] - data['Low']
        high_close = abs(data['High'] - data['Close'].shift(1))
        low_close = abs(data['Low'] - data['Close'].shift(1))
        
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.rolling(window=14).mean()
        
        # Directional movement. DM must keep the price index; a default RangeIndex
        # does not align with ATR and the division collapses to NaN.
        up_move = (data['High'] - data['High'].shift(1)).to_numpy(dtype=float)
        down_move = (data['Low'].shift(1) - data['Low']).to_numpy(dtype=float)
        plus_dm = pd.Series(
            np.nan_to_num(
                np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
                nan=0.0, posinf=0.0, neginf=0.0,
            ),
            index=data.index,
            dtype=float,
        )
        minus_dm = pd.Series(
            np.nan_to_num(
                np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
                nan=0.0, posinf=0.0, neginf=0.0,
            ),
            index=data.index,
            dtype=float,
        )
        
        atr_safe = atr.where(atr > 0)
        plus_di = 100 * (plus_dm.rolling(window=14).mean() / atr_safe)
        minus_di = 100 * (minus_dm.rolling(window=14).mean() / atr_safe)
        di_sum = plus_di + minus_di
        dx = 100 * (plus_di - minus_di).abs() / di_sum.where(di_sum > 0)
        dx = dx.replace([np.inf, -np.inf], np.nan)
        adx = dx.rolling(window=14).mean()
        
        current_adx = adx.iloc[-1] if not adx.empty else 0.0
        if not np.isfinite(current_adx):
            current_adx = 0.0
        else:
            current_adx = float(current_adx)
        
        if current_adx > 50:
            classification = "Very Strong"
        elif current_adx > 25:
            classification = "Strong"
        elif current_adx > 15:
            classification = "Moderate"
        else:
            classification = "Weak"
        
        return {
            "score": current_adx,
            "classification": classification
        }
    
    def _analyze_breakouts(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze potential breakouts from support/resistance levels."""
        # Need the current bar plus the 20 bars before it. Including the current
        # bar makes its own high/low the range, so a close can never break out.
        if len(data) < 21:
            return {"status": "Insufficient data"}
        
        prior = data.iloc[-21:-1]
        support = float(prior['Low'].min())
        resistance = float(prior['High'].max())
        current_price = float(data['Close'].iloc[-1])
        
        breakout_status = "None"
        if np.isfinite(resistance) and current_price > resistance:
            breakout_status = "Resistance Breakout"
        elif np.isfinite(support) and current_price < support:
            breakout_status = "Support Breakdown"
        
        if breakout_status == "Resistance Breakout":
            strength = self._finite_percent(current_price - resistance, resistance)
        elif breakout_status == "Support Breakdown":
            strength = self._finite_percent(support - current_price, support)
        else:
            strength = 0.0
        
        return {
            "status": breakout_status,
            "strength": strength,
            "support_level": support,
            "resistance_level": resistance,
            "current_price": current_price
        }

    def _finite_percent(self, distance: float, level: float) -> float:
        """Percent move versus a level. Zero when the level cannot be a divisor."""
        if not np.isfinite(distance) or not np.isfinite(level) or level == 0.0:
            return 0.0
        strength = (distance / level) * 100.0
        return float(strength) if np.isfinite(strength) else 0.0
    
    def _generate_trend_summary(self, trend_analysis: Dict, momentum_analysis: Dict,
                               trend_strength: Dict, breakout_analysis: Dict) -> str:
        """Generate a comprehensive trend summary."""
        summary = "Trend Analysis Summary:\n"
        
        # Trend directions
        summary += f"- Short-term trend: {trend_analysis['short_term']['direction']} "
        summary += f"({trend_analysis['short_term']['strength']})\n"
        summary += f"- Medium-term trend: {trend_analysis['medium_term']['direction']} "
        summary += f"({trend_analysis['medium_term']['strength']})\n"
        summary += f"- Long-term trend: {trend_analysis['long_term']['direction']} "
        summary += f"({trend_analysis['long_term']['strength']})\n"
        
        # Momentum
        summary += f"- Price momentum: {momentum_analysis['price_momentum']['overall']}\n"
        summary += f"- Volume momentum: {momentum_analysis['volume_momentum']['trend']}\n"
        summary += f"- Price acceleration: {momentum_analysis['acceleration']['direction']}\n"
        
        # Trend strength
        summary += f"- Trend strength: {trend_strength['classification']} "
        summary += f"(Score: {trend_strength['score']:.1f})\n"
        
        # Breakouts
        summary += f"- Breakout status: {breakout_analysis['status']}"
        if breakout_analysis['status'] != "None" and breakout_analysis['status'] != "Insufficient data":
            summary += f" (Strength: {breakout_analysis['strength']:.2f}%)"
        
        return summary
    
    def _get_overall_direction(self, trend_analysis: Dict, momentum_analysis: Dict) -> str:
        """Determine overall trend direction."""
        # Weight different timeframes
        short_weight = 0.5
        medium_weight = 0.3
        long_weight = 0.2
        
        bullish_score = 0
        bearish_score = 0
        
        # Score trends
        for timeframe, weight in [('short_term', short_weight), 
                                 ('medium_term', medium_weight), 
                                 ('long_term', long_weight)]:
            direction = trend_analysis[timeframe]['direction']
            if direction == "Bullish":
                bullish_score += weight
            elif direction == "Bearish":
                bearish_score += weight
        
        # Add momentum score
        momentum = momentum_analysis['price_momentum']['overall']
        if "Bullish" in momentum:
            bullish_score += 0.2
        elif "Bearish" in momentum:
            bearish_score += 0.2
        
        if bullish_score > bearish_score:
            return "Bullish"
        elif bearish_score > bullish_score:
            return "Bearish"
        else:
            return "Neutral"
    
    def _calculate_confidence(self, trend_analysis: Dict, momentum_analysis: Dict,
                            trend_strength: Dict) -> float:
        """Calculate confidence in the trend analysis."""
        confidence_factors = []
        
        # Trend alignment across timeframes
        directions = [trend_analysis[tf]['direction'] for tf in ['short_term', 'medium_term', 'long_term']]
        alignment = len(set(directions))
        if alignment == 1:  # All same direction
            confidence_factors.append(0.4)
        elif alignment == 2:  # Two same, one different
            confidence_factors.append(0.2)
        else:  # All different
            confidence_factors.append(0.0)
        
        # Trend strength. ADX warmup and zero-range bars must not leak NaN/Inf.
        strength = trend_strength['score']
        if not np.isfinite(strength):
            strength = 0.0
        strength_score = min(1.0, max(0.0, float(strength) / 100.0))
        confidence_factors.append(strength_score * 0.3)
        
        # Momentum consistency
        momentum = momentum_analysis['price_momentum']
        period_1 = momentum['1_period']
        period_5 = momentum['5_period']
        if np.isfinite(period_1) and np.isfinite(period_5):
            momentum_consistency = 1 - (abs(period_1 - period_5) / 10)
        else:
            momentum_consistency = 0.0
        confidence_factors.append(max(0.0, momentum_consistency) * 0.3)
        
        total = float(sum(confidence_factors))
        if not np.isfinite(total):
            return 0.0
        return float(min(1.0, max(0.0, total)))

