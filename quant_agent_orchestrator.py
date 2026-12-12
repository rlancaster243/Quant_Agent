"""
QuantAgent Orchestrator - Main coordination system for all agents
"""
import logging
import math
from typing import Dict, Any, Optional

import pandas as pd

from agents.decision_agent import DecisionAgent
from agents.indicator_agent import IndicatorAgent
from agents.pattern_agent import PatternAgent
from agents.trend_agent import TrendAgent
from utils.config import Config
from utils.data_fetcher import DataFetcher

logger = logging.getLogger(__name__)


class QuantAgentOrchestrator:
    """
    Main orchestrator for the QuantAgent system.
    
    Coordinates data fetching and analysis across all specialized agents:
    - IndicatorAgent: Technical indicators
    - PatternAgent: Chart patterns and visualization
    - TrendAgent: Trend analysis
    - DecisionAgent: Final trading decision synthesis
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the QuantAgent orchestrator.
        
        Args:
            config_path: Path to configuration file (optional)
        """
        # Load configuration
        self.config = Config(config_path)
        
        # Initialize data fetcher
        data_config = self.config.get_data_config()
        self.data_fetcher = DataFetcher(
            cache_enabled=data_config['cache_enabled'],
            cache_duration=data_config['cache_duration']
        )
        
        # Initialize agents
        self.indicator_agent = IndicatorAgent()
        self.pattern_agent = PatternAgent(chart_dir="charts")
        self.trend_agent = TrendAgent()
        
        # Initialize decision agent only if Groq API key is available
        self.decision_agent = None
        if self.config.get('groq_api_key'):
            try:
                llm_config = self.config.get_llm_config()
                self.decision_agent = DecisionAgent(
                    api_key=llm_config['api_key'],
                    model=llm_config['model'],
                    temperature=llm_config['temperature'],
                    max_tokens=llm_config['max_tokens'],
                )
            except Exception:
                logger.exception("Failed to initialize DecisionAgent")
        
        # Analysis cache
        self.last_analysis = None
    
    def analyze_symbol(
        self, symbol: str, period: str = "1y", interval: str = "1d", *, render_chart: bool = True
    ) -> Dict[str, Any]:
        """
        Perform comprehensive analysis of a trading symbol.
        
        Args:
            symbol: Trading symbol (e.g., 'AAPL', 'MSFT')
            period: Data period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')
            interval: Data interval ('1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1d', '5d', '1wk', '1mo', '3mo')
            render_chart: Render the legacy PNG in addition to returning OHLCV data.
            
        Returns:
            Comprehensive analysis results from all agents
        """
        try:
            # Step 1: Fetch market data
            logger.info("Fetching %s bars for %s (%s)", interval, symbol, period)
            data = self.data_fetcher.fetch_data(symbol, period, interval)
            
            if data is None or len(data) < 10:
                return {
                    'success': False,
                    'error': f'Insufficient data for {symbol}. Please check the symbol and try again.',
                    'symbol': symbol
                }
            
            current_price = float(data['Close'].iloc[-1])
            logger.debug("Retrieved %d bars for %s", len(data), symbol)
            
            # Step 2: Run technical indicator analysis
            indicator_analysis = self.indicator_agent.analyze(data)
            
            # Step 3: Run trend analysis
            trend_analysis = self.trend_agent.analyze(data)
            
            # Step 4: Run pattern analysis (with indicator data for enhanced charts)
            pattern_analysis = self.pattern_agent.analyze(
                data,
                symbol=symbol,
                indicators=indicator_analysis.get('indicators', {}),
                render_chart=render_chart,
            )
            
            # Step 5: Run decision analysis (if available)
            if self.decision_agent:
                try:
                    decision_analysis = self.decision_agent.analyze(
                        indicator_analysis=indicator_analysis,
                        pattern_analysis=pattern_analysis,
                        trend_analysis=trend_analysis,
                        symbol=symbol,
                        current_price=current_price,
                        interval=interval,
                        volatility=self._decimal_volatility(pattern_analysis),
                        atr=self._atr_price(indicator_analysis, current_price),
                    )
                except Exception:
                    logger.exception("Decision analysis failed for %s", symbol)
                    decision_analysis = {
                        'decision': 'HOLD',
                        'status': 'error',
                        'confidence': 0.0,
                        'justification': 'Decision analysis failed. The technical analysis is still available.',
                        'risk_level': 'HIGH'
                    }
            else:
                key_configured = bool(self.config.get('groq_api_key'))
                decision_analysis = {
                    'decision': 'HOLD',
                    'status': 'error' if key_configured else 'not_configured',
                    'confidence': 0.0,
                    'justification': (
                        'Could not initialize the decision model.' if key_configured else
                        'Groq API key not configured. Set GROQ_API_KEY to enable the decision model.'
                    ),
                    'risk_level': 'HIGH'
                }
            
            # Step 6: Compile comprehensive results
            analysis_result = {
                'success': True,
                'symbol': symbol,
                'period': period,
                'interval': interval,
                'data_points': len(data),
                'data': data.copy(),
                'data_as_of': data.index[-1],
                'current_price': current_price,
                'price_change': self._percent_change(current_price, float(data['Close'].iloc[-2])),
                'analysis_timestamp': pd.Timestamp.now(tz="UTC").isoformat(),
                
                # Agent results
                'indicator_analysis': indicator_analysis,
                'pattern_analysis': pattern_analysis,
                'trend_analysis': trend_analysis,
                'decision_analysis': decision_analysis,
                
                # Summary
                'summary': self._generate_summary(
                    indicator_analysis, trend_analysis, decision_analysis
                )
            }
            
            # Cache the analysis
            self.last_analysis = analysis_result
            
            logger.info("Analysis completed for %s", symbol)
            return analysis_result
            
        except Exception as e:
            error_result = {
                'success': False,
                'error': f'Analysis failed: {str(e)}',
                'symbol': symbol
            }
            logger.exception("Analysis failed for %s", symbol)
            return error_result
    
    @staticmethod
    def _percent_change(current_price: float, previous_price: float) -> float:
        if not math.isfinite(current_price) or not math.isfinite(previous_price) or previous_price == 0:
            return 0.0
        change = (current_price / previous_price - 1) * 100
        return change if math.isfinite(change) else 0.0

    @staticmethod
    def _decimal_volatility(pattern_analysis: Dict) -> Optional[float]:
        """PatternAgent stores volatility as a percent. The model expects a decimal per bar."""
        raw = (pattern_analysis.get("patterns") or {}).get("volatility")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
            return None
        return float(raw) / 100.0

    @staticmethod
    def _atr_price(indicator_analysis: Dict, current_price: float) -> Optional[float]:
        """Rebuild ATR in price units from the fraction published by IndicatorAgent."""
        raw = (indicator_analysis.get("indicators") or {}).get("atr_pct")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        if not math.isfinite(raw) or not math.isfinite(current_price) or current_price <= 0:
            return None
        atr = float(raw) * float(current_price)
        return atr if math.isfinite(atr) else None

    def _generate_summary(self, indicator_analysis: Dict, trend_analysis: Dict,
                          decision_analysis: Dict) -> Dict[str, Any]:
        """Generate a comprehensive summary of all analyses."""
        
        # Extract key insights
        indicator_forecast = indicator_analysis.get('forecast', 'Unknown')
        trend_direction = trend_analysis.get('direction', 'Unknown')
        trend_confidence = trend_analysis.get('confidence', 0)
        decision = decision_analysis.get('decision', 'HOLD')
        decision_confidence = decision_analysis.get('confidence', 0)
        decision_available = decision_analysis.get('status', 'ok') == 'ok'
        
        # Determine overall sentiment
        bullish_signals = 0
        bearish_signals = 0
        
        if indicator_forecast == 'Bullish':
            bullish_signals += 1
        elif indicator_forecast == 'Bearish':
            bearish_signals += 1
            
        if trend_direction == 'Bullish':
            bullish_signals += 1
        elif trend_direction == 'Bearish':
            bearish_signals += 1
            
        if decision_available and decision == 'LONG':
            bullish_signals += 1
        elif decision_available and decision == 'SHORT':
            bearish_signals += 1
        
        if bullish_signals > bearish_signals:
            overall_sentiment = 'Bullish'
        elif bearish_signals > bullish_signals:
            overall_sentiment = 'Bearish'
        else:
            overall_sentiment = 'Neutral'
        
        # Calculate overall confidence
        overall_confidence = (trend_confidence + decision_confidence) / 2 if decision_available else trend_confidence
        
        return {
            'overall_sentiment': overall_sentiment,
            'overall_confidence': overall_confidence,
            'indicator_forecast': indicator_forecast,
            'trend_direction': trend_direction,
            'final_decision': decision,
            'key_insights': [
                f"Technical indicators suggest {indicator_forecast.lower()} momentum",
                f"Trend analysis shows {trend_direction.lower()} direction (heuristic score {trend_confidence:.1%})",
                f"Model signal: {decision} (model-reported confidence {decision_confidence:.1%})"
                if decision_available else "No model signal available"
            ],
            'risk_assessment': decision_analysis.get('risk_level', 'UNKNOWN')
        }
    
    def get_last_analysis(self) -> Optional[Dict[str, Any]]:
        """Get the results of the last analysis."""
        return self.last_analysis
    
    def validate_symbol(self, symbol: str) -> bool:
        """
        Validate if a symbol can be analyzed.
        
        Args:
            symbol: Trading symbol to validate
            
        Returns:
            True if symbol is valid, False otherwise
        """
        return self.data_fetcher.validate_symbol(symbol)
    
    def get_available_periods(self) -> list:
        """Get list of available data periods."""
        return self.data_fetcher.get_available_periods()
    
    def get_available_intervals(self) -> list:
        """Get list of available data intervals."""
        return self.data_fetcher.get_available_intervals()
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get the status of all system components."""
        return {
            'data_fetcher': {
                'available': True,
                'cache_info': self.data_fetcher.get_cache_info()
            },
            'indicator_agent': {
                'available': True,
                'last_analysis': self.indicator_agent.get_last_analysis() is not None
            },
            'pattern_agent': {
                'available': True,
                'last_analysis': self.pattern_agent.get_last_analysis() is not None
            },
            'trend_agent': {
                'available': True,
                'last_analysis': self.trend_agent.get_last_analysis() is not None
            },
            'decision_agent': {
                'available': self.decision_agent is not None,
                'last_analysis': self.decision_agent.get_last_analysis() is not None if self.decision_agent else False
            },
            'config': {
                'api_keys_configured': self.config.validate_api_keys(),
                'missing_keys': self.config.get_missing_keys()
            }
        }
    
    def clear_cache(self):
        """Clear all cached data."""
        self.data_fetcher.clear_cache()
        self.last_analysis = None
        logger.info("Analysis cache cleared")

