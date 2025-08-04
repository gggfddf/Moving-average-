"""
Mean Reversion Feature Generator
Calculates reversion signals, z-scores, and momentum divergence
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import yaml
from scipy import stats


class MeanReversionGenerator:
    """
    Generates mean reversion indicators including:
    - Price distance from moving averages
    - Z-score deviations
    - Momentum divergence flags
    - Reversion probability estimates
    """
    
    def __init__(self, config_path: str = 'config/settings.yaml'):
        """Initialize with configuration settings."""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.z_score_threshold = self.config['features']['z_score_threshold']
        self.momentum_lookback = self.config['features']['momentum_lookback']
    
    def calculate_z_scores(self, data: pd.DataFrame, ma_features: List[str]) -> pd.DataFrame:
        """
        Calculate z-scores for price deviation from each moving average.
        
        Args:
            data: DataFrame with OHLCV and MA features
            ma_features: List of moving average feature names
            
        Returns:
            DataFrame with z-score features added
        """
        result = data.copy()
        
        print("Calculating z-scores for mean reversion...")
        
        for ma_feature in ma_features:
            if ma_feature in data.columns:
                # Calculate rolling z-score of price deviation from MA
                price_deviation = data['close'] - data[ma_feature]
                
                # Use rolling window for z-score calculation
                rolling_mean = price_deviation.rolling(window=20, min_periods=20).mean()
                rolling_std = price_deviation.rolling(window=20, min_periods=20).std()
                
                z_score = (price_deviation - rolling_mean) / rolling_std
                result[f'{ma_feature}_z_score'] = z_score
                
                # Create binary flags for extreme deviations
                result[f'{ma_feature}_extreme_deviation'] = (
                    np.abs(z_score) > self.z_score_threshold
                ).astype(int)
        
        return result
    
    def detect_momentum_divergence(self, data: pd.DataFrame, ma_features: List[str]) -> pd.DataFrame:
        """
        Detect momentum divergence between price and moving averages.
        
        Args:
            data: DataFrame with OHLCV and MA features
            ma_features: List of moving average feature names
            
        Returns:
            DataFrame with momentum divergence features added
        """
        result = data.copy()
        
        print("Detecting momentum divergence patterns...")
        
        for ma_feature in ma_features:
            if ma_feature in data.columns:
                # Calculate momentum for price and MA
                price_momentum = data['close'].diff(self.momentum_lookback)
                ma_momentum = data[ma_feature].diff(self.momentum_lookback)
                
                # Detect divergence (price and MA moving in opposite directions)
                divergence = (
                    (price_momentum > 0) & (ma_momentum < 0) |
                    (price_momentum < 0) & (ma_momentum > 0)
                ).astype(int)
                
                result[f'{ma_feature}_momentum_divergence'] = divergence
                
                # Calculate divergence strength
                momentum_ratio = np.abs(price_momentum) / (np.abs(ma_momentum) + 1e-8)
                result[f'{ma_feature}_divergence_strength'] = momentum_ratio
        
        return result
    
    def estimate_reversion_probability(self, data: pd.DataFrame, ma_features: List[str]) -> pd.DataFrame:
        """
        Estimate probability of mean reversion based on statistical modeling.
        
        Args:
            data: DataFrame with OHLCV and MA features
            ma_features: List of moving average feature names
            
        Returns:
            DataFrame with reversion probability features added
        """
        result = data.copy()
        
        print("Estimating reversion probabilities...")
        
        for ma_feature in ma_features:
            if ma_feature in data.columns:
                # Calculate distance from MA
                distance = (data['close'] - data[ma_feature]) / data[ma_feature]
                
                # Use rolling statistics to estimate reversion probability
                rolling_mean = distance.rolling(window=50, min_periods=50).mean()
                rolling_std = distance.rolling(window=50, min_periods=50).std()
                
                # Calculate probability using normal distribution assumption
                z_score = (distance - rolling_mean) / (rolling_std + 1e-8)
                
                # Probability of reversion (inverse of current deviation)
                reversion_prob = 1 - stats.norm.cdf(np.abs(z_score))
                
                result[f'{ma_feature}_reversion_probability'] = reversion_prob
                
                # Create high-probability reversion signals
                result[f'{ma_feature}_high_prob_reversion'] = (
                    reversion_prob > 0.7
                ).astype(int)
        
        return result
    
    def calculate_reversion_signals(self, data: pd.DataFrame, ma_features: List[str]) -> pd.DataFrame:
        """
        Generate comprehensive reversion signals combining all indicators.
        
        Args:
            data: DataFrame with OHLCV and MA features
            ma_features: List of moving average feature names
            
        Returns:
            DataFrame with combined reversion signals
        """
        result = data.copy()
        
        print("Generating combined reversion signals...")
        
        # Calculate all reversion indicators
        result = self.calculate_z_scores(result, ma_features)
        result = self.detect_momentum_divergence(result, ma_features)
        result = self.estimate_reversion_probability(result, ma_features)
        
        # Create combined reversion signal
        for ma_feature in ma_features:
            if ma_feature in data.columns:
                # Combine multiple indicators for stronger signals
                z_score_col = f'{ma_feature}_z_score'
                divergence_col = f'{ma_feature}_momentum_divergence'
                prob_col = f'{ma_feature}_reversion_probability'
                
                if all(col in result.columns for col in [z_score_col, divergence_col, prob_col]):
                    # Strong reversion signal when multiple conditions align
                    strong_signal = (
                        (np.abs(result[z_score_col]) > self.z_score_threshold) &
                        (result[divergence_col] == 1) &
                        (result[prob_col] > 0.6)
                    ).astype(int)
                    
                    result[f'{ma_feature}_strong_reversion_signal'] = strong_signal
                    
                    # Calculate signal strength (0-1)
                    signal_strength = (
                        np.abs(result[z_score_col]) / self.z_score_threshold * 0.4 +
                        result[divergence_col] * 0.3 +
                        result[prob_col] * 0.3
                    )
                    
                    result[f'{ma_feature}_signal_strength'] = np.clip(signal_strength, 0, 1)
        
        return result
    
    def get_reversion_features(self, data: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Get organized reversion feature names by type.
        
        Returns:
            Dictionary with feature names organized by type
        """
        features = {
            'z_scores': [],
            'divergence': [],
            'probability': [],
            'signals': []
        }
        
        for col in data.columns:
            if 'z_score' in col and 'extreme' not in col:
                features['z_scores'].append(col)
            elif 'divergence' in col:
                features['divergence'].append(col)
            elif 'probability' in col:
                features['probability'].append(col)
            elif 'signal' in col:
                features['signals'].append(col)
        
        return features
    
    def get_feature_summary(self, data: pd.DataFrame) -> Dict:
        """
        Get summary of generated reversion features.
        
        Returns:
            Dictionary with feature statistics
        """
        reversion_features = self.get_reversion_features(data)
        
        summary = {
            'total_reversion_features': sum(len(features) for features in reversion_features.values()),
            'z_score_features': len(reversion_features['z_scores']),
            'divergence_features': len(reversion_features['divergence']),
            'probability_features': len(reversion_features['probability']),
            'signal_features': len(reversion_features['signals']),
            'z_score_threshold': self.z_score_threshold,
            'momentum_lookback': self.momentum_lookback
        }
        
        return summary


def main():
    """Test the mean reversion generator."""
    # Create sample data with MA features
    dates = pd.date_range('2023-01-01', periods=1000, freq='1min')
    sample_data = pd.DataFrame({
        'open': np.random.randn(1000).cumsum() + 100,
        'high': np.random.randn(1000).cumsum() + 102,
        'low': np.random.randn(1000).cumsum() + 98,
        'close': np.random.randn(1000).cumsum() + 100,
        'volume': np.random.randint(1000, 10000, 1000)
    }, index=dates)
    
    # Add some sample MA features
    sample_data['sma_20'] = sample_data['close'].rolling(20).mean()
    sample_data['ema_20'] = sample_data['close'].ewm(span=20).mean()
    
    # Initialize generator
    reversion_gen = MeanReversionGenerator()
    
    # Generate reversion features
    ma_features = ['sma_20', 'ema_20']
    result = reversion_gen.calculate_reversion_signals(sample_data, ma_features)
    
    # Get summary
    summary = reversion_gen.get_feature_summary(result)
    print("\nReversion Feature Summary:")
    for key, value in summary.items():
        print(f"{key}: {value}")
    
    print(f"\nTotal features: {len(result.columns)}")
    print(f"Sample reversion columns: {[col for col in result.columns if 'reversion' in col or 'z_score' in col][:5]}")


if __name__ == "__main__":
    main()