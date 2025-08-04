"""
Moving Averages Feature Generator
Generates SMA, EMA, and WMA for periods 1-200
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import yaml


class MovingAveragesGenerator:
    """
    Generates Simple, Exponential, and Weighted Moving Averages
    for all periods from 1 to 200 as specified in requirements.
    """
    
    def __init__(self, config_path: str = 'config/settings.yaml'):
        """Initialize with configuration settings."""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.ma_periods = range(
            self.config['ma_periods']['min'],
            self.config['ma_periods']['max'] + 1,
            self.config['ma_periods']['step']
        )
        
        self.features_config = self.config['features']
    
    def calculate_sma(self, data: pd.DataFrame, period: int) -> pd.Series:
        """Calculate Simple Moving Average."""
        return data['close'].rolling(window=period, min_periods=period).mean()
    
    def calculate_ema(self, data: pd.DataFrame, period: int) -> pd.Series:
        """Calculate Exponential Moving Average."""
        return data['close'].ewm(span=period, adjust=False).mean()
    
    def calculate_wma(self, data: pd.DataFrame, period: int) -> pd.Series:
        """Calculate Weighted Moving Average."""
        weights = np.arange(1, period + 1)
        return data['close'].rolling(window=period, min_periods=period).apply(
            lambda x: np.dot(x, weights) / weights.sum(), raw=True
        )
    
    def generate_all_moving_averages(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate all moving averages (SMA, EMA, WMA) for periods 1-200.
        
        Args:
            data: DataFrame with OHLCV data
            
        Returns:
            DataFrame with all moving average features added
        """
        result = data.copy()
        
        print(f"Generating moving averages for periods 1-200...")
        
        for period in self.ma_periods:
            if self.features_config['sma_enabled']:
                result[f'sma_{period}'] = self.calculate_sma(data, period)
            
            if self.features_config['ema_enabled']:
                result[f'ema_{period}'] = self.calculate_ema(data, period)
            
            if self.features_config['wma_enabled']:
                result[f'wma_{period}'] = self.calculate_wma(data, period)
        
        print(f"Generated {len(self.ma_periods) * 3} moving average features")
        return result
    
    def get_ma_features(self, data: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Get organized feature names by type.
        
        Returns:
            Dictionary with feature names organized by MA type
        """
        features = {
            'sma': [],
            'ema': [],
            'wma': []
        }
        
        for period in self.ma_periods:
            if self.features_config['sma_enabled']:
                features['sma'].append(f'sma_{period}')
            if self.features_config['ema_enabled']:
                features['ema'].append(f'ema_{period}')
            if self.features_config['wma_enabled']:
                features['wma'].append(f'wma_{period}')
        
        return features
    
    def calculate_ma_distances(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate price distance from each moving average.
        
        Args:
            data: DataFrame with OHLCV and MA features
            
        Returns:
            DataFrame with distance features added
        """
        result = data.copy()
        ma_features = self.get_ma_features(data)
        
        print("Calculating MA distances...")
        
        for ma_type, features in ma_features.items():
            for feature in features:
                if feature in data.columns:
                    # Distance as percentage
                    result[f'{feature}_distance_pct'] = (
                        (data['close'] - data[feature]) / data[feature] * 100
                    )
                    # Absolute distance
                    result[f'{feature}_distance_abs'] = (
                        data['close'] - data[feature]
                    )
        
        return result
    
    def get_feature_summary(self, data: pd.DataFrame) -> Dict:
        """
        Get summary of generated MA features.
        
        Returns:
            Dictionary with feature statistics
        """
        ma_features = self.get_ma_features(data)
        
        summary = {
            'total_ma_features': sum(len(features) for features in ma_features.values()),
            'sma_count': len(ma_features['sma']),
            'ema_count': len(ma_features['ema']),
            'wma_count': len(ma_features['wma']),
            'periods_range': f"{min(self.ma_periods)}-{max(self.ma_periods)}",
            'distance_features': 0
        }
        
        # Count distance features
        for col in data.columns:
            if 'distance' in col:
                summary['distance_features'] += 1
        
        return summary


def main():
    """Test the moving averages generator."""
    # Create sample data
    dates = pd.date_range('2023-01-01', periods=1000, freq='1min')
    sample_data = pd.DataFrame({
        'open': np.random.randn(1000).cumsum() + 100,
        'high': np.random.randn(1000).cumsum() + 102,
        'low': np.random.randn(1000).cumsum() + 98,
        'close': np.random.randn(1000).cumsum() + 100,
        'volume': np.random.randint(1000, 10000, 1000)
    }, index=dates)
    
    # Initialize generator
    ma_gen = MovingAveragesGenerator()
    
    # Generate all moving averages
    result = ma_gen.generate_all_moving_averages(sample_data)
    
    # Calculate distances
    result = ma_gen.calculate_ma_distances(result)
    
    # Get summary
    summary = ma_gen.get_feature_summary(result)
    print("\nFeature Summary:")
    for key, value in summary.items():
        print(f"{key}: {value}")
    
    print(f"\nTotal features generated: {len(result.columns)}")
    print(f"Sample columns: {list(result.columns[:10])}")


if __name__ == "__main__":
    main()