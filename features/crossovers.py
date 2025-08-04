"""
Crossover Signal Generator
Generates all possible 2-4+ MA crossovers across types (SMA, EMA, WMA)
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Set
import yaml
from itertools import combinations


class CrossoverGenerator:
    """
    Generates crossover signals for all possible combinations of moving averages.
    Supports 2-4+ MA crossovers across SMA, EMA, WMA types.
    """
    
    def __init__(self, config_path: str = 'config/settings.yaml'):
        """Initialize with configuration settings."""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.min_crossover_ma = self.config['features']['min_crossover_ma']
        self.max_crossover_ma = self.config['features']['max_crossover_ma']
        
        # MA types to consider for crossovers
        self.ma_types = ['sma', 'ema', 'wma']
    
    def get_ma_features(self, data: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Extract moving average features from data.
        
        Args:
            data: DataFrame with MA features
            
        Returns:
            Dictionary with MA features organized by type
        """
        ma_features = {
            'sma': [],
            'ema': [],
            'wma': []
        }
        
        for col in data.columns:
            for ma_type in self.ma_types:
                if col.startswith(f'{ma_type}_') and not any(suffix in col for suffix in ['_distance', '_z_score', '_signal']):
                    ma_features[ma_type].append(col)
        
        return ma_features
    
    def detect_crossover(self, ma1: pd.Series, ma2: pd.Series) -> pd.Series:
        """
        Detect crossover between two moving averages.
        
        Args:
            ma1: First moving average series
            ma2: Second moving average series
            
        Returns:
            Series with crossover signals (1 for bullish, -1 for bearish, 0 for no crossover)
        """
        # Calculate the difference between MAs
        diff = ma1 - ma2
        
        # Detect crossovers (change in sign of difference)
        crossover = np.zeros(len(diff))
        
        for i in range(1, len(diff)):
            if diff.iloc[i-1] <= 0 and diff.iloc[i] > 0:
                # Bullish crossover (ma1 crosses above ma2)
                crossover.iloc[i] = 1
            elif diff.iloc[i-1] >= 0 and diff.iloc[i] < 0:
                # Bearish crossover (ma1 crosses below ma2)
                crossover.iloc[i] = -1
        
        return pd.Series(crossover, index=ma1.index)
    
    def generate_pairwise_crossovers(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate all pairwise crossover signals.
        
        Args:
            data: DataFrame with MA features
            
        Returns:
            DataFrame with pairwise crossover features added
        """
        result = data.copy()
        ma_features = self.get_ma_features(data)
        
        print("Generating pairwise crossover signals...")
        
        crossover_count = 0
        
        # Generate crossovers within each MA type
        for ma_type, features in ma_features.items():
            if len(features) >= 2:
                # Generate all pairwise combinations
                for ma1, ma2 in combinations(features, 2):
                    if ma1 in data.columns and ma2 in data.columns:
                        crossover_signal = self.detect_crossover(data[ma1], data[ma2])
                        
                        # Create feature names
                        feature_name = f'{ma1}_vs_{ma2}_crossover'
                        
                        result[feature_name] = crossover_signal
                        crossover_count += 1
        
        print(f"Generated {crossover_count} pairwise crossover features")
        return result
    
    def generate_multi_ma_crossovers(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate multi-MA crossover signals (3+ moving averages).
        
        Args:
            data: DataFrame with MA features
            
        Returns:
            DataFrame with multi-MA crossover features added
        """
        result = data.copy()
        ma_features = self.get_ma_features(data)
        
        print("Generating multi-MA crossover signals...")
        
        crossover_count = 0
        
        # Generate crossovers for 3-4 MA combinations
        for ma_type, features in ma_features.items():
            if len(features) >= 3:
                # Generate combinations of 3-4 MAs
                for n in range(3, min(self.max_crossover_ma + 1, len(features) + 1)):
                    for ma_combo in combinations(features, n):
                        if all(ma in data.columns for ma in ma_combo):
                            # Calculate alignment of MAs
                            ma_values = data[list(ma_combo)]
                            
                            # Check if MAs are aligned (all increasing or decreasing)
                            ma_diffs = ma_values.diff()
                            aligned_bullish = (ma_diffs > 0).all(axis=1)
                            aligned_bearish = (ma_diffs < 0).all(axis=1)
                            
                            # Create multi-MA alignment signal
                            feature_name = f"{'_'.join(ma_combo)}_alignment"
                            result[feature_name] = np.where(
                                aligned_bullish, 1,
                                np.where(aligned_bearish, -1, 0)
                            )
                            
                            # Calculate strength of alignment
                            strength_feature = f"{'_'.join(ma_combo)}_alignment_strength"
                            result[strength_feature] = (
                                ma_diffs.abs().mean(axis=1) / ma_values.mean(axis=1) * 100
                            )
                            
                            crossover_count += 2
        
        print(f"Generated {crossover_count} multi-MA crossover features")
        return result
    
    def generate_cross_type_crossovers(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate crossovers between different MA types (SMA vs EMA, etc.).
        
        Args:
            data: DataFrame with MA features
            
        Returns:
            DataFrame with cross-type crossover features added
        """
        result = data.copy()
        ma_features = self.get_ma_features(data)
        
        print("Generating cross-type crossover signals...")
        
        crossover_count = 0
        
        # Generate crossovers between different MA types
        ma_types = list(ma_features.keys())
        
        for i, type1 in enumerate(ma_types):
            for type2 in ma_types[i+1:]:
                features1 = ma_features[type1]
                features2 = ma_features[type2]
                
                # Find matching periods between types
                for feat1 in features1:
                    for feat2 in features2:
                        # Extract period from feature name
                        period1 = feat1.split('_')[-1]
                        period2 = feat2.split('_')[-1]
                        
                        # Only compare MAs with same period
                        if period1 == period2 and feat1 in data.columns and feat2 in data.columns:
                            crossover_signal = self.detect_crossover(data[feat1], data[feat2])
                            
                            feature_name = f'{feat1}_vs_{feat2}_crossover'
                            result[feature_name] = crossover_signal
                            crossover_count += 1
        
        print(f"Generated {crossover_count} cross-type crossover features")
        return result
    
    def calculate_crossover_strength(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate strength and reliability of crossover signals.
        
        Args:
            data: DataFrame with crossover features
            
        Returns:
            DataFrame with crossover strength features added
        """
        result = data.copy()
        
        print("Calculating crossover signal strength...")
        
        # Find all crossover columns
        crossover_cols = [col for col in data.columns if 'crossover' in col]
        
        for col in crossover_cols:
            if col in data.columns:
                # Calculate signal strength based on volume and price movement
                crossover_signal = data[col]
                
                # Strength based on price movement after crossover
                price_change = data['close'].diff(5)  # 5-period forward change
                
                # Calculate average price change after bullish/bearish crossovers
                bullish_crossovers = crossover_signal == 1
                bearish_crossovers = crossover_signal == -1
                
                if bullish_crossovers.sum() > 0:
                    avg_bullish_change = price_change[bullish_crossovers].mean()
                else:
                    avg_bullish_change = 0
                
                if bearish_crossovers.sum() > 0:
                    avg_bearish_change = price_change[bearish_crossovers].mean()
                else:
                    avg_bearish_change = 0
                
                # Create strength feature
                strength_feature = f'{col}_strength'
                result[strength_feature] = np.where(
                    crossover_signal == 1, avg_bullish_change,
                    np.where(crossover_signal == -1, -avg_bearish_change, 0)
                )
                
                # Create reliability feature (based on historical accuracy)
                reliability_feature = f'{col}_reliability'
                result[reliability_feature] = np.where(
                    crossover_signal != 0, 0.5, 0  # Placeholder reliability
                )
        
        return result
    
    def generate_all_crossover_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate all crossover signals (pairwise, multi-MA, cross-type).
        
        Args:
            data: DataFrame with MA features
            
        Returns:
            DataFrame with all crossover features added
        """
        result = data.copy()
        
        print("Generating comprehensive crossover signals...")
        
        # Generate all types of crossovers
        result = self.generate_pairwise_crossovers(result)
        result = self.generate_multi_ma_crossovers(result)
        result = self.generate_cross_type_crossovers(result)
        result = self.calculate_crossover_strength(result)
        
        return result
    
    def get_crossover_features(self, data: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Get organized crossover feature names by type.
        
        Returns:
            Dictionary with feature names organized by type
        """
        features = {
            'pairwise_crossovers': [],
            'multi_ma_crossovers': [],
            'cross_type_crossovers': [],
            'strength_features': []
        }
        
        for col in data.columns:
            if 'crossover' in col and 'vs' in col and 'strength' not in col:
                if '_vs_' in col:
                    features['pairwise_crossovers'].append(col)
                elif len(col.split('_')) > 4:  # Multi-MA features have more parts
                    features['multi_ma_crossovers'].append(col)
                else:
                    features['cross_type_crossovers'].append(col)
            elif 'strength' in col or 'reliability' in col:
                features['strength_features'].append(col)
        
        return features
    
    def get_feature_summary(self, data: pd.DataFrame) -> Dict:
        """
        Get summary of generated crossover features.
        
        Returns:
            Dictionary with feature statistics
        """
        crossover_features = self.get_crossover_features(data)
        
        summary = {
            'total_crossover_features': sum(len(features) for features in crossover_features.values()),
            'pairwise_crossovers': len(crossover_features['pairwise_crossovers']),
            'multi_ma_crossovers': len(crossover_features['multi_ma_crossovers']),
            'cross_type_crossovers': len(crossover_features['cross_type_crossovers']),
            'strength_features': len(crossover_features['strength_features']),
            'min_crossover_ma': self.min_crossover_ma,
            'max_crossover_ma': self.max_crossover_ma
        }
        
        return summary


def main():
    """Test the crossover generator."""
    # Create sample data with MA features
    dates = pd.date_range('2023-01-01', periods=1000, freq='1min')
    sample_data = pd.DataFrame({
        'open': np.random.randn(1000).cumsum() + 100,
        'high': np.random.randn(1000).cumsum() + 102,
        'low': np.random.randn(1000).cumsum() + 98,
        'close': np.random.randn(1000).cumsum() + 100,
        'volume': np.random.randint(1000, 10000, 1000)
    }, index=dates)
    
    # Add sample MA features
    sample_data['sma_10'] = sample_data['close'].rolling(10).mean()
    sample_data['sma_20'] = sample_data['close'].rolling(20).mean()
    sample_data['ema_10'] = sample_data['close'].ewm(span=10).mean()
    sample_data['ema_20'] = sample_data['close'].ewm(span=20).mean()
    
    # Initialize generator
    crossover_gen = CrossoverGenerator()
    
    # Generate all crossover signals
    result = crossover_gen.generate_all_crossover_signals(sample_data)
    
    # Get summary
    summary = crossover_gen.get_feature_summary(result)
    print("\nCrossover Feature Summary:")
    for key, value in summary.items():
        print(f"{key}: {value}")
    
    print(f"\nTotal features: {len(result.columns)}")
    print(f"Sample crossover columns: {[col for col in result.columns if 'crossover' in col][:5]}")


if __name__ == "__main__":
    main()