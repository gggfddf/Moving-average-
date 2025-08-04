"""
Multi-Timeframe Data Processing
Handles data merging and alignment across all timeframes
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import yaml
from datetime import datetime, timedelta


class MultiTimeframeProcessor:
    """
    Handles multi-timeframe data processing including:
    - Data alignment across timeframes
    - Feature merging from different timeframes
    - Signal combination across timeframes
    """
    
    def __init__(self, config_path: str = 'config/settings.yaml'):
        """Initialize with configuration settings."""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.timeframes = self.config['timeframes']
        self.base_timeframe = self.config['features']['base_timeframe']
        self.resample_method = self.config['features']['resample_method']
    
    def parse_timeframe(self, tf: str) -> timedelta:
        """
        Parse timeframe string into timedelta.
        
        Args:
            tf: Timeframe string (e.g., 'M1', 'H1', 'Daily')
            
        Returns:
            Timedelta object
        """
        tf = tf.upper()
        
        if tf.startswith('M'):
            minutes = int(tf[1:])
            return timedelta(minutes=minutes)
        elif tf.startswith('H'):
            hours = int(tf[1:])
            return timedelta(hours=hours)
        elif tf == 'DAILY':
            return timedelta(days=1)
        elif tf == 'WEEKLY':
            return timedelta(weeks=1)
        elif tf == 'MONTHLY':
            return timedelta(days=30)  # Approximate
        else:
            raise ValueError(f"Unsupported timeframe: {tf}")
    
    def resample_data(self, data: pd.DataFrame, target_tf: str) -> pd.DataFrame:
        """
        Resample data to target timeframe.
        
        Args:
            data: DataFrame with OHLCV data
            target_tf: Target timeframe string
            
        Returns:
            Resampled DataFrame
        """
        if target_tf == self.base_timeframe:
            return data
        
        # Parse target timeframe
        target_delta = self.parse_timeframe(target_tf)
        
        # Determine pandas frequency string
        if target_delta.days >= 1:
            if target_delta.days == 1:
                freq = 'D'
            elif target_delta.days == 7:
                freq = 'W'
            else:
                freq = 'M'
        elif target_delta.seconds >= 3600:
            hours = target_delta.seconds // 3600
            freq = f'{hours}H'
        else:
            minutes = target_delta.seconds // 60
            freq = f'{minutes}T'
        
        # Resample data
        resampled = data.resample(freq).agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        })
        
        return resampled.dropna()
    
    def align_timeframes(self, data_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """
        Align all timeframes to base timeframe.
        
        Args:
            data_dict: Dictionary with timeframe as key and DataFrame as value
            
        Returns:
            Dictionary with aligned DataFrames
        """
        aligned_data = {}
        
        print(f"Aligning timeframes to base timeframe: {self.base_timeframe}")
        
        for tf, data in data_dict.items():
            if tf == self.base_timeframe:
                aligned_data[tf] = data
            else:
                # Resample to base timeframe
                aligned_data[tf] = self.resample_data(data, self.base_timeframe)
                print(f"Resampled {tf} data: {len(data)} -> {len(aligned_data[tf])} rows")
        
        return aligned_data
    
    def merge_multi_timeframe_features(self, data_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Merge features from multiple timeframes into unified dataset.
        
        Args:
            data_dict: Dictionary with aligned DataFrames by timeframe
            
        Returns:
            DataFrame with merged multi-timeframe features
        """
        if not data_dict:
            raise ValueError("No data provided for merging")
        
        # Use base timeframe as primary
        base_tf = self.base_timeframe
        if base_tf not in data_dict:
            base_tf = list(data_dict.keys())[0]
        
        merged_data = data_dict[base_tf].copy()
        
        print("Merging multi-timeframe features...")
        
        for tf, data in data_dict.items():
            if tf == base_tf:
                continue
            
            # Add timeframe prefix to all columns except OHLCV
            ohlcv_cols = ['open', 'high', 'low', 'close', 'volume']
            
            for col in data.columns:
                if col not in ohlcv_cols:
                    new_col = f'{tf}_{col}'
                    merged_data[new_col] = data[col]
        
        print(f"Merged features from {len(data_dict)} timeframes")
        print(f"Total features: {len(merged_data.columns)}")
        
        return merged_data
    
    def create_timeframe_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create signals that combine information across timeframes.
        
        Args:
            data: DataFrame with multi-timeframe features
            
        Returns:
            DataFrame with timeframe combination signals
        """
        result = data.copy()
        
        print("Creating multi-timeframe signals...")
        
        # Find timeframe-specific features
        tf_features = {}
        for col in data.columns:
            for tf in self.timeframes:
                if col.startswith(f'{tf}_'):
                    if tf not in tf_features:
                        tf_features[tf] = []
                    tf_features[tf].append(col)
        
        # Create signals that compare timeframes
        for tf1 in self.timeframes:
            for tf2 in self.timeframes:
                if tf1 >= tf2:
                    continue
                
                # Find common feature types between timeframes
                features1 = tf_features.get(tf1, [])
                features2 = tf_features.get(tf2, [])
                
                # Extract feature types (e.g., 'sma_20', 'ema_10')
                feature_types1 = set([f.split('_', 1)[1] for f in features1 if '_' in f])
                feature_types2 = set([f.split('_', 1)[1] for f in features2 if '_' in f])
                
                common_types = feature_types1.intersection(feature_types2)
                
                for feature_type in common_types:
                    col1 = f'{tf1}_{feature_type}'
                    col2 = f'{tf2}_{feature_type}'
                    
                    if col1 in data.columns and col2 in data.columns:
                        # Create timeframe comparison signals
                        signal_name = f'{tf1}_vs_{tf2}_{feature_type}_signal'
                        
                        # Signal based on alignment between timeframes
                        alignment = np.where(
                            (data[col1] > data[col2]), 1,
                            np.where((data[col1] < data[col2]), -1, 0)
                        )
                        
                        result[signal_name] = alignment
                        
                        # Strength of timeframe alignment
                        strength_name = f'{tf1}_vs_{tf2}_{feature_type}_strength'
                        result[strength_name] = np.abs(data[col1] - data[col2]) / data[col2] * 100
        
        return result
    
    def calculate_timeframe_consensus(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate consensus signals across multiple timeframes.
        
        Args:
            data: DataFrame with multi-timeframe features
            
        Returns:
            DataFrame with consensus signals added
        """
        result = data.copy()
        
        print("Calculating timeframe consensus signals...")
        
        # Find all signal columns
        signal_cols = [col for col in data.columns if 'signal' in col]
        
        # Group signals by feature type
        signal_groups = {}
        for col in signal_cols:
            # Extract feature type from signal name
            parts = col.split('_')
            if len(parts) >= 3:
                feature_type = '_'.join(parts[2:-1])  # Everything between timeframes and 'signal'
                if feature_type not in signal_groups:
                    signal_groups[feature_type] = []
                signal_groups[feature_type].append(col)
        
        # Calculate consensus for each feature type
        for feature_type, signals in signal_groups.items():
            if len(signals) >= 2:
                # Calculate consensus (majority vote)
                signal_data = data[signals].fillna(0)
                
                # Count bullish, bearish, neutral signals
                bullish_count = (signal_data > 0).sum(axis=1)
                bearish_count = (signal_data < 0).sum(axis=1)
                neutral_count = (signal_data == 0).sum(axis=1)
                
                # Determine consensus
                total_signals = len(signals)
                consensus = np.where(
                    bullish_count > total_signals / 2, 1,
                    np.where(bearish_count > total_signals / 2, -1, 0)
                )
                
                result[f'{feature_type}_consensus'] = consensus
                
                # Calculate consensus strength
                max_count = np.maximum(bullish_count, bearish_count)
                consensus_strength = max_count / total_signals
                result[f'{feature_type}_consensus_strength'] = consensus_strength
        
        return result
    
    def get_timeframe_features(self, data: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Get organized timeframe feature names.
        
        Returns:
            Dictionary with feature names organized by timeframe
        """
        features = {}
        
        for tf in self.timeframes:
            features[tf] = [col for col in data.columns if col.startswith(f'{tf}_')]
        
        # Add consensus features
        features['consensus'] = [col for col in data.columns if 'consensus' in col]
        
        return features
    
    def get_feature_summary(self, data: pd.DataFrame) -> Dict:
        """
        Get summary of multi-timeframe features.
        
        Returns:
            Dictionary with feature statistics
        """
        tf_features = self.get_timeframe_features(data)
        
        summary = {
            'total_timeframes': len(self.timeframes),
            'base_timeframe': self.base_timeframe,
            'total_features': len(data.columns)
        }
        
        for tf, features in tf_features.items():
            summary[f'{tf}_features'] = len(features)
        
        return summary


def main():
    """Test the multi-timeframe processor."""
    # Create sample data for different timeframes
    dates = pd.date_range('2023-01-01', periods=1000, freq='1min')
    
    # Base data (M1)
    base_data = pd.DataFrame({
        'open': np.random.randn(1000).cumsum() + 100,
        'high': np.random.randn(1000).cumsum() + 102,
        'low': np.random.randn(1000).cumsum() + 98,
        'close': np.random.randn(1000).cumsum() + 100,
        'volume': np.random.randint(1000, 10000, 1000)
    }, index=dates)
    
    # Add some features
    base_data['sma_20'] = base_data['close'].rolling(20).mean()
    base_data['ema_20'] = base_data['close'].ewm(span=20).mean()
    
    # Create data dictionary
    data_dict = {
        'M1': base_data,
        'M5': base_data.resample('5T').agg({
            'open': 'first', 'high': 'max', 'low': 'min', 
            'close': 'last', 'volume': 'sum'
        }).dropna(),
        'H1': base_data.resample('H').agg({
            'open': 'first', 'high': 'max', 'low': 'min', 
            'close': 'last', 'volume': 'sum'
        }).dropna()
    }
    
    # Add features to other timeframes
    for tf in ['M5', 'H1']:
        data_dict[tf]['sma_20'] = data_dict[tf]['close'].rolling(20).mean()
        data_dict[tf]['ema_20'] = data_dict[tf]['close'].ewm(span=20).mean()
    
    # Initialize processor
    mtf_processor = MultiTimeframeProcessor()
    
    # Align timeframes
    aligned_data = mtf_processor.align_timeframes(data_dict)
    
    # Merge features
    merged_data = mtf_processor.merge_multi_timeframe_features(aligned_data)
    
    # Create timeframe signals
    result = mtf_processor.create_timeframe_signals(merged_data)
    result = mtf_processor.calculate_timeframe_consensus(result)
    
    # Get summary
    summary = mtf_processor.get_feature_summary(result)
    print("\nMulti-Timeframe Feature Summary:")
    for key, value in summary.items():
        print(f"{key}: {value}")
    
    print(f"\nSample columns: {list(result.columns[:10])}")


if __name__ == "__main__":
    main()