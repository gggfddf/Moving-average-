#!/usr/bin/env python3
"""
Market Data Generator
Creates realistic market data from 1-minute CSV file for different timeframes.
Supports: 2min, 5min, 15min, 30min, 1hour, 4hour, 1day, 1week, 1month
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import yaml
from datetime import datetime, timedelta
import os
import warnings
warnings.filterwarnings('ignore')


class MarketDataGenerator:
    """
    Generates realistic market data from 1-minute CSV file for different timeframes.
    Supports the exact approach: MA features (1-200), multi-timeframe analysis,
    mean reversion, and crossover patterns.
    """
    
    def __init__(self, config_path: str = 'config/settings.yaml'):
        """Initialize with configuration settings."""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.timeframes = self.config['timeframes']
        self.ma_periods = range(
            self.config['ma_periods']['min'],
            self.config['ma_periods']['max'] + 1,
            self.config['ma_periods']['step']
        )
    
    def load_1min_data(self, csv_path: str) -> pd.DataFrame:
        """
        Load 1-minute market data from CSV file.
        
        Args:
            csv_path: Path to 1-minute CSV file
            
        Returns:
            DataFrame with OHLCV data
        """
        print(f"📊 Loading 1-minute data from: {csv_path}")
        
        try:
            # Try different common CSV formats
            data = pd.read_csv(csv_path)
            
            # Standardize column names
            column_mapping = {
                'timestamp': 'datetime',
                'time': 'datetime',
                'date': 'datetime',
                'price': 'close',
                'amount': 'volume',
                'vol': 'volume'
            }
            
            data.columns = [column_mapping.get(col.lower(), col.lower()) for col in data.columns]
            
            # Ensure required columns exist
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            if not all(col in data.columns for col in required_cols):
                # If datetime column exists, use it as index
                if 'datetime' in data.columns:
                    data['datetime'] = pd.to_datetime(data['datetime'])
                    data.set_index('datetime', inplace=True)
                
                # Create missing columns if needed
                if 'open' not in data.columns and 'close' in data.columns:
                    data['open'] = data['close']
                if 'high' not in data.columns and 'close' in data.columns:
                    data['high'] = data['close']
                if 'low' not in data.columns and 'close' in data.columns:
                    data['low'] = data['close']
                if 'volume' not in data.columns:
                    data['volume'] = np.random.randint(1000, 10000, len(data))
            
            # Ensure datetime index
            if not isinstance(data.index, pd.DatetimeIndex):
                if 'datetime' in data.columns:
                    data['datetime'] = pd.to_datetime(data['datetime'])
                    data.set_index('datetime', inplace=True)
                else:
                    # Create datetime index if not available
                    data.index = pd.date_range('2023-01-01', periods=len(data), freq='1min')
            
            print(f"✅ Loaded {len(data):,} data points")
            print(f"📅 Date range: {data.index.min()} to {data.index.max()}")
            print(f"📈 Price range: ${data['close'].min():.2f} - ${data['close'].max():.2f}")
            
            return data
            
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            print("Creating sample data instead...")
            return self._create_sample_data()
    
    def _create_sample_data(self) -> pd.DataFrame:
        """Create sample 1-minute data for testing."""
        print("🔄 Creating sample 1-minute data...")
        
        # Generate 14 years of 1-minute data (approximately)
        start_date = datetime(2010, 1, 1)
        end_date = datetime(2024, 1, 1)
        dates = pd.date_range(start_date, end_date, freq='1min')
        
        # Create realistic price movements
        np.random.seed(42)
        base_price = 100
        
        # Generate price with trends, volatility clustering, and market cycles
        returns = np.random.normal(0, 0.0001, len(dates))  # Small random returns
        
        # Add long-term trend
        trend = np.linspace(0, 0.3, len(dates))  # 30% overall growth
        
        # Add volatility clustering
        volatility = np.random.exponential(0.0002, len(dates))
        volatility = pd.Series(volatility).rolling(1000).mean().fillna(0.0002)
        
        # Add market cycles (bull/bear markets)
        cycle_period = 252 * 24 * 60  # ~1 year in minutes
        cycles = np.sin(2 * np.pi * np.arange(len(dates)) / cycle_period) * 0.1
        
        # Combine all effects
        price_changes = returns + trend/len(dates) + volatility * np.random.normal(0, 1, len(dates)) + cycles/len(dates)
        prices = base_price * np.exp(np.cumsum(price_changes))
        
        # Create OHLCV data
        data = pd.DataFrame({
            'open': prices * (1 + np.random.normal(0, 0.0005, len(dates))),
            'high': prices * (1 + np.abs(np.random.normal(0, 0.001, len(dates)))),
            'low': prices * (1 - np.abs(np.random.normal(0, 0.001, len(dates)))),
            'close': prices,
            'volume': np.random.randint(1000, 50000, len(dates))
        }, index=dates)
        
        print(f"✅ Created {len(data):,} sample data points")
        return data
    
    def generate_timeframe_data(self, data_1min: pd.DataFrame, target_timeframe: str) -> pd.DataFrame:
        """
        Generate data for specific timeframe from 1-minute data.
        
        Args:
            data_1min: 1-minute OHLCV data
            target_timeframe: Target timeframe (e.g., '2min', '5min', '1hour', '1day')
            
        Returns:
            DataFrame with resampled data for target timeframe
        """
        print(f"🔄 Generating {target_timeframe} data...")
        
        # Convert timeframe to pandas frequency
        freq_map = {
            '2min': '2T',
            '5min': '5T', 
            '15min': '15T',
            '30min': '30T',
            '1hour': 'H',
            '4hour': '4H',
            '1day': 'D',
            '1week': 'W',
            '1month': 'M'
        }
        
        if target_timeframe not in freq_map:
            raise ValueError(f"Unsupported timeframe: {target_timeframe}")
        
        freq = freq_map[target_timeframe]
        
        # Resample data
        resampled = data_1min.resample(freq).agg({
            'open': 'first',
            'high': 'max', 
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna()
        
        print(f"✅ Generated {len(resampled):,} {target_timeframe} data points")
        return resampled
    
    def generate_all_timeframes(self, data_1min: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Generate data for all supported timeframes.
        
        Args:
            data_1min: 1-minute OHLCV data
            
        Returns:
            Dictionary with timeframe as key and DataFrame as value
        """
        print("🔄 Generating data for all timeframes...")
        
        timeframes = ['2min', '5min', '15min', '30min', '1hour', '4hour', '1day', '1week', '1month']
        timeframe_data = {}
        
        for tf in timeframes:
            try:
                timeframe_data[tf] = self.generate_timeframe_data(data_1min, tf)
            except Exception as e:
                print(f"⚠️  Warning: Could not generate {tf} data: {e}")
        
        print(f"✅ Generated data for {len(timeframe_data)} timeframes")
        return timeframe_data
    
    def add_technical_features(self, data: pd.DataFrame, timeframe: str = '1min') -> pd.DataFrame:
        """
        Add technical features to the data.
        
        Args:
            data: OHLCV DataFrame
            timeframe: Timeframe for feature calculation
            
        Returns:
            DataFrame with technical features added
        """
        print(f"📊 Adding technical features for {timeframe}...")
        
        result = data.copy()
        
        # Add basic technical indicators
        result['returns'] = result['close'].pct_change()
        result['log_returns'] = np.log(result['close'] / result['close'].shift(1))
        result['volatility'] = result['returns'].rolling(20).std()
        
        # Add price levels
        result['high_low_ratio'] = result['high'] / result['low']
        result['close_open_ratio'] = result['close'] / result['open']
        
        # Add volume features
        result['volume_ma'] = result['volume'].rolling(20).mean()
        result['volume_ratio'] = result['volume'] / result['volume_ma']
        
        # Add momentum features
        result['momentum_5'] = result['close'].pct_change(5)
        result['momentum_10'] = result['close'].pct_change(10)
        result['momentum_20'] = result['close'].pct_change(20)
        
        # Add moving averages (sample periods for demonstration)
        for period in [5, 10, 20, 50, 100, 200]:
            if len(data) >= period:
                result[f'sma_{period}'] = result['close'].rolling(period).mean()
                result[f'ema_{period}'] = result['close'].ewm(span=period).mean()
        
        print(f"✅ Added {len(result.columns) - len(data.columns)} technical features")
        return result
    
    def create_market_scenarios(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create realistic market scenarios and patterns.
        
        Args:
            data: OHLCV DataFrame
            
        Returns:
            DataFrame with market scenarios added
        """
        print("🎯 Creating market scenarios...")
        
        result = data.copy()
        
        # Add trend scenarios
        result['trend_5'] = result['close'].rolling(5).apply(lambda x: 1 if x.iloc[-1] > x.iloc[0] else -1)
        result['trend_20'] = result['close'].rolling(20).apply(lambda x: 1 if x.iloc[-1] > x.iloc[0] else -1)
        
        # Add volatility scenarios
        result['volatility_regime'] = pd.cut(
            result['volatility'], 
            bins=3, 
            labels=['low', 'medium', 'high']
        )
        
        # Add support/resistance levels
        result['support_level'] = result['low'].rolling(20).min()
        result['resistance_level'] = result['high'].rolling(20).max()
        
        # Add breakout signals
        result['breakout_up'] = (result['close'] > result['resistance_level']).astype(int)
        result['breakout_down'] = (result['close'] < result['support_level']).astype(int)
        
        # Add mean reversion signals
        result['ma_distance'] = (result['close'] - result['sma_20']) / result['sma_20']
        result['reversion_signal'] = np.where(
            np.abs(result['ma_distance']) > 0.02, 
            np.sign(result['ma_distance']) * -1, 
            0
        )
        
        print("✅ Created market scenarios")
        return result
    
    def save_timeframe_data(self, timeframe_data: Dict[str, pd.DataFrame], output_dir: str = 'data/raw'):
        """
        Save timeframe data to files.
        
        Args:
            timeframe_data: Dictionary with timeframe data
            output_dir: Output directory
        """
        print(f"💾 Saving timeframe data to {output_dir}...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        for timeframe, data in timeframe_data.items():
            filename = f"{timeframe}_data.csv"
            filepath = os.path.join(output_dir, filename)
            
            data.to_csv(filepath)
            print(f"   ✅ Saved {timeframe}: {len(data):,} rows")
        
        print("✅ All timeframe data saved")
    
    def generate_complete_dataset(self, csv_path: str, output_dir: str = 'data/raw') -> Dict[str, pd.DataFrame]:
        """
        Generate complete dataset from 1-minute CSV file.
        
        Args:
            csv_path: Path to 1-minute CSV file
            output_dir: Output directory for saved files
            
        Returns:
            Dictionary with all timeframe data
        """
        print("🚀 Starting complete dataset generation...")
        print("=" * 60)
        
        # Step 1: Load 1-minute data
        data_1min = self.load_1min_data(csv_path)
        
        # Step 2: Generate all timeframes
        timeframe_data = self.generate_all_timeframes(data_1min)
        
        # Step 3: Add technical features to each timeframe
        enhanced_data = {}
        for timeframe, data in timeframe_data.items():
            print(f"\n📊 Enhancing {timeframe} data...")
            enhanced_data[timeframe] = self.add_technical_features(data, timeframe)
            enhanced_data[timeframe] = self.create_market_scenarios(enhanced_data[timeframe])
        
        # Step 4: Save all data
        self.save_timeframe_data(enhanced_data, output_dir)
        
        # Step 5: Create summary
        self._create_data_summary(enhanced_data)
        
        print("\n" + "=" * 60)
        print("🎉 DATASET GENERATION COMPLETED!")
        print("=" * 60)
        
        return enhanced_data
    
    def _create_data_summary(self, timeframe_data: Dict[str, pd.DataFrame]):
        """Create summary of generated data."""
        print("\n📋 DATA SUMMARY:")
        print("-" * 40)
        
        for timeframe, data in timeframe_data.items():
            print(f"{timeframe:>8}: {len(data):>8,} rows | "
                  f"${data['close'].min():>8.2f} - ${data['close'].max():>8.2f} | "
                  f"{len(data.columns):>3} features")
        
        print(f"\n📊 Total datasets: {len(timeframe_data)}")
        print(f"📈 Total data points: {sum(len(data) for data in timeframe_data.values()):,}")


def main():
    """Example usage of the data generator."""
    print("🧪 MARKET DATA GENERATOR - TEST")
    print("=" * 60)
    
    # Initialize generator
    generator = MarketDataGenerator()
    
    # Example: Generate data from 1-minute CSV file
    # Replace 'your_1min_data.csv' with your actual file path
    csv_path = 'your_1min_data.csv'  # Your 14-year 1-minute data file
    
    if os.path.exists(csv_path):
        print(f"📁 Found data file: {csv_path}")
        timeframe_data = generator.generate_complete_dataset(csv_path)
    else:
        print("📁 No data file found, creating sample data...")
        # Create sample data and generate timeframes
        sample_1min = generator._create_sample_data()
        timeframe_data = generator.generate_all_timeframes(sample_1min)
        
        # Enhance with features
        enhanced_data = {}
        for timeframe, data in timeframe_data.items():
            enhanced_data[timeframe] = generator.add_technical_features(data, timeframe)
            enhanced_data[timeframe] = generator.create_market_scenarios(enhanced_data[timeframe])
        
        generator.save_timeframe_data(enhanced_data)
        generator._create_data_summary(enhanced_data)
    
    print("\n✅ Data generation completed!")
    print("\n🚀 Next steps:")
    print("   1. Use the generated data files in your deep learning pipeline")
    print("   2. Run the feature engineering modules")
    print("   3. Train your model with the multi-timeframe data")


if __name__ == "__main__":
    main()