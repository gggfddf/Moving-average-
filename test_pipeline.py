#!/usr/bin/env python3
"""
Test Pipeline Script
Verifies all components of the deep learning market signal model work correctly.
"""

import pandas as pd
import numpy as np
import yaml
import os
from datetime import datetime

def test_imports():
    """Test that all modules can be imported."""
    print("🔍 Testing imports...")
    
    try:
        from features.moving_averages import MovingAveragesGenerator
        from features.mean_reversion import MeanReversionGenerator
        from features.crossovers import CrossoverGenerator
        from features.multi_timeframe import MultiTimeframeProcessor
        from model.model import MarketSignalModel
        from model.train import ModelTrainer
        from model.evaluate import ModelEvaluator
        from model.utils import ModelUtils
        print("✅ All modules imported successfully")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_configuration():
    """Test configuration loading."""
    print("\n🔍 Testing configuration...")
    
    try:
        with open('config/settings.yaml', 'r') as file:
            config = yaml.safe_load(file)
        
        required_keys = ['timeframes', 'ma_periods', 'features', 'model', 'training', 'evaluation']
        for key in required_keys:
            if key not in config:
                print(f"❌ Missing config key: {key}")
                return False
        
        print("✅ Configuration loaded successfully")
        print(f"   • Timeframes: {len(config['timeframes'])}")
        print(f"   • MA periods: {config['ma_periods']['min']}-{config['ma_periods']['max']}")
        return True
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False

def test_feature_generation():
    """Test feature generation components."""
    print("\n🔍 Testing feature generation...")
    
    try:
        # Create sample data
        dates = pd.date_range('2023-01-01', periods=1000, freq='1min')
        data = pd.DataFrame({
            'open': np.random.randn(1000).cumsum() + 100,
            'high': np.random.randn(1000).cumsum() + 102,
            'low': np.random.randn(1000).cumsum() + 98,
            'close': np.random.randn(1000).cumsum() + 100,
            'volume': np.random.randint(1000, 10000, 1000)
        }, index=dates)
        
        # Test moving averages
        ma_gen = MovingAveragesGenerator()
        data_with_ma = ma_gen.generate_all_moving_averages(data)
        print(f"✅ MA features: {len([col for col in data_with_ma.columns if 'sma_' in col or 'ema_' in col or 'wma_' in col])}")
        
        # Test reversion features
        reversion_gen = MeanReversionGenerator()
        ma_features = [col for col in data_with_ma.columns if 'sma_' in col or 'ema_' in col][:5]
        data_with_reversion = reversion_gen.calculate_reversion_signals(data_with_ma, ma_features)
        print(f"✅ Reversion features: {len([col for col in data_with_reversion.columns if 'reversion' in col or 'z_score' in col])}")
        
        # Test crossovers
        crossover_gen = CrossoverGenerator()
        data_with_crossovers = crossover_gen.generate_all_crossover_signals(data_with_reversion)
        print(f"✅ Crossover features: {len([col for col in data_with_crossovers.columns if 'crossover' in col])}")
        
        return True
    except Exception as e:
        print(f"❌ Feature generation error: {e}")
        return False

def test_model_architecture():
    """Test model architecture."""
    print("\n🔍 Testing model architecture...")
    
    try:
        # Create sample feature groups
        feature_groups = {
            'ma_features': [f'sma_{i}' for i in range(1, 21)],
            'crossover_features': [f'crossover_{i}' for i in range(1, 11)],
            'reversion_features': [f'reversion_{i}' for i in range(1, 11)],
            'timeframe_features': [f'timeframe_{i}' for i in range(1, 6)]
        }
        
        # Build model
        model_builder = MarketSignalModel()
        model = model_builder.build_model(feature_groups)
        
        print(f"✅ Model built successfully")
        print(f"   • Parameters: {model.count_params():,}")
        print(f"   • Input layers: {len(model.inputs)}")
        print(f"   • Output shape: {model.output_shape}")
        
        return True
    except Exception as e:
        print(f"❌ Model architecture error: {e}")
        return False

def test_data_processing():
    """Test data processing pipeline."""
    print("\n🔍 Testing data processing...")
    
    try:
        # Create sample data
        dates = pd.date_range('2023-01-01', periods=500, freq='1min')
        data = pd.DataFrame({
            'open': np.random.randn(500).cumsum() + 100,
            'high': np.random.randn(500).cumsum() + 102,
            'low': np.random.randn(500).cumsum() + 98,
            'close': np.random.randn(500).cumsum() + 100,
            'volume': np.random.randint(1000, 10000, 500),
            'starter_signal': np.random.choice([0, 1], 500, p=[0.8, 0.2])
        }, index=dates)
        
        # Test data validation
        utils = ModelUtils()
        validation_results = utils.validate_data_quality(data)
        print(f"✅ Data validation: {validation_results['data_quality_score']}/100")
        
        # Test signal summary
        data['starter_probability'] = np.random.beta(2, 8, 500)
        signal_summary = utils.create_signal_summary(data)
        print(f"✅ Signal summary: {signal_summary['total_signals']} signals")
        
        return True
    except Exception as e:
        print(f"❌ Data processing error: {e}")
        return False

def test_directory_structure():
    """Test that all required directories exist."""
    print("\n🔍 Testing directory structure...")
    
    required_dirs = [
        'data/raw',
        'data/processed',
        'features',
        'model',
        'config',
        'tasks'
    ]
    
    for directory in required_dirs:
        if not os.path.exists(directory):
            print(f"❌ Missing directory: {directory}")
            return False
    
    print("✅ All required directories exist")
    return True

def test_files_exist():
    """Test that all required files exist."""
    print("\n🔍 Testing required files...")
    
    required_files = [
        'config/settings.yaml',
        'tasks/task_master.yaml',
        'requirements.txt',
        'README.md',
        'features/moving_averages.py',
        'features/mean_reversion.py',
        'features/crossovers.py',
        'features/multi_timeframe.py',
        'model/model.py',
        'model/train.py',
        'model/evaluate.py',
        'model/utils.py'
    ]
    
    for file_path in required_files:
        if not os.path.exists(file_path):
            print(f"❌ Missing file: {file_path}")
            return False
    
    print("✅ All required files exist")
    return True

def main():
    """Run all tests."""
    print("🧪 DEEP LEARNING MARKET SIGNAL MODEL - TEST SUITE")
    print("=" * 60)
    print(f"📅 Test started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    tests = [
        ("Directory Structure", test_directory_structure),
        ("Required Files", test_files_exist),
        ("Configuration", test_configuration),
        ("Imports", test_imports),
        ("Feature Generation", test_feature_generation),
        ("Model Architecture", test_model_architecture),
        ("Data Processing", test_data_processing)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name} PASSED")
            else:
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            print(f"❌ {test_name} ERROR: {e}")
    
    print("\n" + "=" * 60)
    print(f"📊 TEST RESULTS: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED! The pipeline is ready to use.")
        print("\n🚀 Next steps:")
        print("   1. Add your market data to data/raw/")
        print("   2. Run jupyter notebook run.ipynb")
        print("   3. Customize config/settings.yaml as needed")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()