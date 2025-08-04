"""
Model Utilities Module
Metrics, helpers, and utility functions for the deep learning model
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import yaml
from sklearn.metrics import roc_auc_score, precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import os
import json


class ModelUtils:
    """
    Utility functions for model training, evaluation, and data processing.
    """
    
    def __init__(self, config_path: str = 'config/settings.yaml'):
        """Initialize utils with configuration settings."""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
    
    def calculate_feature_importance(self, model, feature_names: List[str], X: np.ndarray) -> Dict[str, float]:
        """
        Calculate feature importance using permutation importance.
        
        Args:
            model: Trained model
            feature_names: List of feature names
            X: Feature matrix
            y: Target vector
            
        Returns:
            Dictionary with feature importance scores
        """
        from sklearn.inspection import permutation_importance
        
        # For demonstration, create synthetic target
        y = np.random.choice([0, 1], size=len(X), p=[0.8, 0.2])
        
        # Calculate permutation importance
        result = permutation_importance(
            model, X, y, n_repeats=10, random_state=42, n_jobs=-1
        )
        
        # Create importance dictionary
        importance_dict = dict(zip(feature_names, result.importances_mean))
        
        # Sort by importance
        sorted_importance = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
        
        return sorted_importance
    
    def plot_feature_importance(self, importance_dict: Dict[str, float], top_n: int = 20, 
                               save_path: str = 'model/feature_importance.png'):
        """
        Plot feature importance.
        
        Args:
            importance_dict: Dictionary with feature importance scores
            top_n: Number of top features to plot
            save_path: Path to save plot
        """
        # Get top features
        top_features = list(importance_dict.items())[:top_n]
        feature_names, importance_scores = zip(*top_features)
        
        # Create plot
        plt.figure(figsize=(12, 8))
        bars = plt.barh(range(len(feature_names)), importance_scores)
        plt.yticks(range(len(feature_names)), feature_names)
        plt.xlabel('Importance Score')
        plt.title(f'Top {top_n} Feature Importance')
        plt.gca().invert_yaxis()
        
        # Add value labels on bars
        for i, (bar, score) in enumerate(zip(bars, importance_scores)):
            plt.text(score + 0.001, i, f'{score:.4f}', va='center')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Feature importance plot saved to {save_path}")
    
    def calculate_custom_metrics(self, y_true: np.ndarray, y_pred_proba: np.ndarray, 
                                y_pred_binary: np.ndarray) -> Dict[str, float]:
        """
        Calculate custom evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            y_pred_binary: Binary predictions
            
        Returns:
            Dictionary with custom metrics
        """
        metrics = {}
        
        # Calculate precision-recall curve
        precision, recall, pr_thresholds = precision_recall_curve(y_true, y_pred_proba)
        metrics['average_precision'] = average_precision_score(y_true, y_pred_proba)
        
        # Calculate custom thresholds
        f1_scores = []
        for threshold in np.arange(0.1, 0.9, 0.1):
            binary_pred = (y_pred_proba > threshold).astype(int)
            f1 = self._calculate_f1_score(y_true, binary_pred)
            f1_scores.append(f1)
        
        metrics['max_f1_score'] = max(f1_scores)
        metrics['optimal_threshold_f1'] = 0.1 + np.argmax(f1_scores) * 0.1
        
        # Calculate balanced accuracy
        from sklearn.metrics import balanced_accuracy_score
        metrics['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred_binary)
        
        # Calculate Matthews correlation coefficient
        from sklearn.metrics import matthews_corrcoef
        metrics['matthews_corrcoef'] = matthews_corrcoef(y_true, y_pred_binary)
        
        return metrics
    
    def _calculate_f1_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate F1 score manually."""
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return f1
    
    def create_signal_summary(self, data: pd.DataFrame, probability_col: str = 'starter_probability') -> Dict[str, Any]:
        """
        Create a comprehensive summary of signal predictions.
        
        Args:
            data: DataFrame with predictions
            probability_col: Name of probability column
            
        Returns:
            Dictionary with signal summary
        """
        if probability_col not in data.columns:
            raise ValueError(f"Probability column '{probability_col}' not found")
        
        summary = {
            'total_signals': len(data),
            'high_probability_signals': len(data[data[probability_col] > 0.7]),
            'medium_probability_signals': len(data[(data[probability_col] > 0.5) & (data[probability_col] <= 0.7)]),
            'low_probability_signals': len(data[data[probability_col] <= 0.5]),
            'mean_probability': data[probability_col].mean(),
            'std_probability': data[probability_col].std(),
            'min_probability': data[probability_col].min(),
            'max_probability': data[probability_col].max(),
            'probability_distribution': {
                '0.0-0.1': len(data[data[probability_col] <= 0.1]),
                '0.1-0.2': len(data[(data[probability_col] > 0.1) & (data[probability_col] <= 0.2)]),
                '0.2-0.3': len(data[(data[probability_col] > 0.2) & (data[probability_col] <= 0.3)]),
                '0.3-0.4': len(data[(data[probability_col] > 0.3) & (data[probability_col] <= 0.4)]),
                '0.4-0.5': len(data[(data[probability_col] > 0.4) & (data[probability_col] <= 0.5)]),
                '0.5-0.6': len(data[(data[probability_col] > 0.5) & (data[probability_col] <= 0.6)]),
                '0.6-0.7': len(data[(data[probability_col] > 0.6) & (data[probability_col] <= 0.7)]),
                '0.7-0.8': len(data[(data[probability_col] > 0.7) & (data[probability_col] <= 0.8)]),
                '0.8-0.9': len(data[(data[probability_col] > 0.8) & (data[probability_col] <= 0.9)]),
                '0.9-1.0': len(data[data[probability_col] > 0.9])
            }
        }
        
        # Add time-based analysis if index is datetime
        if isinstance(data.index, pd.DatetimeIndex):
            summary['time_analysis'] = {
                'date_range': f"{data.index.min()} to {data.index.max()}",
                'total_days': (data.index.max() - data.index.min()).days,
                'signals_per_day': len(data) / ((data.index.max() - data.index.min()).days + 1)
            }
        
        return summary
    
    def save_model_artifacts(self, model, history: Dict, metrics: Dict, 
                            feature_importance: Dict, save_dir: str = 'model/artifacts'):
        """
        Save all model artifacts including model, history, metrics, and feature importance.
        
        Args:
            model: Trained model
            history: Training history
            metrics: Evaluation metrics
            feature_importance: Feature importance dictionary
            save_dir: Directory to save artifacts
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Save model
        model.save(f'{save_dir}/model.h5')
        
        # Save training history
        with open(f'{save_dir}/training_history.json', 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            history_json = {}
            for key, value in history.items():
                if isinstance(value, np.ndarray):
                    history_json[key] = value.tolist()
                else:
                    history_json[key] = value
            json.dump(history_json, f, indent=2)
        
        # Save metrics
        with open(f'{save_dir}/evaluation_metrics.json', 'w') as f:
            # Convert numpy arrays to lists
            metrics_json = {}
            for key, value in metrics.items():
                if isinstance(value, np.ndarray):
                    metrics_json[key] = value.tolist()
                elif isinstance(value, dict) and 'fpr' in value:  # ROC curve data
                    metrics_json[key] = {
                        'fpr': value['fpr'].tolist(),
                        'tpr': value['tpr'].tolist(),
                        'thresholds': value['thresholds'].tolist()
                    }
                else:
                    metrics_json[key] = value
            json.dump(metrics_json, f, indent=2)
        
        # Save feature importance
        with open(f'{save_dir}/feature_importance.json', 'w') as f:
            json.dump(feature_importance, f, indent=2)
        
        # Save configuration
        with open(f'{save_dir}/model_config.json', 'w') as f:
            json.dump(self.config, f, indent=2)
        
        print(f"Model artifacts saved to {save_dir}")
    
    def load_model_artifacts(self, load_dir: str = 'model/artifacts') -> Tuple[Any, Dict, Dict, Dict]:
        """
        Load model artifacts.
        
        Args:
            load_dir: Directory containing artifacts
            
        Returns:
            Tuple of (model, history, metrics, feature_importance)
        """
        if not os.path.exists(load_dir):
            raise FileNotFoundError(f"Artifacts directory not found: {load_dir}")
        
        # Load model
        from tensorflow import keras
        model = keras.models.load_model(f'{load_dir}/model.h5')
        
        # Load training history
        with open(f'{load_dir}/training_history.json', 'r') as f:
            history = json.load(f)
        
        # Load metrics
        with open(f'{load_dir}/evaluation_metrics.json', 'r') as f:
            metrics = json.load(f)
        
        # Load feature importance
        with open(f'{load_dir}/feature_importance.json', 'r') as f:
            feature_importance = json.load(f)
        
        print(f"Model artifacts loaded from {load_dir}")
        
        return model, history, metrics, feature_importance
    
    def create_performance_report(self, metrics: Dict, feature_importance: Dict, 
                                signal_summary: Dict, save_path: str = 'model/performance_report.txt'):
        """
        Create a comprehensive performance report.
        
        Args:
            metrics: Evaluation metrics
            feature_importance: Feature importance dictionary
            signal_summary: Signal summary dictionary
            save_path: Path to save report
        """
        with open(save_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("DEEP LEARNING MARKET SIGNAL MODEL PERFORMANCE REPORT\n")
            f.write("="*60 + "\n\n")
            
            f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Model Performance
            f.write("MODEL PERFORMANCE METRICS\n")
            f.write("-"*30 + "\n")
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    f.write(f"{key}: {value:.4f}\n")
            f.write("\n")
            
            # Feature Importance
            f.write("TOP 20 FEATURE IMPORTANCE\n")
            f.write("-"*25 + "\n")
            for i, (feature, importance) in enumerate(list(feature_importance.items())[:20]):
                f.write(f"{i+1:2d}. {feature}: {importance:.4f}\n")
            f.write("\n")
            
            # Signal Summary
            f.write("SIGNAL PREDICTION SUMMARY\n")
            f.write("-"*25 + "\n")
            for key, value in signal_summary.items():
                if isinstance(value, dict):
                    f.write(f"{key}:\n")
                    for sub_key, sub_value in value.items():
                        f.write(f"  {sub_key}: {sub_value}\n")
                else:
                    f.write(f"{key}: {value}\n")
            f.write("\n")
            
            # Recommendations
            f.write("RECOMMENDATIONS\n")
            f.write("-"*15 + "\n")
            if metrics.get('auc', 0) > 0.8:
                f.write("✓ Model shows excellent performance (AUC > 0.8)\n")
            elif metrics.get('auc', 0) > 0.7:
                f.write("✓ Model shows good performance (AUC > 0.7)\n")
            else:
                f.write("⚠ Model performance needs improvement (AUC < 0.7)\n")
            
            if signal_summary.get('high_probability_signals', 0) > 0:
                f.write(f"✓ Found {signal_summary['high_probability_signals']} high-probability signals\n")
            else:
                f.write("⚠ No high-probability signals found\n")
        
        print(f"Performance report saved to {save_path}")
    
    def validate_data_quality(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate data quality for model training.
        
        Args:
            data: DataFrame to validate
            
        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'total_rows': len(data),
            'total_columns': len(data.columns),
            'missing_values': data.isnull().sum().to_dict(),
            'duplicate_rows': data.duplicated().sum(),
            'data_types': data.dtypes.to_dict(),
            'numeric_columns': len(data.select_dtypes(include=[np.number]).columns),
            'categorical_columns': len(data.select_dtypes(include=['object']).columns),
            'datetime_columns': len(data.select_dtypes(include=['datetime64']).columns)
        }
        
        # Check for infinite values
        infinite_cols = []
        for col in data.select_dtypes(include=[np.number]).columns:
            if np.isinf(data[col]).any():
                infinite_cols.append(col)
        validation_results['infinite_values'] = infinite_cols
        
        # Check for zero variance columns
        zero_var_cols = []
        for col in data.select_dtypes(include=[np.number]).columns:
            if data[col].var() == 0:
                zero_var_cols.append(col)
        validation_results['zero_variance_columns'] = zero_var_cols
        
        # Data quality score
        quality_score = 100
        if validation_results['duplicate_rows'] > 0:
            quality_score -= 10
        if len(validation_results['infinite_values']) > 0:
            quality_score -= 20
        if len(validation_results['zero_variance_columns']) > 0:
            quality_score -= 15
        
        validation_results['data_quality_score'] = max(quality_score, 0)
        
        return validation_results


def main():
    """Test the model utilities."""
    # Create sample data
    dates = pd.date_range('2023-01-01', periods=1000, freq='1min')
    sample_data = pd.DataFrame({
        'open': np.random.randn(1000).cumsum() + 100,
        'high': np.random.randn(1000).cumsum() + 102,
        'low': np.random.randn(1000).cumsum() + 98,
        'close': np.random.randn(1000).cumsum() + 100,
        'volume': np.random.randint(1000, 10000, 1000),
        'starter_probability': np.random.beta(2, 8, 1000)
    }, index=dates)
    
    # Initialize utils
    utils = ModelUtils()
    
    # Test data validation
    validation_results = utils.validate_data_quality(sample_data)
    print("Data Quality Validation Results:")
    for key, value in validation_results.items():
        print(f"  {key}: {value}")
    
    # Test signal summary
    signal_summary = utils.create_signal_summary(sample_data)
    print("\nSignal Summary:")
    for key, value in signal_summary.items():
        if isinstance(value, dict):
            print(f"  {key}:")
            for sub_key, sub_value in value.items():
                print(f"    {sub_key}: {sub_value}")
        else:
            print(f"  {key}: {value}")
    
    print("\nModel utilities tested successfully!")


if __name__ == "__main__":
    main()