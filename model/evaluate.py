"""
Model Evaluation Module
Comprehensive evaluation and starter probability inference
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import yaml
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

from model.model import MarketSignalModel
from model.train import ModelTrainer


class ModelEvaluator:
    """
    Comprehensive model evaluation and starter probability inference.
    """
    
    def __init__(self, config_path: str = 'config/settings.yaml'):
        """Initialize evaluator with configuration settings."""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.evaluation_config = self.config['evaluation']
        self.output_config = self.config['output']
        
        # Evaluation parameters
        self.threshold = self.evaluation_config['threshold']
        self.metrics = self.evaluation_config['metrics']
        self.probability_threshold = self.output_config['probability_threshold']
        self.top_signals_count = self.output_config['top_signals_count']
        
        self.trainer = None
        self.model = None
    
    def load_trained_model(self, model_path: str = 'model/best_model.h5') -> MarketSignalModel:
        """
        Load a trained model.
        
        Args:
            model_path: Path to saved model
            
        Returns:
            Loaded model
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model_builder = MarketSignalModel()
        model_builder.load_model(model_path)
        
        self.model = model_builder
        print(f"Model loaded from {model_path}")
        
        return model_builder
    
    def prepare_evaluation_data(self, data: pd.DataFrame, target_col: str = 'starter_signal') -> Tuple[Dict, np.ndarray]:
        """
        Prepare data for evaluation.
        
        Args:
            data: DataFrame with features and target
            target_col: Name of target column
            
        Returns:
            Tuple of (feature_data_dict, target_array)
        """
        if self.trainer is None:
            self.trainer = ModelTrainer()
        
        feature_groups, target = self.trainer.prepare_data(data, target_col)
        feature_data, target = self.trainer.create_data_generators(data, feature_groups, target)
        
        return feature_data, target
    
    def calculate_comprehensive_metrics(self, y_true: np.ndarray, y_pred_proba: np.ndarray, y_pred_binary: np.ndarray) -> Dict:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            y_pred_binary: Binary predictions
            
        Returns:
            Dictionary with all metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics['auc'] = roc_auc_score(y_true, y_pred_proba)
        
        # Classification report
        report = classification_report(y_true, y_pred_binary, output_dict=True)
        metrics.update(report)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred_binary)
        metrics['confusion_matrix'] = cm
        
        # Additional metrics
        tn, fp, fn, tp = cm.ravel()
        metrics['true_negatives'] = tn
        metrics['false_positives'] = fp
        metrics['false_negatives'] = fn
        metrics['true_positives'] = tp
        
        # Derived metrics
        metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['precision'] = tp / (tp + fp) if (tp + fp) > 0 else 0
        metrics['recall'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        metrics['f1_score'] = 2 * (metrics['precision'] * metrics['recall']) / (metrics['precision'] + metrics['recall']) if (metrics['precision'] + metrics['recall']) > 0 else 0
        
        # Calculate ROC curve
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        metrics['roc_curve'] = {'fpr': fpr, 'tpr': tpr, 'thresholds': thresholds}
        
        # Calculate optimal threshold
        optimal_idx = np.argmax(tpr - fpr)
        metrics['optimal_threshold'] = thresholds[optimal_idx]
        
        return metrics
    
    def evaluate_model_performance(self, test_data: pd.DataFrame, target_col: str = 'starter_signal') -> Dict:
        """
        Evaluate model performance comprehensively.
        
        Args:
            test_data: Test DataFrame
            target_col: Name of target column
            
        Returns:
            Dictionary with evaluation results
        """
        if self.model is None:
            raise ValueError("No model loaded. Please load a trained model first.")
        
        print("Evaluating model performance...")
        
        # Prepare data
        feature_data, target = self.prepare_evaluation_data(test_data, target_col)
        
        # Make predictions
        predictions_proba = self.model.model.predict(feature_data)
        predictions_binary = (predictions_proba > self.threshold).astype(int)
        
        # Calculate metrics
        metrics = self.calculate_comprehensive_metrics(target, predictions_proba, predictions_binary)
        
        # Print results
        print("\n" + "="*50)
        print("MODEL EVALUATION RESULTS")
        print("="*50)
        print(f"AUC Score: {metrics['auc']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-Score: {metrics['f1_score']:.4f}")
        print(f"Sensitivity: {metrics['sensitivity']:.4f}")
        print(f"Specificity: {metrics['specificity']:.4f}")
        print(f"Optimal Threshold: {metrics['optimal_threshold']:.4f}")
        print("\nConfusion Matrix:")
        print(metrics['confusion_matrix'])
        
        return metrics
    
    def generate_starter_probabilities(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate starter signal probabilities for all data points.
        
        Args:
            data: DataFrame with features
            
        Returns:
            DataFrame with probability predictions added
        """
        if self.model is None:
            raise ValueError("No model loaded. Please load a trained model first.")
        
        print("Generating starter signal probabilities...")
        
        # Prepare data
        feature_data, _ = self.prepare_evaluation_data(data)
        
        # Make predictions
        probabilities = self.model.model.predict(feature_data)
        
        # Add predictions to data
        result = data.copy()
        result['starter_probability'] = probabilities.flatten()
        
        # Create binary predictions
        result['starter_signal_predicted'] = (probabilities > self.threshold).astype(int)
        
        # Identify high-probability signals
        result['high_probability_signal'] = (probabilities > self.probability_threshold).astype(int)
        
        print(f"Generated probabilities for {len(data)} data points")
        print(f"High-probability signals (> {self.probability_threshold}): {result['high_probability_signal'].sum()}")
        
        return result
    
    def get_top_signals(self, data: pd.DataFrame, probability_col: str = 'starter_probability') -> pd.DataFrame:
        """
        Get top signal candidates with highest probabilities.
        
        Args:
            data: DataFrame with probability predictions
            probability_col: Name of probability column
            
        Returns:
            DataFrame with top signals
        """
        if probability_col not in data.columns:
            raise ValueError(f"Probability column '{probability_col}' not found in data")
        
        # Filter high-probability signals
        high_prob_data = data[data[probability_col] > self.probability_threshold].copy()
        
        if len(high_prob_data) == 0:
            print("No high-probability signals found")
            return pd.DataFrame()
        
        # Sort by probability and get top signals
        top_signals = high_prob_data.sort_values(probability_col, ascending=False).head(self.top_signals_count)
        
        print(f"\nTop {len(top_signals)} signal candidates:")
        print(f"Probability threshold: {self.probability_threshold}")
        print(f"Date range: {top_signals.index.min()} to {top_signals.index.max()}")
        
        # Display top signals
        for i, (idx, row) in enumerate(top_signals.iterrows()):
            print(f"\nSignal {i+1}:")
            print(f"  Date: {idx}")
            print(f"  Probability: {row[probability_col]:.4f}")
            if 'close' in row:
                print(f"  Price: {row['close']:.2f}")
        
        return top_signals
    
    def plot_evaluation_results(self, metrics: Dict, save_path: str = 'model/evaluation_results.png'):
        """
        Plot evaluation results including ROC curve and confusion matrix.
        
        Args:
            metrics: Evaluation metrics dictionary
            save_path: Path to save plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # ROC Curve
        if 'roc_curve' in metrics:
            roc_data = metrics['roc_curve']
            axes[0, 0].plot(roc_data['fpr'], roc_data['tpr'], label=f'ROC Curve (AUC = {metrics["auc"]:.3f})')
            axes[0, 0].plot([0, 1], [0, 1], 'k--', label='Random')
            axes[0, 0].set_xlabel('False Positive Rate')
            axes[0, 0].set_ylabel('True Positive Rate')
            axes[0, 0].set_title('ROC Curve')
            axes[0, 0].legend()
            axes[0, 0].grid(True)
        
        # Confusion Matrix
        if 'confusion_matrix' in metrics:
            cm = metrics['confusion_matrix']
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1])
            axes[0, 1].set_title('Confusion Matrix')
            axes[0, 1].set_xlabel('Predicted')
            axes[0, 1].set_ylabel('Actual')
        
        # Metrics Bar Plot
        metric_names = ['precision', 'recall', 'f1_score', 'sensitivity', 'specificity']
        metric_values = [metrics.get(name, 0) for name in metric_names]
        
        axes[1, 0].bar(metric_names, metric_values, color=['blue', 'green', 'red', 'orange', 'purple'])
        axes[1, 0].set_title('Model Metrics')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].set_ylim(0, 1)
        for i, v in enumerate(metric_values):
            axes[1, 0].text(i, v + 0.01, f'{v:.3f}', ha='center')
        
        # Probability Distribution
        axes[1, 1].hist(metrics.get('probabilities', []), bins=50, alpha=0.7, color='skyblue')
        axes[1, 1].axvline(self.threshold, color='red', linestyle='--', label=f'Threshold ({self.threshold})')
        axes[1, 1].set_title('Probability Distribution')
        axes[1, 1].set_xlabel('Predicted Probability')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Evaluation plots saved to {save_path}")
    
    def create_evaluation_report(self, metrics: Dict, save_path: str = 'model/evaluation_report.txt'):
        """
        Create a comprehensive evaluation report.
        
        Args:
            metrics: Evaluation metrics dictionary
            save_path: Path to save report
        """
        with open(save_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("DEEP LEARNING MARKET SIGNAL MODEL EVALUATION REPORT\n")
            f.write("="*60 + "\n\n")
            
            f.write(f"Evaluation Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("MODEL PERFORMANCE METRICS\n")
            f.write("-"*30 + "\n")
            f.write(f"AUC Score: {metrics['auc']:.4f}\n")
            f.write(f"Precision: {metrics['precision']:.4f}\n")
            f.write(f"Recall: {metrics['recall']:.4f}\n")
            f.write(f"F1-Score: {metrics['f1_score']:.4f}\n")
            f.write(f"Sensitivity: {metrics['sensitivity']:.4f}\n")
            f.write(f"Specificity: {metrics['specificity']:.4f}\n")
            f.write(f"Optimal Threshold: {metrics['optimal_threshold']:.4f}\n\n")
            
            f.write("CONFUSION MATRIX\n")
            f.write("-"*20 + "\n")
            f.write(str(metrics['confusion_matrix']) + "\n\n")
            
            f.write("DETAILED CLASSIFICATION REPORT\n")
            f.write("-"*30 + "\n")
            for key, value in metrics.items():
                if isinstance(value, dict) and 'precision' in value:
                    f.write(f"Class {key}:\n")
                    for metric, score in value.items():
                        f.write(f"  {metric}: {score:.4f}\n")
                    f.write("\n")
        
        print(f"Evaluation report saved to {save_path}")


def main():
    """Test the model evaluator."""
    # Create sample data
    dates = pd.date_range('2023-01-01', periods=1000, freq='1min')
    sample_data = pd.DataFrame({
        'open': np.random.randn(1000).cumsum() + 100,
        'high': np.random.randn(1000).cumsum() + 102,
        'low': np.random.randn(1000).cumsum() + 98,
        'close': np.random.randn(1000).cumsum() + 100,
        'volume': np.random.randint(1000, 10000, 1000),
        'sma_20': np.random.randn(1000).cumsum() + 100,
        'ema_20': np.random.randn(1000).cumsum() + 100,
        'crossover_1': np.random.choice([-1, 0, 1], 1000),
        'reversion_1': np.random.randn(1000),
        'starter_signal': np.random.choice([0, 1], 1000, p=[0.8, 0.2])
    }, index=dates)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # For demonstration, we'll create a simple model and evaluate it
    # In practice, you would load a trained model
    print("Note: This is a demonstration. In practice, load a trained model.")
    
    # Generate probabilities (simulated)
    sample_data['starter_probability'] = np.random.beta(2, 8, 1000)
    sample_data['starter_signal_predicted'] = (sample_data['starter_probability'] > 0.5).astype(int)
    
    # Get top signals
    top_signals = evaluator.get_top_signals(sample_data)
    
    print(f"\nEvaluation completed. Found {len(top_signals)} high-probability signals.")


if __name__ == "__main__":
    main()