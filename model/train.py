"""
Model Training Module
Handles model training with cross-validation and evaluation
"""

import tensorflow as tf
from tensorflow import keras
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import yaml
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

from model.model import MarketSignalModel


class ModelTrainer:
    """
    Handles model training with cross-validation and comprehensive evaluation.
    """
    
    def __init__(self, config_path: str = 'config/settings.yaml'):
        """Initialize trainer with configuration settings."""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.training_config = self.config['training']
        self.evaluation_config = self.config['evaluation']
        self.data_config = self.config['data']
        
        # Training parameters
        self.batch_size = self.training_config['batch_size']
        self.epochs = self.training_config['epochs']
        self.learning_rate = self.training_config['learning_rate']
        self.validation_split = self.training_config['validation_split']
        self.early_stopping_patience = self.training_config['early_stopping_patience']
        self.class_weight_balanced = self.training_config['class_weight_balanced']
        
        # Evaluation parameters
        self.cv_folds = self.evaluation_config['cross_validation_folds']
        self.threshold = self.evaluation_config['threshold']
        self.metrics = self.evaluation_config['metrics']
        
        self.model = None
        self.history = None
    
    def prepare_data(self, data: pd.DataFrame, target_col: str = 'starter_signal') -> Tuple[Dict, np.ndarray]:
        """
        Prepare data for training by organizing features and creating target.
        
        Args:
            data: DataFrame with all features
            target_col: Name of target column
            
        Returns:
            Tuple of (feature_groups, target_array)
        """
        print("Preparing data for training...")
        
        # Organize features by type
        feature_groups = {
            'ma_features': [],
            'crossover_features': [],
            'reversion_features': [],
            'timeframe_features': []
        }
        
        # Categorize features
        for col in data.columns:
            if col == target_col:
                continue
            
            if any(ma_type in col for ma_type in ['sma_', 'ema_', 'wma_']) and 'distance' not in col and 'z_score' not in col:
                feature_groups['ma_features'].append(col)
            elif 'crossover' in col or 'alignment' in col:
                feature_groups['crossover_features'].append(col)
            elif 'reversion' in col or 'z_score' in col or 'divergence' in col:
                feature_groups['reversion_features'].append(col)
            elif any(tf in col for tf in ['M1_', 'M5_', 'H1_', 'consensus']):
                feature_groups['timeframe_features'].append(col)
        
        # Remove empty feature groups
        feature_groups = {k: v for k, v in feature_groups.items() if v}
        
        # Create target array
        if target_col in data.columns:
            target = data[target_col].values
        else:
            # Create synthetic target for demonstration
            print("Creating synthetic target for demonstration...")
            target = np.random.choice([0, 1], size=len(data), p=[0.8, 0.2])
        
        print(f"Feature groups: {len(feature_groups)}")
        for group, features in feature_groups.items():
            print(f"  {group}: {len(features)} features")
        
        return feature_groups, target
    
    def create_data_generators(self, data: pd.DataFrame, feature_groups: Dict, target: np.ndarray) -> Tuple[Dict, np.ndarray]:
        """
        Create data generators for different feature groups.
        
        Args:
            data: DataFrame with features
            feature_groups: Dictionary with feature names organized by type
            target: Target array
            
        Returns:
            Tuple of (feature_data_dict, target_array)
        """
        feature_data = {}
        
        for group_name, features in feature_groups.items():
            if features:
                # Select only available features
                available_features = [f for f in features if f in data.columns]
                if available_features:
                    feature_data[group_name] = data[available_features].values
                    print(f"  {group_name}: {len(available_features)} features")
        
        return feature_data, target
    
    def create_callbacks(self) -> List[keras.callbacks.Callback]:
        """Create training callbacks."""
        callbacks = []
        
        # Early stopping
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=self.early_stopping_patience,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping)
        
        # Model checkpoint
        checkpoint = keras.callbacks.ModelCheckpoint(
            'model/best_model.h5',
            monitor='val_auc',
            save_best_only=True,
            mode='max',
            verbose=1
        )
        callbacks.append(checkpoint)
        
        # Reduce learning rate on plateau
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        return callbacks
    
    def calculate_class_weights(self, target: np.ndarray) -> Dict[int, float]:
        """Calculate class weights for imbalanced data."""
        if self.class_weight_balanced:
            from sklearn.utils.class_weight import compute_class_weight
            
            classes = np.unique(target)
            class_weights = compute_class_weight(
                'balanced',
                classes=classes,
                y=target
            )
            
            return dict(zip(classes, class_weights))
        else:
            return {0: 1.0, 1: 1.0}
    
    def train_model(self, data: pd.DataFrame, target_col: str = 'starter_signal') -> Tuple[MarketSignalModel, Dict]:
        """
        Train the model with cross-validation.
        
        Args:
            data: DataFrame with features and target
            target_col: Name of target column
            
        Returns:
            Tuple of (trained_model, training_history)
        """
        print("Starting model training...")
        
        # Prepare data
        feature_groups, target = self.prepare_data(data, target_col)
        feature_data, target = self.create_data_generators(data, feature_groups, target)
        
        # Calculate class weights
        class_weights = self.calculate_class_weights(target)
        print(f"Class weights: {class_weights}")
        
        # Initialize model
        model_builder = MarketSignalModel()
        model = model_builder.build_model(feature_groups)
        
        # Create callbacks
        callbacks = self.create_callbacks()
        
        # Train model
        print(f"Training with {len(data)} samples, {len(feature_data)} feature groups")
        
        history = model.fit(
            feature_data,
            target,
            batch_size=self.batch_size,
            epochs=self.epochs,
            validation_split=self.validation_split,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1
        )
        
        self.model = model_builder
        self.history = history.history
        
        return model_builder, history.history
    
    def cross_validate_model(self, data: pd.DataFrame, target_col: str = 'starter_signal') -> Dict:
        """
        Perform cross-validation training.
        
        Args:
            data: DataFrame with features and target
            target_col: Name of target column
            
        Returns:
            Dictionary with cross-validation results
        """
        print("Performing cross-validation...")
        
        # Prepare data
        feature_groups, target = self.prepare_data(data, target_col)
        feature_data, target = self.create_data_generators(data, feature_groups, target)
        
        # Initialize cross-validation
        skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
        
        cv_results = {
            'fold_scores': [],
            'fold_models': [],
            'mean_auc': 0.0,
            'std_auc': 0.0
        }
        
        # Perform cross-validation
        for fold, (train_idx, val_idx) in enumerate(skf.split(feature_data, target)):
            print(f"\nFold {fold + 1}/{self.cv_folds}")
            
            # Split data
            train_data = {k: v[train_idx] for k, v in feature_data.items()}
            val_data = {k: v[val_idx] for k, v in feature_data.items()}
            train_target = target[train_idx]
            val_target = target[val_idx]
            
            # Build and train model
            model_builder = MarketSignalModel()
            model = model_builder.build_model(feature_groups)
            
            # Calculate class weights
            class_weights = self.calculate_class_weights(train_target)
            
            # Train model
            history = model.fit(
                train_data,
                train_target,
                batch_size=self.batch_size,
                epochs=self.epochs // 2,  # Fewer epochs for CV
                validation_data=(val_data, val_target),
                callbacks=self.create_callbacks(),
                class_weight=class_weights,
                verbose=0
            )
            
            # Evaluate model
            predictions = model.predict(val_data)
            auc_score = roc_auc_score(val_target, predictions)
            
            cv_results['fold_scores'].append(auc_score)
            cv_results['fold_models'].append(model_builder)
            
            print(f"Fold {fold + 1} AUC: {auc_score:.4f}")
        
        # Calculate mean and std
        cv_results['mean_auc'] = np.mean(cv_results['fold_scores'])
        cv_results['std_auc'] = np.std(cv_results['fold_scores'])
        
        print(f"\nCross-validation results:")
        print(f"Mean AUC: {cv_results['mean_auc']:.4f} ± {cv_results['std_auc']:.4f}")
        
        return cv_results
    
    def evaluate_model(self, test_data: pd.DataFrame, target_col: str = 'starter_signal') -> Dict:
        """
        Evaluate the trained model on test data.
        
        Args:
            test_data: Test DataFrame
            target_col: Name of target column
            
        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise ValueError("No trained model available")
        
        print("Evaluating model...")
        
        # Prepare test data
        feature_groups, target = self.prepare_data(test_data, target_col)
        feature_data, target = self.create_data_generators(test_data, feature_groups, target)
        
        # Make predictions
        predictions = self.model.model.predict(feature_data)
        
        # Convert to binary predictions
        binary_predictions = (predictions > self.threshold).astype(int)
        
        # Calculate metrics
        metrics = {}
        
        # AUC
        metrics['auc'] = roc_auc_score(target, predictions)
        
        # Classification report
        report = classification_report(target, binary_predictions, output_dict=True)
        metrics.update(report)
        
        # Confusion matrix
        cm = confusion_matrix(target, binary_predictions)
        metrics['confusion_matrix'] = cm
        
        # Additional metrics
        metrics['precision'] = report['1']['precision']
        metrics['recall'] = report['1']['recall']
        metrics['f1_score'] = report['1']['f1-score']
        
        print(f"Evaluation Results:")
        print(f"AUC: {metrics['auc']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-Score: {metrics['f1_score']:.4f}")
        
        return metrics
    
    def plot_training_history(self, save_path: str = 'model/training_history.png'):
        """Plot training history."""
        if self.history is None:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        axes[0, 0].plot(self.history['loss'], label='Training Loss')
        axes[0, 0].plot(self.history['val_loss'], label='Validation Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        
        # Accuracy
        axes[0, 1].plot(self.history['accuracy'], label='Training Accuracy')
        axes[0, 1].plot(self.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 1].set_title('Model Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        
        # AUC
        if 'auc' in self.history:
            axes[1, 0].plot(self.history['auc'], label='Training AUC')
            axes[1, 0].plot(self.history['val_auc'], label='Validation AUC')
            axes[1, 0].set_title('Model AUC')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('AUC')
            axes[1, 0].legend()
        
        # Precision
        if 'precision' in self.history:
            axes[1, 1].plot(self.history['precision'], label='Training Precision')
            axes[1, 1].plot(self.history['val_precision'], label='Validation Precision')
            axes[1, 1].set_title('Model Precision')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Precision')
            axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Training history plot saved to {save_path}")


def main():
    """Test the model trainer."""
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
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Train model
    model, history = trainer.train_model(sample_data)
    
    # Evaluate model
    metrics = trainer.evaluate_model(sample_data)
    
    # Plot training history
    trainer.plot_training_history()
    
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()