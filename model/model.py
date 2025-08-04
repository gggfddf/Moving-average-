"""
Deep Learning Model Architecture
Multi-branch neural network for starter signal probability prediction
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
from typing import Dict, List, Tuple, Optional
import yaml


class MarketSignalModel:
    """
    Deep learning model for predicting starter signal probability.
    Multi-branch architecture handling different feature types.
    """
    
    def __init__(self, config_path: str = 'config/settings.yaml'):
        """Initialize model with configuration settings."""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.model_config = self.config['model']
        self.training_config = self.config['training']
        
        # Model parameters
        self.hidden_layers = self.model_config['hidden_layers']
        self.dropout_rates = self.model_config['dropout_rates']
        self.activation = self.model_config['activation']
        self.output_activation = self.model_config['output_activation']
        self.input_dropout = self.model_config['input_dropout']
        
        self.model = None
    
    def create_input_layers(self, feature_groups: Dict[str, List[str]]) -> Dict[str, layers.Input]:
        """
        Create input layers for different feature groups.
        
        Args:
            feature_groups: Dictionary with feature names organized by type
            
        Returns:
            Dictionary with input layers for each feature group
        """
        input_layers = {}
        
        for group_name, features in feature_groups.items():
            if features:  # Only create input if features exist
                input_shape = (len(features),)
                input_layers[group_name] = layers.Input(
                    shape=input_shape,
                    name=f'{group_name}_input'
                )
        
        return input_layers
    
    def create_ma_branch(self, input_layer: layers.Input, name: str = 'ma_branch') -> layers.Layer:
        """
        Create neural network branch for moving average features.
        
        Args:
            input_layer: Input layer for MA features
            name: Branch name
            
        Returns:
            Output layer of the MA branch
        """
        x = input_layer
        
        # Add input dropout
        x = layers.Dropout(self.input_dropout, name=f'{name}_input_dropout')(x)
        
        # Create hidden layers
        for i, (units, dropout_rate) in enumerate(zip(self.hidden_layers, self.dropout_rates)):
            x = layers.Dense(
                units,
                activation=self.activation,
                name=f'{name}_dense_{i+1}'
            )(x)
            x = layers.Dropout(dropout_rate, name=f'{name}_dropout_{i+1}')(x)
            x = layers.BatchNormalization(name=f'{name}_bn_{i+1}')(x)
        
        # Final output layer for this branch
        branch_output = layers.Dense(
            32,
            activation=self.activation,
            name=f'{name}_output'
        )(x)
        
        return branch_output
    
    def create_crossover_branch(self, input_layer: layers.Input, name: str = 'crossover_branch') -> layers.Layer:
        """
        Create neural network branch for crossover features.
        
        Args:
            input_layer: Input layer for crossover features
            name: Branch name
            
        Returns:
            Output layer of the crossover branch
        """
        x = input_layer
        
        # Add input dropout
        x = layers.Dropout(self.input_dropout, name=f'{name}_input_dropout')(x)
        
        # Create hidden layers with slightly different architecture
        for i, (units, dropout_rate) in enumerate(zip(self.hidden_layers, self.dropout_rates)):
            x = layers.Dense(
                units,
                activation=self.activation,
                name=f'{name}_dense_{i+1}'
            )(x)
            x = layers.Dropout(dropout_rate, name=f'{name}_dropout_{i+1}')(x)
            x = layers.BatchNormalization(name=f'{name}_bn_{i+1}')(x)
        
        # Final output layer for this branch
        branch_output = layers.Dense(
            32,
            activation=self.activation,
            name=f'{name}_output'
        )(x)
        
        return branch_output
    
    def create_reversion_branch(self, input_layer: layers.Input, name: str = 'reversion_branch') -> layers.Layer:
        """
        Create neural network branch for reversion features.
        
        Args:
            input_layer: Input layer for reversion features
            name: Branch name
            
        Returns:
            Output layer of the reversion branch
        """
        x = input_layer
        
        # Add input dropout
        x = layers.Dropout(self.input_dropout, name=f'{name}_input_dropout')(x)
        
        # Create hidden layers
        for i, (units, dropout_rate) in enumerate(zip(self.hidden_layers, self.dropout_rates)):
            x = layers.Dense(
                units,
                activation=self.activation,
                name=f'{name}_dense_{i+1}'
            )(x)
            x = layers.Dropout(dropout_rate, name=f'{name}_dropout_{i+1}')(x)
            x = layers.BatchNormalization(name=f'{name}_bn_{i+1}')(x)
        
        # Final output layer for this branch
        branch_output = layers.Dense(
            32,
            activation=self.activation,
            name=f'{name}_output'
        )(x)
        
        return branch_output
    
    def create_timeframe_branch(self, input_layer: layers.Input, name: str = 'timeframe_branch') -> layers.Layer:
        """
        Create neural network branch for timeframe features.
        
        Args:
            input_layer: Input layer for timeframe features
            name: Branch name
            
        Returns:
            Output layer of the timeframe branch
        """
        x = input_layer
        
        # Add input dropout
        x = layers.Dropout(self.input_dropout, name=f'{name}_input_dropout')(x)
        
        # Create hidden layers
        for i, (units, dropout_rate) in enumerate(zip(self.hidden_layers, self.dropout_rates)):
            x = layers.Dense(
                units,
                activation=self.activation,
                name=f'{name}_dense_{i+1}'
            )(x)
            x = layers.Dropout(dropout_rate, name=f'{name}_dropout_{i+1}')(x)
            x = layers.BatchNormalization(name=f'{name}_bn_{i+1}')(x)
        
        # Final output layer for this branch
        branch_output = layers.Dense(
            32,
            activation=self.activation,
            name=f'{name}_output'
        )(x)
        
        return branch_output
    
    def build_model(self, feature_groups: Dict[str, List[str]]) -> keras.Model:
        """
        Build the complete multi-branch neural network model.
        
        Args:
            feature_groups: Dictionary with feature names organized by type
            
        Returns:
            Compiled Keras model
        """
        print("Building multi-branch deep learning model...")
        
        # Create input layers
        input_layers = self.create_input_layers(feature_groups)
        
        # Create branches for different feature types
        branch_outputs = []
        
        # MA branch
        if 'ma_features' in input_layers:
            ma_branch = self.create_ma_branch(input_layers['ma_features'])
            branch_outputs.append(ma_branch)
        
        # Crossover branch
        if 'crossover_features' in input_layers:
            crossover_branch = self.create_crossover_branch(input_layers['crossover_features'])
            branch_outputs.append(crossover_branch)
        
        # Reversion branch
        if 'reversion_features' in input_layers:
            reversion_branch = self.create_reversion_branch(input_layers['reversion_features'])
            branch_outputs.append(reversion_branch)
        
        # Timeframe branch
        if 'timeframe_features' in input_layers:
            timeframe_branch = self.create_timeframe_branch(input_layers['timeframe_features'])
            branch_outputs.append(timeframe_branch)
        
        # Concatenate all branch outputs
        if branch_outputs:
            merged = layers.Concatenate(name='branch_merge')(branch_outputs)
        else:
            # Fallback if no specific branches
            merged = list(input_layers.values())[0]
        
        # Final classification layers
        x = merged
        
        # Additional dense layers for final classification
        x = layers.Dense(128, activation=self.activation, name='final_dense_1')(x)
        x = layers.Dropout(0.3, name='final_dropout_1')(x)
        x = layers.BatchNormalization(name='final_bn_1')(x)
        
        x = layers.Dense(64, activation=self.activation, name='final_dense_2')(x)
        x = layers.Dropout(0.2, name='final_dropout_2')(x)
        x = layers.BatchNormalization(name='final_bn_2')(x)
        
        # Output layer for binary classification
        output = layers.Dense(
            1,
            activation=self.output_activation,
            name='starter_probability'
        )(x)
        
        # Create model
        model = keras.Model(
            inputs=list(input_layers.values()),
            outputs=output,
            name='market_signal_model'
        )
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.training_config['learning_rate']),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall', 'auc']
        )
        
        self.model = model
        
        print(f"Model built successfully with {len(branch_outputs)} branches")
        print(f"Total parameters: {model.count_params():,}")
        
        return model
    
    def get_model_summary(self) -> Dict:
        """
        Get model architecture summary.
        
        Returns:
            Dictionary with model information
        """
        if self.model is None:
            return {'error': 'Model not built yet'}
        
        summary = {
            'total_parameters': self.model.count_params(),
            'trainable_parameters': sum([tf.keras.backend.count_params(w) for w in self.model.trainable_weights]),
            'non_trainable_parameters': sum([tf.keras.backend.count_params(w) for w in self.model.non_trainable_weights]),
            'number_of_layers': len(self.model.layers),
            'input_shape': [layer.input_shape for layer in self.model.layers if hasattr(layer, 'input_shape')],
            'output_shape': self.model.output_shape
        }
        
        return summary
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        if self.model is not None:
            self.model.save(filepath)
            print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained model."""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")


def main():
    """Test the model architecture."""
    # Create sample feature groups
    feature_groups = {
        'ma_features': [f'sma_{i}' for i in range(1, 21)] + [f'ema_{i}' for i in range(1, 21)],
        'crossover_features': [f'crossover_{i}' for i in range(1, 11)],
        'reversion_features': [f'reversion_{i}' for i in range(1, 11)],
        'timeframe_features': [f'timeframe_{i}' for i in range(1, 6)]
    }
    
    # Initialize model
    model_builder = MarketSignalModel()
    
    # Build model
    model = model_builder.build_model(feature_groups)
    
    # Get summary
    summary = model_builder.get_model_summary()
    print("\nModel Summary:")
    for key, value in summary.items():
        print(f"{key}: {value}")
    
    # Print model architecture
    print("\nModel Architecture:")
    model.summary()


if __name__ == "__main__":
    main()