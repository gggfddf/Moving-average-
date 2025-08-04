# Deep Learning Market Signal Probability Model

A comprehensive deep learning system for predicting starter signal probability in market data, focusing on mean-reverting and trending patterns.

## 🎯 Project Overview

This project implements a sophisticated deep learning model that predicts the probability of starter signals (mean-reverting or trending) in market data. The system is designed for **offline analysis and signal identification**, not real-time predictions or exoskeleton modeling.

### Key Features

- **Comprehensive Feature Engineering**: MA features (1-200 periods), crossovers, reversion signals
- **Multi-Timeframe Analysis**: Support for M1 to Monthly timeframes
- **Deep Learning Architecture**: Multi-branch neural network with interpretable features
- **Starter Signal Focus**: Probability prediction for high-precision setups
- **No Real-Time/Exoskeleton**: Designed for offline analysis and signal identification

## 📁 Project Structure

```
project-root/
│
├── data/
│   ├── raw/                      # Raw market data (candles, orderbook, etc.)
│   └── processed/                # Cleaned + feature-engineered data
│
├── features/
│   ├── moving_averages.py        # Generates SMA, EMA, WMA (1–200)
│   ├── mean_reversion.py         # Reversion signals, z-score, momentum divergence
│   ├── crossovers.py             # Multi-MA crossovers across timeframes
│   └── multi_timeframe.py        # Multi-TF data merging + alignment
│
├── model/
│   ├── train.py                  # Deep learning model training loop
│   ├── model.py                  # Network architecture
│   ├── evaluate.py               # Model evaluation logic
│   └── utils.py                  # Metrics, helpers
│
├── config/
│   └── settings.yaml             # Config for timeframes, MA periods, training params
│
├── tasks/
│   └── task_master.yaml          # All tasks and subtasks as checklist format
│
├── run.ipynb                     # Main pipeline to execute entire flow
├── requirements.txt              # Python dependencies
└── README.md                    # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd deep-learning-market-signals

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Edit `config/settings.yaml` to customize:
- Timeframes (M1 to Monthly)
- MA periods (1-200)
- Model architecture parameters
- Training settings
- Evaluation thresholds

### 3. Data Preparation

Place your market data in `data/raw/` with OHLCV format:
- `open`, `high`, `low`, `close`, `volume` columns
- Datetime index

### 4. Run the Pipeline

```bash
# Execute the complete pipeline
jupyter notebook run.ipynb
```

Or run individual components:

```python
# Feature engineering
python features/moving_averages.py
python features/mean_reversion.py
python features/crossovers.py
python features/multi_timeframe.py

# Model training
python model/train.py

# Evaluation
python model/evaluate.py
```

## 🔧 Core Components

### 1. Feature Engineering

#### Moving Averages (`features/moving_averages.py`)
- **SMA, EMA, WMA** for periods 1-200
- **Distance calculations** from each MA
- **No hardcoded periods** - model learns optimal periods

#### Mean Reversion (`features/mean_reversion.py`)
- **Z-score deviations** from moving averages
- **Momentum divergence** detection
- **Reversion probability** estimation
- **Combined signal strength** calculation

#### Crossovers (`features/crossovers.py`)
- **Pairwise crossovers** (2 MA combinations)
- **Multi-MA crossovers** (3-4+ MA combinations)
- **Cross-type crossovers** (SMA vs EMA vs WMA)
- **Signal strength** and reliability metrics

#### Multi-Timeframe (`features/multi_timeframe.py`)
- **Timeframe alignment** to base timeframe
- **Feature merging** across timeframes
- **Consensus signals** across multiple timeframes
- **Signal combination** logic

### 2. Deep Learning Model

#### Architecture (`model/model.py`)
- **Multi-branch neural network**
- Separate branches for MA, crossover, reversion, timeframe features
- **Batch normalization** and **dropout** for regularization
- **Binary classification** with sigmoid output

#### Training (`model/train.py`)
- **Cross-validation** with stratified k-fold
- **Early stopping** and **learning rate reduction**
- **Class weight balancing** for imbalanced data
- **Comprehensive metrics** (AUC, F1, precision, recall)

#### Evaluation (`model/evaluate.py`)
- **Starter probability inference**
- **Top signal candidates** identification
- **Comprehensive evaluation metrics**
- **ROC curves** and **confusion matrices**

### 3. Configuration System

#### Settings (`config/settings.yaml`)
```yaml
# Timeframes
timeframes: [M1, M2, M3, M4, M5, M6, M10, M12, M15, M20, M30, H1, H2, H3, H4, H6, H8, H12, Daily, Weekly, Monthly]

# MA periods
ma_periods:
  min: 1
  max: 200
  step: 1

# Model architecture
model:
  hidden_layers: [512, 256, 128, 64]
  dropout_rates: [0.3, 0.3, 0.2, 0.1]
  activation: 'relu'
  output_activation: 'sigmoid'

# Training settings
training:
  batch_size: 64
  epochs: 100
  learning_rate: 0.001
  validation_split: 0.2
```

## 📊 Supported Timeframes

| Timeframe | Description |
|-----------|-------------|
| M1-M30    | 1-30 minute intervals |
| H1-H12    | 1-12 hour intervals |
| Daily      | Daily candles |
| Weekly     | Weekly candles |
| Monthly    | Monthly candles |

## 🎯 Model Output

The model outputs **starter signal probability** ∈ [0, 1]:

- **0.0-0.3**: Low probability of starter signal
- **0.3-0.7**: Medium probability of starter signal  
- **0.7-1.0**: High probability of starter signal

### Signal Types
- **Mean Reversion**: Price returning to moving average
- **Trending**: Price breaking out from consolidation
- **Crossover**: Multiple MA alignment signals
- **Multi-Timeframe**: Consensus across timeframes

## 📈 Performance Metrics

The model is evaluated using:
- **AUC Score**: Area under ROC curve
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **Sensitivity/Specificity**: True positive/negative rates

## 🔍 Usage Examples

### Basic Usage
```python
from model.train import ModelTrainer
from model.evaluate import ModelEvaluator

# Train model
trainer = ModelTrainer()
model, history = trainer.train_model(data)

# Evaluate model
evaluator = ModelEvaluator()
evaluator.model = model
metrics = evaluator.evaluate_model_performance(test_data)

# Generate probabilities
data_with_probs = evaluator.generate_starter_probabilities(data)
top_signals = evaluator.get_top_signals(data_with_probs)
```

### Feature Engineering
```python
from features.moving_averages import MovingAveragesGenerator
from features.mean_reversion import MeanReversionGenerator

# Generate MA features
ma_gen = MovingAveragesGenerator()
data_with_ma = ma_gen.generate_all_moving_averages(data)

# Generate reversion features
reversion_gen = MeanReversionGenerator()
data_with_reversion = reversion_gen.calculate_reversion_signals(data_with_ma, ma_features)
```

## 📋 Task Management

The project includes a comprehensive task management system in `tasks/task_master.yaml`:

- ✅ Data Pipeline Setup
- ✅ Feature Engineering  
- ✅ Model Architecture
- ✅ Training & Evaluation
- ✅ Starter Probability Inference

## 🛠️ Customization

### Adding New Features
1. Create new feature generator in `features/`
2. Update configuration in `config/settings.yaml`
3. Integrate into pipeline in `run.ipynb`

### Modifying Model Architecture
1. Edit `model/model.py` for architecture changes
2. Update hyperparameters in `config/settings.yaml`
3. Retrain model with new settings

### Adding New Timeframes
1. Add timeframe to `config/settings.yaml`
2. Update `features/multi_timeframe.py` if needed
3. Test with new timeframe data

## 📝 Important Notes

### Focus Areas
- ✅ **Starter signal probability** prediction
- ✅ **Offline analysis** and signal identification
- ✅ **Feature interpretability** and model stability
- ✅ **Multi-timeframe** signal combination

### Excluded Areas
- ❌ **Real-time predictions** or live trading
- ❌ **Exoskeleton modeling** or price prediction
- ❌ **External API dependencies** (optional only)
- ❌ **Complex market microstructure** modeling

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

This project is for **educational and research purposes only**. It is not intended for live trading or financial advice. Always perform your own due diligence and risk assessment before making any investment decisions.

## 📞 Support

For questions, issues, or contributions:
- Open an issue on GitHub
- Check the documentation in each module
- Review the configuration examples

---

**Built with ❤️ for quantitative finance and deep learning research**