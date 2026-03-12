# Uncertainty Estimation in Deep Learning

A comprehensive framework for uncertainty estimation in deep learning models, implementing Monte Carlo Dropout, Deep Ensembles, and Temperature Scaling methods.

## ⚠️ DISCLAIMER

**This project is for research and educational purposes only.** Uncertainty estimates may be unstable or misleading and should not be used for regulated decisions without human review. Always validate uncertainty estimates in your specific domain and use case.

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Uncertainty-Estimation-in-Deep-Learning.git
cd Uncertainty-Estimation-in-Deep-Learning

# Install dependencies
pip install -r requirements.txt

# Or install in development mode
pip install -e .
```

### Basic Usage

```python
from src.data.handler import create_data_loaders, get_device, set_seed
from src.models.networks import create_model
from src.models.training import Trainer
from src.methods.uncertainty import MonteCarloDropout

# Set random seed for reproducibility
set_seed(42)

# Load data
train_loader, val_loader, test_loader, metadata = create_data_loaders("iris")

# Create and train model
device = get_device()
model = create_model("dropout", input_dim=4, output_dim=3)
trainer = Trainer(model, device)
trainer.train(train_loader, val_loader, epochs=100)

# Estimate uncertainty
mc_estimator = MonteCarloDropout(n_samples=100)
results = mc_estimator.estimate_uncertainty(model, test_loader, device)
```

### Running Experiments

```bash
# Run complete experiment
python scripts/run_experiment.py --dataset iris --epochs 100

# Run with custom parameters
python scripts/run_experiment.py \
    --dataset synthetic \
    --epochs 200 \
    --ensemble-models 10 \
    --mc-samples 200 \
    --seed 123
```

### Interactive Demo

```bash
# Launch Streamlit demo
streamlit run demo/app.py
```

## Features

### Uncertainty Estimation Methods

- **Monte Carlo Dropout**: Estimates epistemic uncertainty by running multiple forward passes with dropout enabled
- **Deep Ensembles**: Trains multiple models with different initializations for ensemble uncertainty
- **Temperature Scaling**: Calibrates model predictions using learned temperature parameter

### Evaluation Metrics

- **Calibration**: Expected Calibration Error (ECE), Reliability Diagrams
- **Uncertainty Quality**: Brier Score, Negative Log Likelihood
- **Uncertainty Calibration**: Correlation between uncertainty and prediction errors

### Datasets

- **Iris Dataset**: Classic classification dataset with 4 features and 3 classes
- **Synthetic Data**: Configurable synthetic classification datasets

## 🏗️ Project Structure

```
├── src/                    # Source code
│   ├── methods/           # Uncertainty estimation methods
│   ├── models/            # Neural network models and training
│   ├── data/              # Data handling and preprocessing
│   ├── eval/              # Evaluation metrics and analysis
│   ├── viz/               # Visualization utilities
│   └── utils/             # Utility functions
├── configs/               # Configuration files
├── scripts/               # Experiment scripts
├── demo/                  # Interactive demo
├── tests/                 # Unit tests
├── assets/                # Generated plots and results
└── data/                  # Dataset storage
```

## Methods Overview

### Monte Carlo Dropout

Monte Carlo Dropout estimates epistemic uncertainty by enabling dropout during inference and running multiple forward passes. The variance of these predictions provides an estimate of model uncertainty.

**Key Parameters:**
- `n_samples`: Number of Monte Carlo samples (default: 100)
- `dropout_rate`: Dropout rate for uncertainty estimation (default: 0.2)

### Deep Ensembles

Deep Ensembles train multiple models with different random initializations and estimate uncertainty from the ensemble predictions. This method captures both epistemic and aleatoric uncertainty.

**Key Parameters:**
- `n_models`: Number of models in ensemble (default: 5)
- `seeds`: Random seeds for different initializations

### Temperature Scaling

Temperature Scaling learns a temperature parameter to calibrate model predictions, improving uncertainty estimates by making the model more confident in correct predictions and less confident in incorrect ones.

**Key Parameters:**
- `initial_temperature`: Starting temperature value (default: 1.0)
- `lr`: Learning rate for temperature optimization (default: 0.01)

## Evaluation

The framework provides comprehensive evaluation metrics:

### Calibration Metrics
- **Expected Calibration Error (ECE)**: Measures the difference between confidence and accuracy
- **Reliability Diagrams**: Visual representation of calibration quality

### Uncertainty Metrics
- **Brier Score**: Measures prediction accuracy and calibration
- **Negative Log Likelihood**: Measures prediction quality
- **Uncertainty Calibration**: Correlation between uncertainty and prediction errors

### Visualization
- Reliability diagrams for each method
- Uncertainty distribution plots
- Method comparison charts
- Sample prediction analysis

## Use Cases

This framework is suitable for:

- **Research**: Comparing uncertainty estimation methods
- **Education**: Learning about uncertainty in deep learning
- **Prototyping**: Testing uncertainty methods on new datasets
- **Analysis**: Understanding model behavior and confidence

## Limitations

- **Stability**: Uncertainty estimates may vary across runs
- **Domain Specific**: Methods may not generalize to all domains
- **Computational Cost**: Some methods require significant computational resources
- **Validation Required**: Always validate uncertainty estimates in your specific use case

## 🔧 Configuration

The framework uses YAML configuration files for easy customization:

```yaml
# configs/default.yaml
dataset:
  name: "iris"
  test_size: 0.2
  val_size: 0.2

model:
  type: "dropout"
  hidden_dims: [64, 64]
  dropout_rate: 0.2

training:
  epochs: 100
  learning_rate: 0.001
```

## Testing

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_uncertainty.py

# Run with coverage
pytest --cov=src tests/
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- PyTorch team for the deep learning framework
- Captum for interpretability tools
- Streamlit for the interactive demo framework
- The uncertainty estimation research community

## References

1. Gal, Y., & Ghahramani, Z. (2016). Dropout as a bayesian approximation: Representing model uncertainty in deep learning.
2. Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles.
3. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks.
4. Kendall, A., & Gal, Y. (2017). What uncertainties do we need in bayesian deep learning for computer vision?
# Uncertainty-Estimation-in-Deep-Learning
# Uncertainty-Estimation-in-Deep-Learning
