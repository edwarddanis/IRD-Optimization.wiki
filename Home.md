# EMD Praxis - IR&D Portfolio Optimization

Welcome to the EMD Praxis wiki! This research codebase provides tools for defense R&D portfolio optimization using machine learning and stochastic optimization.

## Overview

EMD Praxis helps defense R&D organizations optimize their portfolio investments by:
- **Predicting project success** using machine learning (Gradient Boosting)
- **Optimizing budget allocation** across time horizons with risk constraints
- **Visualizing portfolio metrics** with publication-ready plots
- **Modeling uncertainty** through Monte Carlo simulation

## Key Features

### 🎯 Machine Learning
- Success probability prediction for R&D projects
- Feature importance analysis
- Model calibration curves
- Cross-validation and holdout testing

### 📊 Portfolio Optimization
- Greedy knapsack algorithm with risk constraints
- Multi-horizon budget allocation
- Monte Carlo scenario generation
- Expected Portfolio Capability Value (PCV) maximization

### 📈 Visualization
- Calibration curve plots
- Feature importance charts
- Portfolio distribution analysis
- Risk vs return scatter plots

### 🛠️ Developer Tools
- Comprehensive CLI interface
- YAML configuration support
- Model serialization
- Extensive test suite (62+ tests)

## Quick Start

```bash
# Install package
pip install -e .

# Generate synthetic dataset
emd-praxis generate --out data/projects.csv --n 1000

# Train model and analyze
emd-praxis analyze --inp data/projects.csv --out data/analyzed.csv \
  --plot-calibration plots/calibration.png \
  --plot-importance plots/importance.png

# Optimize portfolio
emd-praxis optimize --inp data/analyzed.csv --budget 100000000 \
  --out results/portfolio.json \
  --plot-portfolio plots/portfolio.png \
  --plot-risk-return plots/risk_return.png
```

## Documentation

- **[Getting Started](Getting-Started)** - Installation and first steps
- **[CLI Reference](CLI-Reference)** - Command-line interface guide
- **[API Documentation](API-Documentation)** - Programmatic usage
- **[Examples](Examples)** - Code examples and workflows
- **[Visualization Guide](Visualization-Guide)** - Creating publication-ready plots

## Project Structure

```
emd_praxis/
├── data/               # Synthetic data generation
├── ml/                 # Machine learning models
├── optimize/           # Portfolio optimization
├── evaluation/         # Metrics and evaluation
├── visualization/      # Plotting utilities
└── validation.py       # Input validation
```

## Tech Stack

- **Python 3.8+**
- **scikit-learn** - Machine learning
- **pandas** - Data manipulation
- **numpy** - Numerical computation
- **matplotlib** - Visualization
- **pytest** - Testing framework

## Citation

If you use this code in your research, please cite:

```
EMD Praxis - IR&D Portfolio Optimization
Author: Edward Danis
Version: 0.1.0
URL: https://github.com/edwarddanis/IRD-Optimization
```

## License

Research codebase for defense R&D portfolio optimization.

## Contact

For questions or contributions, please open an issue on GitHub.
