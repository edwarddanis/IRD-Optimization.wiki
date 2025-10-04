# Getting Started

This guide will help you get up and running with EMD Praxis quickly.

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Git (for cloning the repository)

### Install from Source

```bash
# Clone the repository
git clone https://github.com/edwarddanis/IRD-Optimization.git
cd IRD-Optimization

# Install in development mode
pip install -e .

# Verify installation
emd-praxis --help
```

### Dependencies

The package automatically installs these dependencies:
- `numpy>=1.23` - Numerical computation
- `pandas>=2.0` - Data manipulation
- `scikit-learn>=1.3` - Machine learning
- `pyyaml>=6.0` - Configuration files
- `matplotlib>=3.7` - Visualization

### Development Dependencies (Optional)

```bash
pip install -e ".[dev]"
```

Includes:
- `pytest>=7.0` - Testing framework
- `pytest-cov>=4.0` - Code coverage
- `black>=23.0` - Code formatting
- `flake8>=6.0` - Linting
- `mypy>=1.0` - Type checking

## Basic Workflow

EMD Praxis follows a three-step workflow:

### 1. Generate Data

Create a synthetic dataset of R&D projects:

```bash
emd-praxis generate --out data/projects.csv --n 1000 --seed 42
```

**Parameters:**
- `--n`: Number of projects to generate (default: 1000)
- `--seed`: Random seed for reproducibility (default: 42)
- `--out`: Output CSV file path (default: data/projects_synth.csv)

**Output:**
- CSV file with project attributes and success labels
- Columns: project_name, tech_area, horizon, budget_musd, duration_months, team_size, complexity, novelty, stakeholder_support, market_potential, initial_trl, target_trl, success

### 2. Analyze with ML

Train a machine learning model to predict success probabilities:

```bash
emd-praxis analyze \
  --inp data/projects.csv \
  --out data/analyzed.csv \
  --n-estimators 200 \
  --learning-rate 0.05 \
  --max-depth 3 \
  --cv 5 \
  --save-model models/predictor.joblib \
  --plot-calibration plots/calibration.png \
  --plot-importance plots/importance.png
```

**Key Parameters:**
- `--inp`: Input CSV file (required)
- `--out`: Output CSV file with predictions (default: data/projects_analyzed.csv)
- `--n-estimators`: Number of boosting trees (default: 200)
- `--learning-rate`: Learning rate (default: 0.05)
- `--max-depth`: Maximum tree depth (default: 3)
- `--cv`: Cross-validation folds (default: 5)
- `--save-model`: Path to save trained model (optional)
- `--plot-calibration`: Save calibration curve plot (optional)
- `--plot-importance`: Save feature importance plot (optional)

**Output:**
- Analyzed CSV with added columns: `predicted_success_probability`, `risk_level`
- JSON metrics printed to stdout: AUC, accuracy, Brier score, feature importances
- Optional: Trained model file (.joblib)
- Optional: Visualization plots (.png)

### 3. Optimize Portfolio

Select optimal project portfolio under budget and risk constraints:

```bash
emd-praxis optimize \
  --inp data/analyzed.csv \
  --budget 100000000 \
  --h1 0.4 --h2 0.5 --h3 0.1 \
  --h1f 0.2 --h2f 0.6 --h3f 1.0 \
  --w-strat 0.7 --w-fin 0.3 \
  --scenarios 100 \
  --volatility 0.2 \
  --seed 42 \
  --out results/portfolio.json \
  --plot-portfolio plots/portfolio.png \
  --plot-risk-return plots/risk_return.png
```

**Key Parameters:**

**Budget Allocation:**
- `--budget`: Total portfolio budget in USD (required)
- `--h1`: Horizon 1 budget percentage (default: 0.4)
- `--h2`: Horizon 2 budget percentage (default: 0.5)
- `--h3`: Horizon 3 budget percentage (default: 0.1)

**Risk Constraints:**
- `--h1f`: Max failure rate for Horizon 1 (default: 0.2)
- `--h2f`: Max failure rate for Horizon 2 (default: 0.6)
- `--h3f`: Max failure rate for Horizon 3 (default: 1.0)

**Scoring Weights:**
- `--w-strat`: Strategic value weight (default: 0.7)
- `--w-fin`: Financial value weight (default: 0.3)

**Monte Carlo:**
- `--scenarios`: Number of scenarios (default: 100)
- `--volatility`: Budget/market volatility (default: 0.2)
- `--seed`: Random seed (default: 42)

**Output:**
- `--out`: Results JSON file (default: results/opt_result.json)
- `--plot-portfolio`: Portfolio distribution plot (optional)
- `--plot-risk-return`: Risk vs return plot (optional)

**Output JSON Structure:**
```json
{
  "selected_projects": 25,
  "total_budget_allocated": 98500000.0,
  "budget_utilization": 0.985,
  "expected_portfolio_pcv": 65432100.5,
  "horizon_distribution": {
    "1": {"count": 12, "budget": 39400000},
    "2": {"count": 10, "budget": 49250000},
    "3": {"count": 3, "budget": 9850000}
  },
  "recommendations": [...]
}
```

## Using YAML Configuration

Instead of specifying all CLI arguments, use a YAML config file:

```bash
# Create config file (see configs/default.yaml as example)
emd-praxis --config my_config.yaml generate
emd-praxis --config my_config.yaml analyze --inp data.csv --out analyzed.csv
emd-praxis --config my_config.yaml optimize --inp analyzed.csv --budget 50000000
```

**Note:** CLI arguments override config file values.

## Programmatic Usage

You can also use EMD Praxis as a Python library:

```python
from emd_praxis import (
    generate_dataset,
    train_and_eval,
    batch_annotate,
    OptimizeConfig,
    greedy_knapsack
)

# Generate data
df = generate_dataset(n=500, seed=42)

# Train model
model, results = train_and_eval(df, seed=42)
print(f"AUC: {results.auc:.3f}")

# Annotate dataset
analyzed = batch_annotate(df, model)

# Optimize portfolio
config = OptimizeConfig(
    total_budget=50_000_000,
    horizon_pct={"h1": 0.4, "h2": 0.5, "h3": 0.1},
    risk_limits={"h1_max_failure": 0.2, "h2_max_failure": 0.6, "h3_max_failure": 1.0},
    weights={"strategic": 0.7, "financial": 0.3},
    scenarios_n=100,
    budget_volatility=0.2,
    seed=42
)
portfolio = greedy_knapsack(analyzed, config)
print(f"Selected {portfolio['selected_projects']} projects")
```

## Running Tests

Verify your installation by running the test suite:

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=src/emd_praxis --cov-report=term-missing

# Run specific test file
pytest tests/test_optimize.py -v
```

All 62+ tests should pass.

## Next Steps

- **[CLI Reference](CLI-Reference)** - Complete CLI documentation
- **[API Documentation](API-Documentation)** - Detailed API reference
- **[Examples](Examples)** - Real-world usage examples
- **[Visualization Guide](Visualization-Guide)** - Creating custom plots

## Troubleshooting

### Common Issues

**Import Error:**
```bash
ModuleNotFoundError: No module named 'emd_praxis'
```
Solution: Make sure you installed with `pip install -e .`

**File Not Found:**
```bash
FileNotFoundError: Input file not found: data.csv
```
Solution: Check file paths are correct and files exist

**YAML Parse Error:**
```bash
Failed to parse YAML config
```
Solution: Validate YAML syntax (use online YAML validator)

**Model Training Error:**
```bash
ValueError: Input contains NaN
```
Solution: Check input data has no missing values

For more help, open an issue on GitHub.
