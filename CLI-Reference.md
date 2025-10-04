# CLI Reference

Complete reference for the EMD Praxis command-line interface.

## Overview

The CLI provides three main commands:
- `generate` - Create synthetic datasets
- `analyze` - Train ML models and predict success
- `optimize` - Optimize portfolio allocation

## Global Options

### `--config`

Load settings from a YAML configuration file.

```bash
emd-praxis --config path/to/config.yaml <command>
```

**Notes:**
- CLI arguments override config file values
- Useful for batch experiments with consistent settings
- See `configs/default.yaml` for example structure

---

## `generate` Command

Generate synthetic R&D project datasets with realistic attributes and success labels.

### Syntax

```bash
emd-praxis generate [OPTIONS]
```

### Options

#### `--n` (integer)
Number of projects to generate.
- **Default:** 1000
- **Range:** 1 to 100,000
- **Example:** `--n 5000`

#### `--seed` (integer)
Random seed for reproducibility.
- **Default:** 42
- **Range:** Any non-negative integer
- **Example:** `--seed 12345`

#### `--out` (string)
Output CSV file path.
- **Default:** `data/projects_synth.csv`
- **Example:** `--out experiments/dataset_v1.csv`
- **Note:** Parent directories created automatically

### Output Format

Generated CSV contains these columns:

| Column | Type | Description |
|--------|------|-------------|
| `project_name` | string | Generated project name |
| `tech_area` | string | Technology area (14 categories) |
| `horizon` | int | Time horizon (1=near, 2=mid, 3=far) |
| `budget_musd` | float | Budget in millions USD |
| `duration_months` | int | Project duration in months |
| `team_size` | int | Team size (people) |
| `complexity` | int | Technical complexity (1-4) |
| `novelty` | int | Innovation level (1-4) |
| `stakeholder_support` | int | Stakeholder support (1-4) |
| `market_potential` | int | Market potential (1-4) |
| `initial_trl` | int | Starting TRL (1-6) |
| `target_trl` | int | Target TRL (initial_trl to 9) |
| `success` | int | Ground truth label (0 or 1) |
| `success_prob_true` | float | True success probability |

### Examples

```bash
# Basic usage
emd-praxis generate --out data/projects.csv

# Large dataset for production
emd-praxis generate --n 10000 --seed 999 --out data/large_dataset.csv

# Using config file
emd-praxis --config configs/default.yaml generate
```

---

## `analyze` Command

Train a machine learning model to predict project success probabilities.

### Syntax

```bash
emd-praxis analyze --inp INPUT --out OUTPUT [OPTIONS]
```

### Required Arguments

#### `--inp` (string)
Input CSV file path containing project data.
- **Required:** Yes
- **Format:** Must include all columns from `generate` output
- **Example:** `--inp data/projects.csv`

#### `--out` (string)
Output CSV file path for analyzed dataset.
- **Required:** No
- **Default:** `data/projects_analyzed.csv`
- **Example:** `--out results/analyzed_v2.csv`

### Model Parameters

#### `--n-estimators` (integer)
Number of boosting stages (trees) in GradientBoosting model.
- **Default:** 200
- **Range:** 10 to 1000
- **Guidance:** More estimators improve accuracy but increase training time
- **Example:** `--n-estimators 500`

#### `--learning-rate` (float)
Learning rate for gradient boosting.
- **Default:** 0.05
- **Range:** 0.001 to 0.5
- **Guidance:** Lower values require more estimators but may generalize better
- **Example:** `--learning-rate 0.1`

#### `--max-depth` (integer)
Maximum depth of individual trees.
- **Default:** 3
- **Range:** 1 to 10
- **Guidance:** Deeper trees capture complex patterns but risk overfitting
- **Example:** `--max-depth 5`

#### `--cv` (integer)
Number of cross-validation folds.
- **Default:** 5
- **Range:** 2 to 10
- **Guidance:** More folds give better estimates but slower training
- **Example:** `--cv 10`

#### `--seed` (integer)
Random seed for train/test split and model initialization.
- **Default:** 42
- **Example:** `--seed 123`

### Output Options

#### `--save-model` (string)
Path to save trained model file.
- **Default:** None (model not saved)
- **Format:** .joblib or .pkl extension
- **Example:** `--save-model models/predictor_v1.joblib`
- **Note:** Use `load_model()` API to load later

#### `--plot-calibration` (string)
Path to save calibration curve plot.
- **Default:** None (no plot generated)
- **Format:** .png, .pdf, .svg
- **Example:** `--plot-calibration plots/calibration.png`
- **Shows:** Predicted vs actual success probabilities

#### `--plot-importance` (string)
Path to save feature importance plot.
- **Default:** None (no plot generated)
- **Format:** .png, .pdf, .svg
- **Example:** `--plot-importance plots/features.png`
- **Shows:** Which features most influence predictions

### Output Format

#### Analyzed CSV
Adds two columns to input data:
- `predicted_success_probability` (float): ML model prediction (0-1)
- `risk_level` (string): Risk category (LOW, MEDIUM, HIGH)

#### JSON Metrics (stdout)
```json
{
  "auc": 0.725,
  "acc": 0.680,
  "brier": 0.215,
  "feature_importances": {
    "budget_musd": 0.21,
    "team_size": 0.18,
    ...
  },
  "calibration_curve": {
    "prob_true": [...],
    "prob_pred": [...],
    "bin_counts": [...],
    "n_bins": 10
  }
}
```

### Examples

```bash
# Basic analysis
emd-praxis analyze --inp data/projects.csv --out data/analyzed.csv

# Production model with all outputs
emd-praxis analyze \
  --inp data/projects.csv \
  --out data/analyzed.csv \
  --n-estimators 300 \
  --learning-rate 0.03 \
  --max-depth 4 \
  --cv 10 \
  --seed 999 \
  --save-model models/production_model.joblib \
  --plot-calibration plots/calibration.png \
  --plot-importance plots/importance.png

# Quick prototyping (fast training)
emd-praxis analyze \
  --inp data/projects.csv \
  --out data/quick_analysis.csv \
  --n-estimators 50 \
  --learning-rate 0.1 \
  --cv 3
```

---

## `optimize` Command

Optimize portfolio project selection under budget and risk constraints.

### Syntax

```bash
emd-praxis optimize --inp INPUT --budget BUDGET [OPTIONS]
```

### Required Arguments

#### `--inp` (string)
Input CSV file with analyzed projects (from `analyze` command).
- **Required:** Yes
- **Must include:** `predicted_success_probability`, `risk_level`
- **Example:** `--inp data/analyzed.csv`

#### `--budget` (float)
Total portfolio budget in USD.
- **Required:** Yes
- **Range:** Positive number
- **Example:** `--budget 100000000` (100M)

### Budget Allocation

#### `--h1` (float)
Percentage of budget for Horizon 1 (near-term).
- **Default:** 0.4 (40%)
- **Range:** 0.0 to 1.0
- **Constraint:** h1 + h2 + h3 must equal 1.0
- **Example:** `--h1 0.5`

#### `--h2` (float)
Percentage of budget for Horizon 2 (mid-term).
- **Default:** 0.5 (50%)
- **Range:** 0.0 to 1.0
- **Example:** `--h2 0.3`

#### `--h3` (float)
Percentage of budget for Horizon 3 (far-term).
- **Default:** 0.1 (10%)
- **Range:** 0.0 to 1.0
- **Example:** `--h3 0.2`

### Risk Constraints

#### `--h1f` (float)
Maximum failure rate for Horizon 1 projects.
- **Default:** 0.2 (20%)
- **Range:** 0.0 to 1.0
- **Interpretation:** Max 20% of H1 projects can have success_prob < 0.5
- **Example:** `--h1f 0.1` (stricter)

#### `--h2f` (float)
Maximum failure rate for Horizon 2 projects.
- **Default:** 0.6 (60%)
- **Range:** 0.0 to 1.0
- **Example:** `--h2f 0.5`

#### `--h3f` (float)
Maximum failure rate for Horizon 3 projects.
- **Default:** 1.0 (100%, no constraint)
- **Range:** 0.0 to 1.0
- **Example:** `--h3f 0.8`

### Scoring Weights

#### `--w-strat` (float)
Weight for strategic value in PCV calculation.
- **Default:** 0.7 (70%)
- **Range:** 0.0 to 1.0
- **Constraint:** w-strat + w-fin must equal 1.0
- **Example:** `--w-strat 0.6`

#### `--w-fin` (float)
Weight for financial value (success probability).
- **Default:** 0.3 (30%)
- **Range:** 0.0 to 1.0
- **Example:** `--w-fin 0.4`

### Monte Carlo Simulation

#### `--scenarios` (integer)
Number of Monte Carlo scenarios for PCV uncertainty.
- **Default:** 100
- **Range:** 10 to 10,000
- **Guidance:** More scenarios = more accurate but slower
- **Example:** `--scenarios 500`

#### `--volatility` (float)
Budget/market volatility standard deviation.
- **Default:** 0.2 (20%)
- **Range:** 0.0 to 1.0
- **Interpretation:** Controls uncertainty in scenario generation
- **Example:** `--volatility 0.15`

#### `--seed` (integer)
Random seed for Monte Carlo reproducibility.
- **Default:** 42
- **Example:** `--seed 777`

### Output Options

#### `--out` (string)
Output JSON file path for optimization results.
- **Default:** `results/opt_result.json`
- **Example:** `--out results/portfolio_v3.json`

#### `--plot-portfolio` (string)
Path to save portfolio distribution plot.
- **Default:** None (no plot generated)
- **Format:** .png, .pdf, .svg
- **Example:** `--plot-portfolio plots/portfolio.png`
- **Shows:** 4-panel layout (budget, counts, tech areas, risk levels)

#### `--plot-risk-return` (string)
Path to save risk vs return scatter plot.
- **Default:** None (no plot generated)
- **Format:** .png, .pdf, .svg
- **Example:** `--plot-risk-return plots/risk_return.png`
- **Shows:** Success probability vs expected value, bubble size = budget

### Output Format

JSON file structure:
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
  "recommendations": [
    {
      "project_name": "Advanced AI/ML Platform Initiative",
      "tech_area": "AI/ML",
      "horizon": 1,
      "budget_musd": 3.5,
      "predicted_success_probability": 0.78,
      "risk_level": "LOW",
      "initial_trl": 4,
      "target_trl": 7,
      "market_potential": 3,
      "score": 2.34
    },
    ...
  ]
}
```

### Examples

```bash
# Basic optimization
emd-praxis optimize \
  --inp data/analyzed.csv \
  --budget 50000000 \
  --out results/portfolio.json

# Custom allocation and strict risk limits
emd-praxis optimize \
  --inp data/analyzed.csv \
  --budget 100000000 \
  --h1 0.6 --h2 0.3 --h3 0.1 \
  --h1f 0.1 --h2f 0.3 --h3f 0.6 \
  --w-strat 0.8 --w-fin 0.2 \
  --scenarios 200 \
  --volatility 0.15 \
  --out results/conservative_portfolio.json

# Full outputs with visualizations
emd-praxis optimize \
  --inp data/analyzed.csv \
  --budget 75000000 \
  --out results/portfolio.json \
  --plot-portfolio plots/portfolio_dist.png \
  --plot-risk-return plots/risk_return.png

# Using config file with budget override
emd-praxis --config configs/default.yaml optimize \
  --inp data/analyzed.csv \
  --budget 200000000
```

---

## Exit Codes

- `0` - Success
- `1` - Error (check logs for details)

## Logging

Logs are written to stderr with timestamps:

```
2025-10-04 14:30:07 - __main__ - INFO - Optimizing portfolio from analyzed.csv
2025-10-04 14:30:07 - __main__ - INFO - Loaded 200 analyzed projects
2025-10-04 14:30:07 - __main__ - INFO - Configuration: budget=$100,000,000, scenarios=100
2025-10-04 14:30:07 - __main__ - INFO - Optimization complete: selected 33 projects
```

## See Also

- [Getting Started](Getting-Started) - Quick start guide
- [API Documentation](API-Documentation) - Programmatic usage
- [Examples](Examples) - Real-world examples
