# API Documentation

Complete reference for using EMD Praxis programmatically in Python.

## Installation

```python
# Import the package
import emd_praxis

# Or import specific functions
from emd_praxis import (
    generate_dataset,
    train_and_eval,
    batch_annotate,
    save_model,
    load_model,
    OptimizeConfig,
    greedy_knapsack,
    plot_calibration_curve,
    plot_feature_importances,
)
```

---

## Data Generation

### `generate_dataset()`

Generate synthetic R&D project dataset with realistic attributes.

```python
def generate_dataset(n: int, seed: int = 42) -> pd.DataFrame
```

**Parameters:**
- `n` (int): Number of projects to generate (1 to 100,000)
- `seed` (int, optional): Random seed for reproducibility (default: 42)

**Returns:**
- `pd.DataFrame`: Dataset with project attributes and success labels

**Columns:**
- `project_name` (str): Generated project name
- `tech_area` (str): Technology area (14 categories)
- `horizon` (int): Time horizon (1=near, 2=mid, 3=far)
- `budget_musd` (float): Budget in millions USD
- `duration_months` (int): Project duration
- `team_size` (int): Team size
- `complexity` (int): Technical complexity (1-4)
- `novelty` (int): Innovation level (1-4)
- `stakeholder_support` (int): Support level (1-4)
- `market_potential` (int): Market potential (1-4)
- `initial_trl` (int): Starting TRL (1-6)
- `target_trl` (int): Target TRL (initial_trl to 9)
- `success` (int): Ground truth label (0 or 1)
- `success_prob_true` (float): True success probability (0-1)

**Example:**
```python
from emd_praxis import generate_dataset

# Generate 1000 projects
df = generate_dataset(n=1000, seed=42)

print(f"Generated {len(df)} projects")
print(f"Success rate: {df['success'].mean():.1%}")
print(f"Tech areas: {df['tech_area'].nunique()}")
print(df.head())
```

### `save_csv()`

Save DataFrame to CSV with automatic directory creation.

```python
def save_csv(df: pd.DataFrame, path: str) -> None
```

**Parameters:**
- `df` (pd.DataFrame): DataFrame to save
- `path` (str): Output file path

**Example:**
```python
from emd_praxis.data.synthetic_generator import save_csv

df = generate_dataset(500)
save_csv(df, "data/my_dataset.csv")
```

---

## Machine Learning

### `train_and_eval()`

Train GradientBoosting model and evaluate performance.

```python
def train_and_eval(
    df: pd.DataFrame,
    *,
    seed: int = 42,
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 3,
    cv_folds: int = 5
) -> Tuple[GradientBoostingClassifier, MLResult]
```

**Parameters:**
- `df` (pd.DataFrame): Dataset from `generate_dataset()`
- `seed` (int, optional): Random seed (default: 42)
- `n_estimators` (int, optional): Number of boosting trees (default: 200)
- `learning_rate` (float, optional): Learning rate (default: 0.05)
- `max_depth` (int, optional): Maximum tree depth (default: 3)
- `cv_folds` (int, optional): Cross-validation folds (default: 5)

**Returns:**
- `Tuple[GradientBoostingClassifier, MLResult]`:
  - Trained scikit-learn model
  - MLResult dataclass with metrics

**Example:**
```python
from emd_praxis import generate_dataset, train_and_eval

df = generate_dataset(1000, seed=42)
model, results = train_and_eval(
    df,
    seed=42,
    n_estimators=300,
    learning_rate=0.03,
    max_depth=4,
    cv_folds=10
)

print(f"AUC: {results.auc:.3f}")
print(f"Accuracy: {results.acc:.3f}")
print(f"Brier Score: {results.brier:.3f}")

# Top features
for feat, imp in sorted(results.feature_importances.items(),
                        key=lambda x: x[1], reverse=True)[:5]:
    print(f"{feat}: {imp:.3f}")
```

### `MLResult` Dataclass

Container for machine learning evaluation results.

**Attributes:**
- `auc` (float): ROC-AUC score (0-1, higher is better)
- `acc` (float): Accuracy (0-1)
- `brier` (float): Brier score (0-1, lower is better)
- `y_true` (np.ndarray): True labels from test set
- `y_pred_proba` (np.ndarray): Predicted probabilities
- `feature_importances` (Dict[str, float]): Feature importance scores
- `calibration_curve` (Dict[str, Any]): Calibration data (see `generate_calibration_data`)

### `batch_annotate()`

Add success probability predictions to dataset.

```python
def batch_annotate(
    df: pd.DataFrame,
    model: GradientBoostingClassifier
) -> pd.DataFrame
```

**Parameters:**
- `df` (pd.DataFrame): Dataset with feature columns
- `model` (GradientBoostingClassifier): Trained model

**Returns:**
- `pd.DataFrame`: Input data with added columns:
  - `predicted_success_probability` (float): Model prediction (0-1)
  - `risk_level` (str): Risk category (LOW/MEDIUM/HIGH)

**Risk Levels:**
- LOW: success_prob >= 0.66
- MEDIUM: 0.33 <= success_prob < 0.66
- HIGH: success_prob < 0.33

**Example:**
```python
from emd_praxis import generate_dataset, train_and_eval, batch_annotate

df = generate_dataset(500)
model, _ = train_and_eval(df, seed=42)
analyzed = batch_annotate(df, model)

print(analyzed[['project_name', 'predicted_success_probability', 'risk_level']].head())
print(analyzed['risk_level'].value_counts())
```

### `save_model()` and `load_model()`

Persist and load trained models.

```python
def save_model(model: GradientBoostingClassifier, path: str) -> None
def load_model(path: str) -> GradientBoostingClassifier
```

**Parameters:**
- `model` (GradientBoostingClassifier): Trained model to save
- `path` (str): File path (.joblib or .pkl extension)

**Returns:**
- `load_model()`: Loaded model ready for prediction

**Example:**
```python
from emd_praxis import train_and_eval, save_model, load_model

# Train and save
model, _ = train_and_eval(df)
save_model(model, "models/production_model.joblib")

# Load later
loaded_model = load_model("models/production_model.joblib")
predictions = batch_annotate(new_data, loaded_model)
```

### `generate_calibration_data()`

Generate calibration curve data for model evaluation.

```python
def generate_calibration_data(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    n_bins: int = 10
) -> Dict[str, Any]
```

**Parameters:**
- `y_true` (np.ndarray): True binary labels
- `y_pred_proba` (np.ndarray): Predicted probabilities
- `n_bins` (int, optional): Number of bins (default: 10)

**Returns:**
- `Dict[str, Any]`: Calibration data
  - `prob_true` (List[float]): Observed frequencies
  - `prob_pred` (List[float]): Mean predicted probabilities
  - `bin_counts` (List[int]): Samples per bin
  - `n_bins` (int): Number of bins

**Example:**
```python
from emd_praxis.ml.model import generate_calibration_data

# After training
cal_data = generate_calibration_data(results.y_true, results.y_pred_proba, n_bins=10)

# Check calibration
import matplotlib.pyplot as plt
plt.plot(cal_data['prob_pred'], cal_data['prob_true'], 'o-')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('Predicted Probability')
plt.ylabel('Observed Frequency')
plt.show()
```

---

## Portfolio Optimization

### `OptimizeConfig` Dataclass

Configuration for portfolio optimization.

```python
@dataclass
class OptimizeConfig:
    total_budget: float
    horizon_pct: Dict[str, float]
    risk_limits: Dict[str, float]
    weights: Dict[str, float]
    scenarios_n: int
    budget_volatility: float
    seed: int
    score_weights: Dict[str, float] = None
    failure_threshold: float = 0.5
```

**Parameters:**

**Required:**
- `total_budget` (float): Total portfolio budget in USD
- `horizon_pct` (Dict[str, float]): Budget allocation by horizon
  - Keys: "h1", "h2", "h3"
  - Values: Percentages (must sum to 1.0)
- `risk_limits` (Dict[str, float]): Max failure rates by horizon
  - Keys: "h1_max_failure", "h2_max_failure", "h3_max_failure"
  - Values: 0.0 to 1.0
- `weights` (Dict[str, float]): Value component weights
  - Keys: "strategic", "financial"
  - Values: Must sum to 1.0
- `scenarios_n` (int): Number of Monte Carlo scenarios
- `budget_volatility` (float): Volatility for scenario generation (0-1)
- `seed` (int): Random seed for reproducibility

**Optional:**
- `score_weights` (Dict[str, float]): Scoring weights (default: {"pcv": 0.7, "success_prob": 0.3})
- `failure_threshold` (float): Success probability threshold (default: 0.5)

**Example:**
```python
from emd_praxis import OptimizeConfig

config = OptimizeConfig(
    total_budget=100_000_000,
    horizon_pct={"h1": 0.4, "h2": 0.5, "h3": 0.1},
    risk_limits={
        "h1_max_failure": 0.2,
        "h2_max_failure": 0.6,
        "h3_max_failure": 1.0
    },
    weights={"strategic": 0.7, "financial": 0.3},
    scenarios_n=100,
    budget_volatility=0.2,
    seed=42,
    score_weights={"pcv": 0.8, "success_prob": 0.2}
)
```

### `greedy_knapsack()`

Optimize portfolio using greedy knapsack algorithm with risk constraints.

```python
def greedy_knapsack(
    df: pd.DataFrame,
    config: OptimizeConfig
) -> Dict[str, Any]
```

**Parameters:**
- `df` (pd.DataFrame): Analyzed dataset from `batch_annotate()`
  - Must include: `predicted_success_probability`, `budget_musd`, `horizon`
- `config` (OptimizeConfig): Optimization configuration

**Returns:**
- `Dict[str, Any]`: Optimization results
  - `selected_projects` (int): Number of projects selected
  - `total_budget_allocated` (float): Total budget used
  - `budget_utilization` (float): Percentage of budget used (0-1)
  - `expected_portfolio_pcv` (float): Expected Portfolio Capability Value
  - `horizon_distribution` (Dict): Projects and budget per horizon
  - `recommendations` (List[Dict]): Selected projects with details

**Example:**
```python
from emd_praxis import (
    generate_dataset,
    train_and_eval,
    batch_annotate,
    OptimizeConfig,
    greedy_knapsack
)

# Full workflow
df = generate_dataset(1000, seed=42)
model, _ = train_and_eval(df, seed=42)
analyzed = batch_annotate(df, model)

config = OptimizeConfig(
    total_budget=50_000_000,
    horizon_pct={"h1": 0.5, "h2": 0.4, "h3": 0.1},
    risk_limits={"h1_max_failure": 0.1, "h2_max_failure": 0.5, "h3_max_failure": 1.0},
    weights={"strategic": 0.7, "financial": 0.3},
    scenarios_n=100,
    budget_volatility=0.2,
    seed=42
)

portfolio = greedy_knapsack(analyzed, config)

print(f"Selected: {portfolio['selected_projects']} projects")
print(f"Budget: ${portfolio['total_budget_allocated']:,.0f}")
print(f"Utilization: {portfolio['budget_utilization']:.1%}")
print(f"Expected PCV: ${portfolio['expected_portfolio_pcv']:,.0f}")

# Horizon breakdown
for h, data in sorted(portfolio['horizon_distribution'].items()):
    print(f"H{h}: {data['count']} projects, ${data['budget']:,.0f}")

# Top 5 recommended projects
for i, proj in enumerate(portfolio['recommendations'][:5], 1):
    print(f"{i}. {proj['project_name']}: ${proj['budget_musd']}M, "
          f"p={proj['predicted_success_probability']:.2f}, "
          f"risk={proj['risk_level']}")
```

---

## Visualization

### `plot_calibration_curve()`

Plot model calibration curve.

```python
def plot_calibration_curve(
    calibration_data: Dict[str, Any],
    output_path: Optional[str] = None,
    title: str = "Model Calibration Curve",
    figsize: tuple = (8, 6)
) -> None
```

**Parameters:**
- `calibration_data` (Dict): From `MLResult.calibration_curve`
- `output_path` (Optional[str]): File path to save (None = show interactively)
- `title` (str): Plot title
- `figsize` (tuple): Figure size (width, height) in inches

**Example:**
```python
from emd_praxis import train_and_eval, plot_calibration_curve

model, results = train_and_eval(df)
plot_calibration_curve(
    results.calibration_curve,
    output_path="plots/calibration.png",
    title="Model Calibration - Production Dataset"
)
```

### `plot_feature_importances()`

Plot feature importance bar chart.

```python
def plot_feature_importances(
    feature_importances: Dict[str, float],
    output_path: Optional[str] = None,
    title: str = "Feature Importances",
    figsize: tuple = (10, 6),
    top_n: Optional[int] = None
) -> None
```

**Parameters:**
- `feature_importances` (Dict): From `MLResult.feature_importances`
- `output_path` (Optional[str]): File path to save
- `title` (str): Plot title
- `figsize` (tuple): Figure size
- `top_n` (Optional[int]): Show only top N features

**Example:**
```python
from emd_praxis import train_and_eval, plot_feature_importances

model, results = train_and_eval(df)
plot_feature_importances(
    results.feature_importances,
    output_path="plots/importance.png",
    top_n=10
)
```

### `plot_portfolio_distribution()`

Plot portfolio distribution across multiple dimensions.

```python
def plot_portfolio_distribution(
    optimization_result: Dict[str, Any],
    output_path: Optional[str] = None,
    figsize: tuple = (12, 8)
) -> None
```

**Parameters:**
- `optimization_result` (Dict): From `greedy_knapsack()`
- `output_path` (Optional[str]): File path to save
- `figsize` (tuple): Figure size

**Shows:**
- Budget allocation by horizon
- Project count by horizon
- Technology area distribution (pie chart)
- Risk level distribution

**Example:**
```python
from emd_praxis import greedy_knapsack, plot_portfolio_distribution

portfolio = greedy_knapsack(analyzed, config)
plot_portfolio_distribution(
    portfolio,
    output_path="plots/portfolio.png"
)
```

### `plot_risk_vs_return()`

Plot risk vs return scatter for selected projects.

```python
def plot_risk_vs_return(
    recommendations: List[Dict[str, Any]],
    output_path: Optional[str] = None,
    title: str = "Portfolio Projects: Risk vs Return",
    figsize: tuple = (10, 7)
) -> None
```

**Parameters:**
- `recommendations` (List[Dict]): From `optimization_result["recommendations"]`
- `output_path` (Optional[str]): File path to save
- `title` (str): Plot title
- `figsize` (tuple): Figure size

**Shows:**
- X-axis: Success probability (risk)
- Y-axis: Expected value (return proxy)
- Bubble size: Project budget
- Color: Horizon

**Example:**
```python
from emd_praxis import greedy_knapsack, plot_risk_vs_return

portfolio = greedy_knapsack(analyzed, config)
plot_risk_vs_return(
    portfolio["recommendations"],
    output_path="plots/risk_return.png"
)
```

---

## Validation

The `emd_praxis.validation` module provides input validation functions:

- `validate_budget(budget: float)` - Validate budget value
- `validate_optimize_config(config: OptimizeConfig)` - Validate config object
- `validate_analyzed_dataframe(df: pd.DataFrame)` - Validate analyzed dataset
- `validate_generate_params(n: int, seed: int)` - Validate generation params
- `validate_ml_params(...)` - Validate ML hyperparameters

All raise `ValueError` with descriptive messages on validation failure.

---

## Complete Example

```python
"""
Complete EMD Praxis workflow example
"""
from emd_praxis import (
    generate_dataset,
    train_and_eval,
    batch_annotate,
    save_model,
    load_model,
    OptimizeConfig,
    greedy_knapsack,
    plot_calibration_curve,
    plot_feature_importances,
    plot_portfolio_distribution,
    plot_risk_vs_return,
)

# 1. Generate data
print("Generating dataset...")
df = generate_dataset(n=2000, seed=42)
print(f"Generated {len(df)} projects")

# 2. Train model
print("\nTraining model...")
model, results = train_and_eval(
    df,
    seed=42,
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    cv_folds=10
)
print(f"AUC: {results.auc:.3f}")
print(f"Accuracy: {results.acc:.3f}")

# 3. Save model
save_model(model, "models/my_model.joblib")

# 4. Generate plots
plot_calibration_curve(results.calibration_curve, "plots/cal.png")
plot_feature_importances(results.feature_importances, "plots/imp.png", top_n=10)

# 5. Annotate dataset
analyzed = batch_annotate(df, model)
print(f"\nRisk distribution: {analyzed['risk_level'].value_counts()}")

# 6. Optimize portfolio
config = OptimizeConfig(
    total_budget=100_000_000,
    horizon_pct={"h1": 0.5, "h2": 0.4, "h3": 0.1},
    risk_limits={"h1_max_failure": 0.15, "h2_max_failure": 0.5, "h3_max_failure": 1.0},
    weights={"strategic": 0.7, "financial": 0.3},
    scenarios_n=200,
    budget_volatility=0.2,
    seed=42
)

portfolio = greedy_knapsack(analyzed, config)
print(f"\nSelected {portfolio['selected_projects']} projects")
print(f"Budget: ${portfolio['total_budget_allocated']:,.0f} ({portfolio['budget_utilization']:.1%})")

# 7. Visualize portfolio
plot_portfolio_distribution(portfolio, "plots/portfolio.png")
plot_risk_vs_return(portfolio["recommendations"], "plots/risk.png")

print("\nDone! Check plots/ directory for visualizations")
```

## See Also

- [Getting Started](Getting-Started) - Installation and quick start
- [CLI Reference](CLI-Reference) - Command-line interface
- [Examples](Examples) - More code examples
