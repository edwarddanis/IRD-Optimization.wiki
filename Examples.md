# Examples

Real-world usage examples and common workflows for EMD Praxis.

## Table of Contents

- [Basic Workflow](#basic-workflow)
- [Custom Model Training](#custom-model-training)
- [Portfolio Optimization Scenarios](#portfolio-optimization-scenarios)
- [Working with Real Data](#working-with-real-data)
- [Batch Experiments](#batch-experiments)
- [Advanced Visualization](#advanced-visualization)

---

## Basic Workflow

### End-to-End Pipeline (CLI)

```bash
# Step 1: Generate synthetic data
emd-praxis generate --out data/projects.csv --n 1500 --seed 42

# Step 2: Train model and analyze
emd-praxis analyze \
  --inp data/projects.csv \
  --out data/analyzed.csv \
  --n-estimators 250 \
  --learning-rate 0.05 \
  --save-model models/my_model.joblib \
  --plot-calibration plots/calibration.png \
  --plot-importance plots/importance.png

# Step 3: Optimize portfolio
emd-praxis optimize \
  --inp data/analyzed.csv \
  --budget 75000000 \
  --h1 0.5 --h2 0.4 --h3 0.1 \
  --h1f 0.15 --h2f 0.5 --h3f 0.9 \
  --out results/portfolio.json \
  --plot-portfolio plots/portfolio.png \
  --plot-risk-return plots/risk_return.png
```

### End-to-End Pipeline (Python API)

```python
from emd_praxis import *

# Generate data
df = generate_dataset(n=1500, seed=42)

# Train model
model, results = train_and_eval(df, seed=42, n_estimators=250)
print(f"Model AUC: {results.auc:.3f}")

# Save model
save_model(model, "models/my_model.joblib")

# Visualize model performance
plot_calibration_curve(results.calibration_curve, "plots/calibration.png")
plot_feature_importances(results.feature_importances, "plots/importance.png")

# Annotate dataset
analyzed = batch_annotate(df, model)

# Configure and optimize
config = OptimizeConfig(
    total_budget=75_000_000,
    horizon_pct={"h1": 0.5, "h2": 0.4, "h3": 0.1},
    risk_limits={"h1_max_failure": 0.15, "h2_max_failure": 0.5, "h3_max_failure": 0.9},
    weights={"strategic": 0.7, "financial": 0.3},
    scenarios_n=100,
    budget_volatility=0.2,
    seed=42
)
portfolio = greedy_knapsack(analyzed, config)

# Visualize portfolio
plot_portfolio_distribution(portfolio, "plots/portfolio.png")
plot_risk_vs_return(portfolio["recommendations"], "plots/risk_return.png")

print(f"Selected {portfolio['selected_projects']} projects")
print(f"Total budget: ${portfolio['total_budget_allocated']:,.0f}")
```

---

## Custom Model Training

### Hyperparameter Tuning

```python
from emd_praxis import generate_dataset, train_and_eval
import pandas as pd

# Generate test data
df = generate_dataset(n=2000, seed=42)

# Grid search over hyperparameters
param_grid = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.03, 0.05, 0.1],
    'max_depth': [3, 4, 5]
}

results_list = []
for n_est in param_grid['n_estimators']:
    for lr in param_grid['learning_rate']:
        for depth in param_grid['max_depth']:
            model, res = train_and_eval(
                df,
                seed=42,
                n_estimators=n_est,
                learning_rate=lr,
                max_depth=depth,
                cv_folds=5
            )
            results_list.append({
                'n_estimators': n_est,
                'learning_rate': lr,
                'max_depth': depth,
                'auc': res.auc,
                'acc': res.acc,
                'brier': res.brier
            })

# Find best model
results_df = pd.DataFrame(results_list)
best = results_df.loc[results_df['auc'].idxmax()]
print("Best hyperparameters:")
print(best)
```

### Cross-Validation Analysis

```python
from emd_praxis import generate_dataset
from sklearn.model_selection import KFold
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import numpy as np

df = generate_dataset(n=1000, seed=42)
features = ["budget_musd", "duration_months", "team_size", "complexity",
            "novelty", "stakeholder_support", "market_potential",
            "initial_trl", "target_trl", "horizon"]
X = df[features].to_numpy(dtype=float)
y = df["success"].astype(int).to_numpy()

# 10-fold cross-validation
kf = KFold(n_splits=10, shuffle=True, random_state=42)
auc_scores = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    model = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, y_pred)
    auc_scores.append(auc)
    print(f"Fold {fold}: AUC = {auc:.3f}")

print(f"\nMean AUC: {np.mean(auc_scores):.3f} ± {np.std(auc_scores):.3f}")
```

---

## Portfolio Optimization Scenarios

### Conservative Portfolio (Low Risk)

```python
from emd_praxis import OptimizeConfig, greedy_knapsack

# Strict risk constraints, favor near-term projects
conservative_config = OptimizeConfig(
    total_budget=100_000_000,
    horizon_pct={"h1": 0.7, "h2": 0.25, "h3": 0.05},  # Favor near-term
    risk_limits={
        "h1_max_failure": 0.05,  # Very strict
        "h2_max_failure": 0.2,   # Strict
        "h3_max_failure": 0.5    # Moderate
    },
    weights={"strategic": 0.5, "financial": 0.5},  # Balance strategic & financial
    scenarios_n=200,
    budget_volatility=0.15,  # Lower volatility
    seed=42
)

portfolio = greedy_knapsack(analyzed_df, conservative_config)
print(f"Conservative portfolio: {portfolio['selected_projects']} projects")
```

### Aggressive Portfolio (High Risk/High Reward)

```python
# Relaxed constraints, more far-term projects
aggressive_config = OptimizeConfig(
    total_budget=100_000_000,
    horizon_pct={"h1": 0.3, "h2": 0.4, "h3": 0.3},  # More far-term
    risk_limits={
        "h1_max_failure": 0.3,   # Relaxed
        "h2_max_failure": 0.7,   # Very relaxed
        "h3_max_failure": 1.0    # No constraint
    },
    weights={"strategic": 0.8, "financial": 0.2},  # Favor strategic value
    scenarios_n=200,
    budget_volatility=0.25,  # Higher volatility
    seed=42
)

portfolio = greedy_knapsack(analyzed_df, aggressive_config)
print(f"Aggressive portfolio: {portfolio['selected_projects']} projects")
```

### Scenario Comparison

```python
import pandas as pd

scenarios = {
    "Conservative": conservative_config,
    "Balanced": OptimizeConfig(
        total_budget=100_000_000,
        horizon_pct={"h1": 0.4, "h2": 0.5, "h3": 0.1},
        risk_limits={"h1_max_failure": 0.2, "h2_max_failure": 0.6, "h3_max_failure": 1.0},
        weights={"strategic": 0.7, "financial": 0.3},
        scenarios_n=100,
        budget_volatility=0.2,
        seed=42
    ),
    "Aggressive": aggressive_config
}

comparison = []
for name, config in scenarios.items():
    result = greedy_knapsack(analyzed_df, config)
    comparison.append({
        'Scenario': name,
        'Projects': result['selected_projects'],
        'Budget ($M)': result['total_budget_allocated'] / 1e6,
        'Utilization': f"{result['budget_utilization']:.1%}",
        'Expected PCV ($M)': result['expected_portfolio_pcv'] / 1e6,
        'H1 Projects': result['horizon_distribution']['1']['count'],
        'H2 Projects': result['horizon_distribution']['2']['count'],
        'H3 Projects': result['horizon_distribution']['3']['count'],
    })

comparison_df = pd.DataFrame(comparison)
print(comparison_df.to_string(index=False))
```

---

## Working with Real Data

### Loading Real Project Data

```python
import pandas as pd
from emd_praxis import train_and_eval, batch_annotate, OptimizeConfig, greedy_knapsack

# Load your real project data
# Must include columns: budget_musd, duration_months, team_size, complexity,
#                       novelty, stakeholder_support, market_potential,
#                       initial_trl, target_trl, horizon, success (for training)
real_data = pd.read_csv("real_projects_historical.csv")

# Ensure required columns exist
required_cols = ["budget_musd", "duration_months", "team_size", "complexity",
                 "novelty", "stakeholder_support", "market_potential",
                 "initial_trl", "target_trl", "horizon", "success"]
assert all(col in real_data.columns for col in required_cols), "Missing required columns"

# Train on historical data
print(f"Training on {len(real_data)} historical projects...")
model, results = train_and_eval(real_data, seed=42, n_estimators=300)
print(f"Model AUC: {results.auc:.3f}")

# Save for future use
from emd_praxis import save_model
save_model(model, "models/real_data_model.joblib")

# Load new proposal data (without success labels)
new_proposals = pd.read_csv("new_proposals_2025.csv")

# Annotate with predictions
analyzed_proposals = batch_annotate(new_proposals, model)

# Optimize portfolio for 2025
config_2025 = OptimizeConfig(
    total_budget=150_000_000,
    horizon_pct={"h1": 0.45, "h2": 0.45, "h3": 0.1},
    risk_limits={"h1_max_failure": 0.15, "h2_max_failure": 0.5, "h3_max_failure": 0.8},
    weights={"strategic": 0.7, "financial": 0.3},
    scenarios_n=200,
    budget_volatility=0.2,
    seed=42
)

portfolio_2025 = greedy_knapsack(analyzed_proposals, config_2025)

# Export recommendations
recommendations_df = pd.DataFrame(portfolio_2025["recommendations"])
recommendations_df.to_csv("recommended_portfolio_2025.csv", index=False)
print(f"Recommended {len(recommendations_df)} projects for funding")
```

### Handling Missing Data

```python
import pandas as pd
import numpy as np

# Load data with potential missing values
df = pd.read_csv("projects_with_missing.csv")

# Strategy 1: Drop rows with missing values
df_clean = df.dropna(subset=["budget_musd", "team_size", "complexity"])

# Strategy 2: Impute with medians
from sklearn.impute import SimpleImputer
numeric_cols = ["budget_musd", "duration_months", "team_size"]
imputer = SimpleImputer(strategy='median')
df[numeric_cols] = imputer.fit_transform(df[numeric_cols])

# Strategy 3: Categorical imputation
df['tech_area'].fillna('Unknown', inplace=True)

# Verify no missing values in critical columns
assert df[required_cols].isna().sum().sum() == 0, "Still have missing values"

# Proceed with training
model, results = train_and_eval(df, seed=42)
```

---

## Batch Experiments

### Multiple Seeds for Robustness

```python
from emd_praxis import generate_dataset, train_and_eval, batch_annotate
import pandas as pd

seeds = [42, 123, 456, 789, 999]
all_results = []

for seed in seeds:
    print(f"Running experiment with seed {seed}...")

    # Generate data
    df = generate_dataset(n=1000, seed=seed)

    # Train model
    model, results = train_and_eval(df, seed=seed, n_estimators=200)

    # Analyze
    analyzed = batch_annotate(df, model)

    # Optimize
    config = OptimizeConfig(
        total_budget=50_000_000,
        horizon_pct={"h1": 0.4, "h2": 0.5, "h3": 0.1},
        risk_limits={"h1_max_failure": 0.2, "h2_max_failure": 0.6, "h3_max_failure": 1.0},
        weights={"strategic": 0.7, "financial": 0.3},
        scenarios_n=100,
        budget_volatility=0.2,
        seed=seed
    )
    portfolio = greedy_knapsack(analyzed, config)

    all_results.append({
        'seed': seed,
        'auc': results.auc,
        'accuracy': results.acc,
        'brier': results.brier,
        'selected_projects': portfolio['selected_projects'],
        'budget_allocated': portfolio['total_budget_allocated'],
        'expected_pcv': portfolio['expected_portfolio_pcv']
    })

# Aggregate results
results_df = pd.DataFrame(all_results)
print("\nAggregated Results:")
print(results_df.describe())
```

### Parameter Sweep

```python
import itertools
import json

# Define parameter ranges
budget_range = [50_000_000, 100_000_000, 150_000_000]
h1_range = [0.3, 0.4, 0.5]
risk_strict_range = [0.1, 0.2, 0.3]

# Generate all combinations
param_combinations = list(itertools.product(budget_range, h1_range, risk_strict_range))

sweep_results = []
for budget, h1, h1_risk in param_combinations:
    h2 = (1.0 - h1) * 0.8  # 80% of remainder
    h3 = 1.0 - h1 - h2

    config = OptimizeConfig(
        total_budget=budget,
        horizon_pct={"h1": h1, "h2": h2, "h3": h3},
        risk_limits={"h1_max_failure": h1_risk, "h2_max_failure": 0.6, "h3_max_failure": 1.0},
        weights={"strategic": 0.7, "financial": 0.3},
        scenarios_n=100,
        budget_volatility=0.2,
        seed=42
    )

    portfolio = greedy_knapsack(analyzed_df, config)

    sweep_results.append({
        'budget': budget,
        'h1_pct': h1,
        'h1_risk_limit': h1_risk,
        'selected_projects': portfolio['selected_projects'],
        'utilization': portfolio['budget_utilization'],
        'expected_pcv': portfolio['expected_portfolio_pcv']
    })

# Save results
with open('parameter_sweep_results.json', 'w') as f:
    json.dump(sweep_results, f, indent=2)

# Find best configuration
best_config = max(sweep_results, key=lambda x: x['expected_pcv'])
print("Best configuration:")
print(json.dumps(best_config, indent=2))
```

---

## Advanced Visualization

### Custom Multi-Plot Dashboard

```python
import matplotlib.pyplot as plt
from emd_praxis import train_and_eval, greedy_knapsack, plot_calibration_curve

# Train model and optimize
model, results = train_and_eval(df, seed=42)
analyzed = batch_annotate(df, model)
portfolio = greedy_knapsack(analyzed, config)

# Create custom dashboard
fig = plt.figure(figsize=(16, 12))

# 1. Calibration curve
ax1 = plt.subplot(2, 3, 1)
cal_data = results.calibration_curve
ax1.plot(cal_data['prob_pred'], cal_data['prob_true'], 'o-', label='Model')
ax1.plot([0, 1], [0, 1], 'k--', label='Perfect')
ax1.set_xlabel('Predicted Probability')
ax1.set_ylabel('Observed Frequency')
ax1.set_title('Model Calibration')
ax1.legend()
ax1.grid(alpha=0.3)

# 2. Feature importances
ax2 = plt.subplot(2, 3, 2)
sorted_features = sorted(results.feature_importances.items(),
                         key=lambda x: x[1], reverse=True)[:8]
features = [f[0] for f in sorted_features]
importances = [f[1] for f in sorted_features]
ax2.barh(range(len(features)), importances)
ax2.set_yticks(range(len(features)))
ax2.set_yticklabels(features)
ax2.set_xlabel('Importance')
ax2.set_title('Top 8 Features')
ax2.invert_yaxis()

# 3. Budget by horizon
ax3 = plt.subplot(2, 3, 3)
horizons = sorted([int(h) for h in portfolio['horizon_distribution'].keys()])
budgets = [portfolio['horizon_distribution'][str(h)]['budget']/1e6 for h in horizons]
ax3.bar(horizons, budgets, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
ax3.set_xlabel('Horizon')
ax3.set_ylabel('Budget ($M)')
ax3.set_title('Budget Allocation')
ax3.set_xticks(horizons)

# 4. Risk distribution
ax4 = plt.subplot(2, 3, 4)
risk_counts = analyzed['risk_level'].value_counts()
ax4.pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%',
        colors=['#2ca02c', '#ff7f0e', '#d62728'])
ax4.set_title('Risk Distribution (All Projects)')

# 5. Selected vs Available
ax5 = plt.subplot(2, 3, 5)
categories = ['Available', 'Selected']
counts = [len(analyzed), portfolio['selected_projects']]
ax5.bar(categories, counts, color=['lightblue', 'darkblue'])
ax5.set_ylabel('Number of Projects')
ax5.set_title('Selection Rate')
for i, v in enumerate(counts):
    ax5.text(i, v, str(v), ha='center', va='bottom')

# 6. Budget utilization
ax6 = plt.subplot(2, 3, 6)
util = portfolio['budget_utilization']
ax6.barh(['Utilization'], [util], color='green')
ax6.set_xlim(0, 1)
ax6.set_xlabel('Percentage')
ax6.set_title(f"Budget Utilization: {util:.1%}")
ax6.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('dashboard.png', dpi=300, bbox_inches='tight')
plt.show()
```

### Comparing Multiple Portfolios

```python
import matplotlib.pyplot as plt
import numpy as np

portfolios = {
    'Conservative': greedy_knapsack(analyzed, conservative_config),
    'Balanced': greedy_knapsack(analyzed, balanced_config),
    'Aggressive': greedy_knapsack(analyzed, aggressive_config)
}

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for idx, (name, portfolio) in enumerate(portfolios.items()):
    ax = axes[idx]

    horizons = [1, 2, 3]
    budgets = [portfolio['horizon_distribution'][str(h)]['budget']/1e6
               for h in horizons]
    counts = [portfolio['horizon_distribution'][str(h)]['count']
              for h in horizons]

    x = np.arange(len(horizons))
    width = 0.35

    ax.bar(x - width/2, budgets, width, label='Budget ($M)', alpha=0.8)
    ax.bar(x + width/2, counts, width, label='Projects', alpha=0.8)

    ax.set_xlabel('Horizon')
    ax.set_title(f'{name}\n{portfolio["selected_projects"]} projects, '
                 f'${portfolio["total_budget_allocated"]/1e6:.1f}M')
    ax.set_xticks(x)
    ax.set_xticklabels([f'H{h}' for h in horizons])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('portfolio_comparison.png', dpi=300)
plt.show()
```

---

## See Also

- [Getting Started](Getting-Started) - Installation guide
- [CLI Reference](CLI-Reference) - Command-line documentation
- [API Documentation](API-Documentation) - Function reference
- [Visualization Guide](Visualization-Guide) - Plotting details
