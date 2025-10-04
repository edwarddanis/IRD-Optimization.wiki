# Visualization Guide

Complete guide to creating publication-ready visualizations with EMD Praxis.

## Overview

EMD Praxis provides four main plotting functions:
1. **Calibration Curve** - Model reliability assessment
2. **Feature Importances** - ML model interpretation
3. **Portfolio Distribution** - Portfolio composition overview
4. **Risk vs Return** - Project risk-return analysis

All plots support:
- File output (PNG, PDF, SVG)
- Interactive display
- Customizable styling
- Automatic directory creation

---

## Calibration Curve

### Purpose

Assess how well predicted probabilities match actual outcomes. A well-calibrated model should have points close to the diagonal line.

### Interpretation

- **On the diagonal**: Perfect calibration
- **Above diagonal**: Underconfident (predicted < actual)
- **Below diagonal**: Overconfident (predicted > actual)

### Basic Usage

```python
from emd_praxis import train_and_eval, plot_calibration_curve

# Train model
model, results = train_and_eval(df, seed=42)

# Plot calibration
plot_calibration_curve(
    results.calibration_curve,
    output_path="plots/calibration.png"
)
```

### CLI Usage

```bash
emd-praxis analyze \
  --inp data/projects.csv \
  --out data/analyzed.csv \
  --plot-calibration plots/calibration.png
```

### Customization

```python
# Custom title and size
plot_calibration_curve(
    results.calibration_curve,
    output_path="plots/calibration_custom.png",
    title="Production Model Calibration - Q4 2025",
    figsize=(10, 8)
)

# Interactive display (no file output)
plot_calibration_curve(results.calibration_curve)
```

### Advanced: Multiple Models Comparison

```python
import matplotlib.pyplot as plt
from emd_praxis import train_and_eval

# Train multiple models
models_results = {}
for n_est in [50, 100, 200, 500]:
    model, res = train_and_eval(df, n_estimators=n_est, seed=42)
    models_results[n_est] = res

# Create comparison plot
fig, ax = plt.subplots(figsize=(10, 8))

for n_est, res in models_results.items():
    cal = res.calibration_curve
    ax.plot(cal['prob_pred'], cal['prob_true'],
            'o-', label=f'n_estimators={n_est}', alpha=0.7)

ax.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration', linewidth=2)
ax.set_xlabel('Mean Predicted Probability', fontsize=12)
ax.set_ylabel('Fraction of Positives', fontsize=12)
ax.set_title('Calibration Comparison Across Models', fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
plt.savefig('calibration_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
```

### What to Look For

✅ **Good Calibration**
- Points cluster near diagonal
- Brier score < 0.20
- Consistent across probability ranges

❌ **Poor Calibration**
- Systematic deviation from diagonal
- Large gaps between predicted/actual
- May need calibration methods (Platt scaling, isotonic regression)

---

## Feature Importances

### Purpose

Identify which features most influence model predictions. Helps with model interpretation and feature engineering.

### Basic Usage

```python
from emd_praxis import train_and_eval, plot_feature_importances

model, results = train_and_eval(df, seed=42)

# Plot all features
plot_feature_importances(
    results.feature_importances,
    output_path="plots/importance.png"
)
```

### CLI Usage

```bash
emd-praxis analyze \
  --inp data/projects.csv \
  --out data/analyzed.csv \
  --plot-importance plots/importance.png
```

### Customization

```python
# Show only top 5 features
plot_feature_importances(
    results.feature_importances,
    output_path="plots/importance_top5.png",
    title="Top 5 Most Important Features",
    figsize=(8, 5),
    top_n=5
)

# Wider plot for many features
plot_feature_importances(
    results.feature_importances,
    output_path="plots/importance_all.png",
    figsize=(12, 8)
)
```

### Advanced: Importance Over Time

```python
import matplotlib.pyplot as plt
import numpy as np

# Train models on increasing dataset sizes
sizes = [100, 250, 500, 1000, 2000]
importance_history = {feat: [] for feat in ["budget_musd", "team_size",
                                             "complexity", "stakeholder_support"]}

for size in sizes:
    df_subset = df.sample(n=size, random_state=42)
    model, res = train_and_eval(df_subset, seed=42, n_estimators=100)

    for feat in importance_history.keys():
        importance_history[feat].append(res.feature_importances.get(feat, 0))

# Plot trends
fig, ax = plt.subplots(figsize=(10, 6))
for feat, values in importance_history.items():
    ax.plot(sizes, values, marker='o', label=feat, linewidth=2)

ax.set_xlabel('Training Set Size', fontsize=12)
ax.set_ylabel('Feature Importance', fontsize=12)
ax.set_title('Feature Importance Stability vs Dataset Size', fontsize=14)
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
plt.savefig('importance_stability.png', dpi=300, bbox_inches='tight')
plt.show()
```

### Interpretation Tips

- **High importance** (>0.15): Key driver of predictions
- **Medium importance** (0.05-0.15): Moderate influence
- **Low importance** (<0.05): Minimal impact, consider removing

**Common High-Importance Features:**
- `budget_musd`: Project budget
- `team_size`: Team size
- `complexity`: Technical complexity
- `stakeholder_support`: Leadership support

---

## Portfolio Distribution

### Purpose

Comprehensive 4-panel visualization of portfolio composition:
1. Budget allocation by horizon
2. Project count by horizon
3. Technology area distribution
4. Risk level distribution

### Basic Usage

```python
from emd_praxis import greedy_knapsack, plot_portfolio_distribution

# Optimize portfolio
portfolio = greedy_knapsack(analyzed, config)

# Visualize
plot_portfolio_distribution(
    portfolio,
    output_path="plots/portfolio.png"
)
```

### CLI Usage

```bash
emd-praxis optimize \
  --inp data/analyzed.csv \
  --budget 100000000 \
  --out results/portfolio.json \
  --plot-portfolio plots/portfolio.png
```

### Customization

```python
# Larger figure for presentations
plot_portfolio_distribution(
    portfolio,
    output_path="plots/portfolio_large.png",
    figsize=(16, 10)
)

# Smaller for reports
plot_portfolio_distribution(
    portfolio,
    output_path="plots/portfolio_compact.png",
    figsize=(10, 6)
)
```

### Advanced: Side-by-Side Comparison

```python
import matplotlib.pyplot as plt
from emd_praxis import greedy_knapsack

# Create multiple portfolios
configs = {
    "Conservative": conservative_config,
    "Balanced": balanced_config,
    "Aggressive": aggressive_config
}

# Generate individual plots
for name, config in configs.items():
    portfolio = greedy_knapsack(analyzed, config)
    plot_portfolio_distribution(
        portfolio,
        output_path=f"plots/portfolio_{name.lower()}.png"
    )

# Or create custom comparison
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for idx, (name, config) in enumerate(configs.items()):
    portfolio = greedy_knapsack(analyzed, config)

    ax = axes[idx]
    horizons = [1, 2, 3]
    budgets = [portfolio['horizon_distribution'][str(h)]['budget']/1e6
               for h in horizons]

    ax.bar(horizons, budgets, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    ax.set_title(f'{name}\n{portfolio["selected_projects"]} projects')
    ax.set_xlabel('Horizon')
    ax.set_ylabel('Budget ($M)')
    ax.set_xticks(horizons)

plt.tight_layout()
plt.savefig('portfolio_comparison_budget.png', dpi=300)
plt.show()
```

### Reading the Visualization

**Panel 1: Budget by Horizon**
- Shows dollar allocation across time horizons
- Look for balance vs concentration

**Panel 2: Project Count by Horizon**
- Number of projects per horizon
- High counts may indicate portfolio diversity

**Panel 3: Technology Areas (Pie Chart)**
- Distribution across tech domains
- Look for over-concentration in one area

**Panel 4: Risk Levels**
- LOW/MEDIUM/HIGH project counts
- Assess overall portfolio risk profile

---

## Risk vs Return

### Purpose

Scatter plot showing relationship between success probability (risk) and expected value (return). Bubble size represents project budget.

### Basic Usage

```python
from emd_praxis import greedy_knapsack, plot_risk_vs_return

portfolio = greedy_knapsack(analyzed, config)

plot_risk_vs_return(
    portfolio["recommendations"],
    output_path="plots/risk_return.png"
)
```

### CLI Usage

```bash
emd-praxis optimize \
  --inp data/analyzed.csv \
  --budget 100000000 \
  --out results/portfolio.json \
  --plot-risk-return plots/risk_return.png
```

### Customization

```python
# Custom title
plot_risk_vs_return(
    portfolio["recommendations"],
    output_path="plots/risk_return_custom.png",
    title="2025 Portfolio: Risk-Return Analysis",
    figsize=(12, 8)
)
```

### Advanced: Annotated Plot

```python
import matplotlib.pyplot as plt
import pandas as pd

recommendations = portfolio["recommendations"]
df_rec = pd.DataFrame(recommendations)

fig, ax = plt.subplots(figsize=(12, 8))

# Plot by horizon with colors
colors = {1: '#1f77b4', 2: '#ff7f0e', 3: '#2ca02c'}
for h in [1, 2, 3]:
    subset = df_rec[df_rec['horizon'] == h]
    if 'market_potential' in subset.columns and 'target_trl' in subset.columns:
        exp_value = (subset['predicted_success_probability'] *
                    subset['market_potential'] *
                    (subset['target_trl'] - subset['initial_trl']))
    else:
        exp_value = subset['predicted_success_probability']

    scatter = ax.scatter(
        subset['predicted_success_probability'],
        exp_value,
        s=subset['budget_musd'] * 50,
        c=colors[h],
        alpha=0.6,
        edgecolors='black',
        linewidth=1,
        label=f'Horizon {h}'
    )

# Add quadrant lines
ax.axhline(y=exp_value.median(), color='gray', linestyle='--',
           alpha=0.5, linewidth=1, label='Median Return')
ax.axvline(x=0.5, color='gray', linestyle='--',
           alpha=0.5, linewidth=1, label='50% Success Threshold')

# Annotate top 3 projects
top_3 = df_rec.nlargest(3, 'predicted_success_probability')
for _, proj in top_3.iterrows():
    if 'market_potential' in proj and 'target_trl' in proj:
        y_val = (proj['predicted_success_probability'] *
                proj['market_potential'] *
                (proj['target_trl'] - proj['initial_trl']))
    else:
        y_val = proj['predicted_success_probability']

    ax.annotate(
        proj['project_name'][:20],
        (proj['predicted_success_probability'], y_val),
        xytext=(10, 10),
        textcoords='offset points',
        fontsize=8,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3),
        arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0')
    )

ax.set_xlabel('Success Probability (Risk)', fontsize=12)
ax.set_ylabel('Expected Value (Return Proxy)', fontsize=12)
ax.set_title('Portfolio Risk-Return Profile with Top Projects', fontsize=14)
ax.legend(loc='upper left', fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 1.05)

plt.tight_layout()
plt.savefig('risk_return_annotated.png', dpi=300, bbox_inches='tight')
plt.show()
```

### Quadrant Interpretation

**Upper Right (High Return, Low Risk)**
- Best projects
- Should be prioritized

**Upper Left (High Return, High Risk)**
- High potential but risky
- Consider risk mitigation

**Lower Right (Low Return, Low Risk)**
- Safe but limited upside
- Filler projects

**Lower Left (Low Return, High Risk)**
- Avoid unless strategic reasons

---

## Complete Visualization Workflow

### Generate All Plots for a Report

```python
from emd_praxis import *

# 1. Load or generate data
df = generate_dataset(n=2000, seed=42)

# 2. Train model
model, results = train_and_eval(df, seed=42, n_estimators=300)

# 3. Create ML visualizations
plot_calibration_curve(
    results.calibration_curve,
    output_path="report/fig1_calibration.png",
    title="Model Calibration Curve"
)

plot_feature_importances(
    results.feature_importances,
    output_path="report/fig2_importance.png",
    title="Feature Importance Analysis",
    top_n=10
)

# 4. Annotate and optimize
analyzed = batch_annotate(df, model)
config = OptimizeConfig(
    total_budget=100_000_000,
    horizon_pct={"h1": 0.4, "h2": 0.5, "h3": 0.1},
    risk_limits={"h1_max_failure": 0.2, "h2_max_failure": 0.6, "h3_max_failure": 1.0},
    weights={"strategic": 0.7, "financial": 0.3},
    scenarios_n=100,
    budget_volatility=0.2,
    seed=42
)
portfolio = greedy_knapsack(analyzed, config)

# 5. Create portfolio visualizations
plot_portfolio_distribution(
    portfolio,
    output_path="report/fig3_portfolio.png"
)

plot_risk_vs_return(
    portfolio["recommendations"],
    output_path="report/fig4_risk_return.png"
)

print("All visualizations saved to report/ directory")
```

### Batch CLI Generation

```bash
#!/bin/bash
# generate_all_plots.sh

# Analyze with plots
emd-praxis analyze \
  --inp data/projects.csv \
  --out data/analyzed.csv \
  --plot-calibration report/fig1_calibration.png \
  --plot-importance report/fig2_importance.png

# Optimize with plots
emd-praxis optimize \
  --inp data/analyzed.csv \
  --budget 100000000 \
  --out results/portfolio.json \
  --plot-portfolio report/fig3_portfolio.png \
  --plot-risk-return report/fig4_risk_return.png

echo "All plots generated in report/ directory"
```

---

## Styling and Formatting

### Export Formats

All plot functions support multiple formats:

```python
# PNG (default, good for web)
plot_calibration_curve(cal_data, output_path="plot.png")

# PDF (vector, good for print)
plot_calibration_curve(cal_data, output_path="plot.pdf")

# SVG (vector, editable)
plot_calibration_curve(cal_data, output_path="plot.svg")

# High-resolution PNG
import matplotlib.pyplot as plt
plot_calibration_curve(cal_data, output_path="plot_hires.png")
# Then manually: plt.savefig("plot_hires.png", dpi=600)
```

### Custom Matplotlib Styling

```python
import matplotlib.pyplot as plt

# Apply style globally
plt.style.use('seaborn-v0_8-darkgrid')  # or 'ggplot', 'bmh', etc.

# Then generate plots
plot_calibration_curve(results.calibration_curve, "plots/styled_cal.png")
plot_feature_importances(results.feature_importances, "plots/styled_imp.png")

# Reset to default
plt.style.use('default')
```

### Publication-Ready Settings

```python
import matplotlib.pyplot as plt

# Set publication parameters
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# Generate plots
plot_calibration_curve(results.calibration_curve, "pub_calibration.pdf")
plot_portfolio_distribution(portfolio, "pub_portfolio.pdf")

# Reset
plt.rcParams.update(plt.rcParamsDefault)
```

---

## Troubleshooting

### Common Issues

**Issue: Plots not saving**
```python
# Make sure parent directory exists (should auto-create, but check)
import os
os.makedirs("plots", exist_ok=True)
plot_calibration_curve(cal_data, output_path="plots/cal.png")
```

**Issue: Interactive display not working**
```python
# Call without output_path
plot_calibration_curve(cal_data)  # No output_path = display

# If still not showing:
import matplotlib.pyplot as plt
plot_calibration_curve(cal_data)
plt.show()  # Force display
```

**Issue: Low-quality images**
```python
# Increase DPI
import matplotlib.pyplot as plt
plt.rcParams['savefig.dpi'] = 300  # Default is often 100
plot_calibration_curve(cal_data, "high_quality.png")
```

**Issue: Plot window too small**
```python
# Increase figsize
plot_calibration_curve(cal_data, figsize=(12, 10))
```

---

## See Also

- [Examples](Examples) - Code examples with visualizations
- [API Documentation](API-Documentation) - Function signatures
- [CLI Reference](CLI-Reference) - Command-line plotting options
