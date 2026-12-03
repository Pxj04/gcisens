"""Illustrative example for the gcisens SoftwareX manuscript.

Demonstrates the complete workflow on the bundled IBM HR Attrition dataset:
1. Build two contrasting MCDA models on the same criteria domain:
   - a dual-profile ESP-COMET model (regression-estimated weights, interactions),
   - an ESP-SPOTIS model (stakeholder-declared weights, additive distance score).
2. Run variance-based Sobol' sensitivity analysis with local weights (default
   scrambled Sobol' sampler, fixed seed).
3. Inspect the Sensitivity Discrepancy Report and its threshold stability sweep.
4. Validate scores against observed attrition labels (respecting opposite score
   orientations automatically).
5. Compare both models side by side and export CSV, LaTeX, PNG figures and
   standalone HTML reports.

Run from the repository root:  python examples/softwarex_example.py
Outputs are written to examples/output/softwarex/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gcisens import SobolStudy, compare, esp_comet, esp_spotis

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
OUT = HERE / "output" / "softwarex"

df = pd.read_csv(DATA)
criteria = [
    "Age",
    "DistanceFromHome",
    "MonthlyIncome",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "TotalWorkingYears",
    "YearsAtCompany",
]
bounds = np.array([[df[c].min(), df[c].max()] for c in criteria], dtype=float)
labels = df["Attrition"] == "Yes"

# Two attrition-risk profiles (early-career and career-stagnation) and an
# interior reference employee for local-weight sweeps.
esp1 = [25, 25, 2000, 7, 12, 2, 1]
esp2 = [50, 15, 5000, 3, 12, 25, 20]
reference_employee = np.array([40, 12, 4448, 2, 12, 15, 7], dtype=float)

# 1. Dual-profile ESP-COMET (higher score = closer to either risk profile).
comet_model = esp_comet(
    esps=np.array([esp1, esp2], dtype=float),
    bounds=bounds,
    criteria_names=criteria,
)
comet_result = SobolStudy(comet_model, n_samples=2048, seed=42).run(
    reference_point=reference_employee
)
comet_result.validate(df[criteria], labels=labels, top_k=[50, 100])

# 2. ESP-SPOTIS with explicit stakeholder-declared weights (lower = closer to ESP1).
declared_weights = np.array([0.10, 0.10, 0.25, 0.10, 0.15, 0.15, 0.15])
spotis_model = esp_spotis(
    esp=np.array(esp1, dtype=float),
    bounds=bounds,
    weights=declared_weights,
    criteria_names=criteria,
)
spotis_result = SobolStudy(spotis_model, n_samples=2048, seed=42).run(
    reference_point=reference_employee
)
spotis_result.validate(df[criteria], labels=labels, top_k=[50, 100])

# 3. Inspect tables, diagnosis and threshold sensitivity.
print("=== ESP-COMET (dual ESP) ===")
print(comet_result.table().round(4).to_string(index=False))
print("\n--- Sensitivity Discrepancy Report ---")
print(comet_result.diagnosis().to_string(index=False))

sweep = comet_result.sweep_thresholds(
    hidden_st_excess=[0.01, 0.03, 0.05],
    interaction_ratio=[0.2, 0.3, 0.4],
)
print("\n--- Threshold stability sweep (ESP-COMET) ---")
print(sweep.to_string(index=False))

print("\n=== ESP-SPOTIS (declared weights) ===")
print(spotis_result.table().round(4).to_string(index=False))
print("\n--- Validation ---")
print("ESP-COMET :", comet_result.validation)
print("ESP-SPOTIS:", spotis_result.validation)

# 4. Cross-model comparison.
comparison = compare({"ESP-COMET (dual ESP)": comet_result, "ESP-SPOTIS": spotis_result})
print("\n=== Model comparison ===")
print(comparison.table().round(4).to_string())

# 5. Export reusable outputs (CSV, LaTeX, HTML and 300 DPI figures).
OUT.mkdir(parents=True, exist_ok=True)
sweep.to_csv(OUT / "threshold_sweep.csv", index=False)
comparison.to_csv(OUT / "comparison.csv")
comparison.to_latex(
    OUT / "comparison.tex",
    caption="Side-by-side comparison of ESP-COMET (dual ESP) and ESP-SPOTIS.",
    label="tab:softwarex_comparison",
)

for slug, title, res in (
    ("esp_comet", "Sensitivity Discrepancy Report: ESP-COMET (dual ESP)", comet_result),
    ("esp_spotis", "Sensitivity Discrepancy Report: ESP-SPOTIS", spotis_result),
):
    target = OUT / slug
    res.to_csv(target)
    res.to_latex(target / "table_main.tex", caption=f"{title}.", label=f"tab:{slug}")
    res.s2_to_latex(target / "table_s2.tex")
    res.to_html(target / "report.html", title=title)

fig_dir = OUT / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)
for name, plot_fn in (
    ("fig_indices.png", comet_result.plot_indices),
    ("fig_rankings.png", comet_result.plot_rankings),
    ("fig_s2_heatmap.png", comet_result.plot_s2_heatmap),
    ("fig_surface.png", comet_result.plot_surface),
    ("fig_validation.png", comet_result.plot_validation),
):
    ax = plot_fn()
    ax.figure.savefig(fig_dir / name, dpi=300, bbox_inches="tight")
    plt.close(ax.figure)

print(f"\nAll SoftwareX example outputs written to {OUT}/")
