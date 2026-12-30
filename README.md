# Advanced Statistical Analysis — E-Commerce Membership & Category Study

A reproducible, audit-grade statistical analysis project evaluating **order value**, **delivery speed**, and **customer satisfaction (CSAT)** across Prime vs Standard orders, product categories, and shipping regions.

> **Observational & Synthetic Data Disclosure:** The dataset (`2,400` orders × `17` columns) is synthetically generated (`src/data_generator.py`, `seed=42`) to benchmark rigorous inferential methodology. Because real-world `membership_tier` is self-selected rather than randomly assigned, Prime-vs-Standard findings represent **statistical associations**, not causal treatment effects.

---

## Project Structure

```text
pr-2/
├── data/
│   ├── ecommerce_orders.csv                 # Generated dataset (2,400 rows x 17 columns)
│   └── data_dictionary.md                   # Column definitions, units & design notes
├── notebooks/
│   └── advanced_statistical_analysis.ipynb  # Fully executed 26-cell analysis notebook
├── src/
│   ├── __init__.py
│   ├── data_generator.py                    # Reproducible balanced 2x4 factorial DGP
│   ├── statistical_tests.py                 # Audited hypothesis-testing suite & CIs
│   └── visualization.py                     # 9 publication-grade statistical plots
├── outputs/
│   ├── plots/                               # 9 high-DPI PNG figures (visually audited)
│   ├── tables/                              # 11 structured CSV output tables
│   ├── statistical_results.json             # Complete JSON archive of test results
│   ├── execution_summary.json               # Pipeline & notebook validation summary
│   ├── audit_report.md                      # Strict 9-point Senior Data Analyst audit
│   └── Project_Report_Easy_Guide.docx       # Plain-English 13-page Word report
├── run_analysis.py                          # End-to-end reproducible runner
├── requirements.txt                         # Python package dependencies
├── .gitignore
└── README.md
```

---

## Statistical Methods Implemented

1. **Normality Diagnostics:** Shapiro-Wilk + **Kolmogorov-Smirnov with Lilliefors correction** (`statsmodels.stats.diagnostic.lilliefors`, `pvalmethod='table'`), benchmarked directly against naive KS across pooled metrics, tiers, One-Way residuals, Two-Way residuals, and all **8 individual factorial cells** (`n = 300/cell`).
2. **Homogeneity of Variance:** Brown-Forsythe (median-centered Levene), classical Levene, Fligner-Killeen, and Hartley's $F_{\max}$.
3. **Independent Two-Sample t-Test:** Welch's t-test (primary, Satterthwaite df) + Student sensitivity, 95% CIs, pooled Cohen's $d$, Hedges' $g$ (exact noncentral-$t$ CI), and average-variance Hedges' $g_{\text{av}}$ (stratified bootstrap 95% CI, 3,000 resamples).
4. **Mann-Whitney U Test:** Exact **stochastic dominance** hypotheses, tie-corrected $z$, exact **Hodges-Lehmann shift** (median of all `1.44M` pairwise differences) with tie-corrected Lehmann 95% CI, **CLES** (bootstrap 95% CI), rank-biserial $r_{rb}$, and Rosenthal $r$.
5. **One-Way ANOVA:** OLS ANOVA (`scipy.stats.f_oneway` cross-checked), **Welch's One-Way ANOVA**, and **Kruskal-Wallis H** ($\varepsilon^2_H$), with $\eta^2$, $\omega^2$, and exact noncentral-F **95% and 90% CIs** — tested on both `category` (significant) and `region` (true-null check).
6. **Two-Way Factorial ANOVA:** Balanced `2 × 4` design (`membership_tier × category`), sum-to-zero contrasts, **Type III SS** (cross-verified vs Type II SS), **HC3-robust Wald F-tests** (computed via `f_test(R)`, *not* mislabeled χ²), $\eta^2$, partial $\eta^2_p$, partial $\omega^2_p$, Cook's distance diagnostics, and **Holm-Bonferroni pooled simple effects** (+ unpooled Welch sensitivity).
7. **Post-Hoc Analysis:** **Tukey HSD** (One-Way `category` 6 pairs + Two-Way 8-cell 28 pairs, cross-checked vs `scipy.stats.tukey_hsd`, Compact Letter Display) and **Games-Howell** (heteroscedasticity-robust raw USD), properly withheld from non-significant `region`.

---

## Key Verified Results (`α = 0.05`)

| Analysis | Statistic & p-value | 95% CI / Key Lift | Effect Size | Decision |
| :--- | :--- | :--- | :--- | :--- |
| **t-test (Welch): `ln(order_value)`** (Prime vs Std) | `t(2370.4) = 5.65`, `p = 1.77e-08` | **+17.0%** GM lift `[+10.8%, +23.5%]` | `g_av = 0.231` (small) | Reject $H_0$* |
| **t-test (Welch): `order_value` (raw USD)** | `t(2240.2) = 6.75`, `p = 1.87e-11` | **+$17.95** `[$12.73, $23.16]` | `g_av = 0.275` (small) | Reject $H_0$* |
| **t-test (Welch): `CSAT`** (Prime vs Std) | `t(2334.3) = 17.01`, `p = 2.86e-61` | **+0.39 pts** `[+0.35, +0.44]` | `g_av = 0.694` (medium) | Reject $H_0$ |
| **Mann-Whitney U: `delivery_days`** | `U = 75,291.5`, `p < 0.0001` | HL shift **-2.80d** `[-2.90, -2.70]` | `r_rb = -0.895` (large) | Reject $H_0$ |
| **One-Way ANOVA: `category`** (`ln(USD)`) | `F(3, 2396) = 1897.00`, `p < 0.0001` | Welch `F = 1920.57`, Tukey `6/6` sig | `ω² = 0.703` (large) | Reject $H_0$ |
| **One-Way ANOVA: `region`** (null check) | `F(3, 2396) = 0.73`, `p = 0.5359` | `η²` 95% CI `[0.0000, 0.0036]` | `ω² = 0.000` (negligible) | Fail to reject (no Tukey) |
| **Two-Way Interaction: `tier × category`** | `F(3, 2392) = 13.04`, `p = 1.90e-08` | HC3 Wald `F = 13.25`, `p = 1.41e-08` | `ω²_p = 0.015` (small) | Reject $H_0$ |

*\*Pooled Prime-vs-Standard AOV gap must be qualified by the significant interaction:*
- **Electronics:** **+29.0%** (`+$40.31`), Holm `p = 4.40e-17`
- **Home & Kitchen:** **+25.7%** (`+$19.92`), Holm `p = 4.29e-14`
- **Apparel:** **+12.9%** (`+$7.17`), Holm `p = 7.62e-05`
- **Books & Media:** **+2.2%** (`+$0.73`), Holm `p = 0.4524` (**not significant**; also `p-adj = 0.9953` in 8-cell Tukey HSD)

---

## How to Reproduce

```powershell
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Run the complete pipeline (data -> stats -> tables -> 9 plots -> live notebook execution)
python run_analysis.py
```

**Environment Note:** On systems where Windows Application Control blocks the `rpds` Rust DLL (used by `jsonschema`/`nbformat`), `run_analysis.py` executes the `nbformat 4.5` notebook directly via `jupyter_client` + `ipykernel` and serializes outputs using Python's built-in `json` module—requiring zero policy workarounds.

See [`outputs/audit_report.md`](outputs/audit_report.md) for the complete 9-point Senior Data Analyst audit log and defect resolutions, and [`outputs/Project_Report_Easy_Guide.docx`](outputs/Project_Report_Easy_Guide.docx) for the plain-English 13-page Word guide with all 9 charts embedded.
