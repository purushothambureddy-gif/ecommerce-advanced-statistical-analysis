# Final Technical & Statistical Audit Report (9-Point Review)

**Reviewer Role:** Senior Data Analyst (Strict Audit Standard)  
**Project Directory:** `C:\Users\purus\OneDrive\Desktop\pr-2`  
**Audited Notebook:** `notebooks/advanced_statistical_analysis.ipynb` (`26` cells total: `13` markdown, `13` code)  
**Dataset:** `data/ecommerce_orders.csv` (`2,400` rows × `17` columns, `0` missing values, `2,400` unique `order_id`, `2,400` unique `customer_id`, balanced `n = 300`/cell across `2 × 4` factorial design)  
**Overall Verdict:** **PASS — All Critical & High-Severity Issues Resolved** (with documented observational and synthetic-data scope limitations)

---

## Executive Summary of Audit Findings & Fixes

During Pass 1 review of raw statistical tables, code, and visual inspection of all 9 PNG plots, **1 critical statistical reporting bug**, **1 critical visualization methodology defect**, **1 data-binning artifact**, **4 chart overlap/readability defects**, and **3 analytical completeness gaps** were identified and fixed before re-running the entire pipeline and notebook end-to-end.

| Severity | Finding (Pass 1) | Root Cause | Resolution Applied & Verified |
| :--- | :--- | :--- | :--- |
| **CRITICAL** | `hc3_wald_F` in Two-Way ANOVA tables was **3× inflated** for `df = 3` terms (`category`: `6081.09` vs classical `2014.18`; interaction: `39.75` vs classical `13.04`; raw interaction: `97.47` vs `29.83`) | `statsmodels` `wald_test_terms(scalar=True)` returns the Wald **χ²** statistic (`df × F`), not the `F(df, df_resid)` statistic | Replaced with explicit backend-agnostic linear restriction matrices `R` passed to `robust_model.f_test(R)` (`HC3`). Verified: `log` `category` HC3 `F = 2027.03`, interaction HC3 `F = 13.25` (`p = 1.41e-08`), raw interaction HC3 `F = 32.49` (`p = 1.40e-20`). Added automated regression assertion (`< 25%` relative diff vs classical `F`). |
| **CRITICAL** | Figure 09 Panel (B) plotted incommensurable effect-size families (`|r_rb|`, `|g_av|`, `ω²`, `ω²_p`) on a **single shared horizontal axis** | Different scales/benchmarks (`ω² = 0.14` is *large*, while `|g| = 0.20` is *small*) invite misleading visual comparisons | Redesigned into **three separate benchmark-scaled sub-axes** (`B1: |r_rb|`, `B2: |g_av|`, `B3: ω² / ω²_p`) with family-specific Small/Medium/Large vertical reference lines. |
| **HIGH** | Initial `run_analysis.py` crashed on SciPy 1.18 `stats.kstest(x, 'norm', args=(mean, sd))` and Bron-Kerbosch CLD recursion | SciPy 1.18 dispatches `'norm'` directly to `ndtr`; CLD adjacency dict contained self-loops | Passed standardized data with explicit `stats.norm.cdf`; removed self-loops from CLD graph. |
| **HIGH** | `nbformat` / `jsonschema` failed to import (`rpds` DLL blocked by Windows Application Control policy) | Rust `.pyd` extension inside `rpds-py` blocked by system policy | Generated valid `nbformat 4.5` JSON directly via stdlib `json` and executed all 13 code cells in a **live `ipykernel` Python 3 kernel** via `jupyter_client` (zero policy bypass). |
| **HIGH** | Visual overlaps in **Figures 03, 05, 08, and 09** (x-tick collisions in 03; Region legend/stats box covering `$73.39` & `$69.36` in 05B; negative-pair labels crossing null line in 08A; major gridlines slicing text & dark-on-dark `"Sig"` in 08B; Panel A legend overlapping text & Panel B y-labels colliding with Panel A in 09) | Tight layout defaults and dark background contrast threshold too high | Fixed margins, label placements, `ax.grid(False)` + white cell dividers + `|log_mat| > 0.72` white text threshold on 08B, legend placement below 09A, and `(B1)` y-axis orientation in 09. Re-inspected every PNG visually. |
| **MEDIUM** | Figure 01 Panel (D) showed discrete **CSAT bin-aliasing** spikes/gaps | `20` uniform bins over `[1.0, 5.0]` mixed 2 vs 3 rounded `0.1`-step CSAT values per bin | Switched to exact `0.1`-aligned bins (`np.arange(0.95, 5.10, 0.1)`), honestly revealing the ceiling spike at `5.0`. |
| **MEDIUM** | Pass 1 normality suite omitted **per-cell (`n = 300`) checks** and **One-Way ANOVA residuals** | Only pooled/tier metrics and Two-Way residuals were tabulated | Added `run_cell_normality_checks` (`8/8` cells pass Shapiro-Wilk & Lilliefors KS) and `One-Way ANOVA residuals (log_order_value ~ category)` (revealing a 3rd Lilliefors vs naive KS decision reversal!). |
| **LOW** | Hardcoded `"all 6 pairs differ"` string in Figure 05; minor float64 `0.0` p-value phrasing ambiguity; marginal variance inflation under interaction unexplained | Static annotation text and omitted underflow footnote | Replaced with dynamic `n_tukey_sig/n_tukey_tot`; added explicit IEEE-754 underflow (`p < 1e-300` → report as `p < 0.0001`) and Simpson's-style marginal variance inflation explanations. |

---

## Detailed 9-Point Audit Scorecard

### 1. Whether Every Hypothesis Is Correctly Formulated — **PASS**
- **Two-sample t-tests:** Formal two-sided $H_0: \mu_{\text{Prime}} = \mu_{\text{Standard}}$ vs $H_1: \mu_{\text{Prime}} \neq \mu_{\text{Standard}}$ at $\alpha = 0.05$ (no post-hoc one-sided p-hacking). Log-scale test explicitly framed as geometric mean ratio $= 1.0$.
- **Mann-Whitney U tests:** Correctly formulated as **stochastic dominance** ($H_0: P(X > Y) + 0.5\,P(X = Y) = 0.5$), *not* misstated as equality of medians. Location-shift plausibility (`IQR ratio` + Brown-Forsythe `p`) explicitly audited.
- **One-Way ANOVA:** Omnibus $H_0$: all $k$ means equal vs $H_1$: at least one differs (`category` expected effect; `region` true-null benchmark).
- **Two-Way ANOVA:** Three distinct pairs ($H_{0A}$, $H_{0B}$, $H_{0AB}$) clearly defined under sum-to-zero contrasts.
- **Normality & Variance checks:** Formal $H_0$ / $H_1$ stated before interpreting diagnostics.

### 2. Whether Each Statistical Test Is Appropriate — **PASS**
- **Independence verified:** `2,400` unique `order_id` and `2,400` unique `customer_id` (zero customer pseudo-replication).
- **Right-skewed / heteroscedastic `order_value`:** Analyzed primarily on variance-stabilized `ln(order_value)` (back-transformed to % lift / geometric mean ratios), corroborated on raw USD with **Welch's t-test**, **Welch's One-Way ANOVA**, **Games-Howell**, **HC3-robust Two-Way ANOVA**, and **Mann-Whitney U / Kruskal-Wallis**.
- **Strongly right-skewed `delivery_days`:** Tested with **Mann-Whitney U** (not parametric t-test).
- **Bounded `[1.0, 5.0]` `customer_satisfaction`:** Tested with Welch t-test and corroborated with Mann-Whitney U due to ceiling clustering at `5.0`.
- **True-null check included:** `region` (`F = 0.727`, `p = 0.5359`, `ω² = 0.0000`) demonstrates proper non-rejection interpretation.

### 3. Whether Normality and Variance Assumptions Are Checked — **PASS**
- **Shapiro-Wilk** (accurate for $n \le 5000$; max `n = 2,400`) **and Lilliefors-corrected Kolmogorov-Smirnov** (`statsmodels.stats.diagnostic.lilliefors`, `pvalmethod='table'`) run on pooled metrics, tier splits, **One-Way ANOVA residuals**, **Two-Way ANOVA residuals**, and **all 8 individual factorial cells** (`n = 300/cell`).
- **Naive KS vs Lilliefors Audit:** Demonstrated **3 genuine decision reversals** at $\alpha = 0.05$ where omitting Lilliefors failed to reject non-normality:
  - `log_order_value (Prime)`: Lilliefors `p <= 0.001` vs Naive KS `p = 0.0550`
  - `log_order_value (Standard)`: Lilliefors `p = 0.0130` vs Naive KS `p = 0.1873`
  - `One-Way ANOVA residuals (log_order_value ~ category)`: Lilliefors `p = 0.0036` vs Naive KS `p = 0.1476`
- **Two-Way ANOVA Residuals (`ln(order_value)`):** Pass both formal tests (Shapiro `W = 0.9991`, `p = 0.2621`; Lilliefors `D = 0.0174`, `p = 0.0817`; skew `-0.042`, excess kurtosis `0.060`), and **8/8 individual cells** pass Shapiro-Wilk (`p = 0.1515`–`0.8753`) and Lilliefors (`p = 0.0593`–`0.9442`).
- **Homogeneity of Variance:** **Brown-Forsythe** (`center='median'` Levene's), mean Levene, Fligner-Killeen, and Hartley $F_{\max}$ audited. Raw USD across 8 cells has severe heteroscedasticity (`F_max = 37.75`, `BF p = 7.31e-133`), collapsed by `ln` transform to `F_max = 1.32` (`BF F = 1.64`, `p = 0.1209`). Marginal `tier` rejection on `ln(order_value)` (`p = 2.47e-06`) is correctly explained by interaction-induced spread inflation.
- **Influence / Outliers:** Max Cook's distance `0.00536` (`0` observations `> 0.5`); `0.29%` of standardized residuals exceed `|3|` (expected under Normal: `0.27%`).

### 4. Whether Confidence Intervals and Effect Sizes Are Correctly Calculated — **PASS**
- **Two-sample t-tests:** Welch-Satterthwaite 95% CIs, back-transformed % lift CIs (`exp(CI) - 1`), pooled Cohen's $d$, Hedges' $g$ (exact noncentral-$t$ 95% CI), and average-variance Hedges' $g_{\text{av}}$ (stratified bootstrap 95% CI, 3,000 resamples).
- **Mann-Whitney U:** Exact Hodges-Lehmann shift across all `1.44M` pairwise differences (`-2.80 days`, 95% CI `[-2.90, -2.70]`), tie-corrected Lehmann rank CI, CLES (`0.052`, bootstrap 95% CI `[0.044, 0.061]`), rank-biserial $r_{rb} = 2f - 1$ (`-0.895`, 95% CI `[-0.911, -0.878]`), and Rosenthal $r$ (`0.775`). Cross-checked against `scipy.stats.mannwhitneyu` (`U = 75,291.5`).
- **One-Way ANOVA:** $\eta^2$, less-biased $\omega^2$, Kruskal-Wallis $\varepsilon^2_H$, and exact Steiger (2004) noncentral-F **95% and 90% CIs** (explaining why 90% aligns with the one-sided $\alpha = 0.05$ F boundary).
- **Two-Way ANOVA:** Distinguishes total $\eta^2$, **partial $\eta^2_p$** (explicitly noting partial values do not sum to 1), and **partial $\omega^2_p$**, with exact 95% and 90% noncentral-F CIs.

### 5. Whether the Two-Way ANOVA Interaction Is Interpreted Correctly — **PASS**
- Balanced `2 × 4` design (`n = 300/cell`); Type II SS and Type III SS (sum-to-zero contrasts) agree within `2.73e-12`!
- Significant ordinal interaction (`F(3, 2392) = 13.04`, `p = 1.90e-08`; HC3 Wald `F = 13.25`, `p = 1.41e-08`; partial `η²_p = 0.0161`, partial `ω²_p = 0.0148`).
- Main effects are explicitly **NOT** interpreted in isolation; decomposed via **pooled-MSE simple effects** (Holm-Bonferroni adjusted across 4 categories) + unpooled **Welch sensitivity check**:
  - **Electronics:** `+29.0%` (`+$40.31`), 95% CI `[+21.7%, +36.7%]`, Holm `p = 4.40e-17` (significant)
  - **Home & Kitchen:** `+25.7%` (`+$19.92`), 95% CI `[+18.6%, +33.1%]`, Holm `p = 4.29e-14` (significant)
  - **Apparel:** `+12.9%` (`+$7.17`), 95% CI `[+6.6%, +19.7%]`, Holm `p = 7.62e-05` (significant)
  - **Books & Media:** `+2.2%` (`+$0.73`), 95% CI `[-3.5%, +8.3%]`, Holm `p = 0.4524` (**not significant**)

### 6. Whether Tukey HSD Is Correctly Applied — **PASS**
- **Gated on omnibus rejection:** Applied to `category` (`6` pairs; `6/6` rejected; `statsmodels` vs `scipy.stats.tukey_hsd` max `|p-adj|` diff verified) and **properly withheld** from non-significant `region`.
- **Two-Way 8-cell Tukey HSD:** Applied across all `28` cell pairs (`FWER α = 0.05`); `27/28` rejected and only `Prime | Books & Media` vs `Standard | Books & Media` is non-significant (`p-adj = 0.9953`, `-2.2%`). Power tradeoff vs 4 planned Holm simple contrasts explicitly explained.
- **Games-Howell corroboration:** Run in raw USD to protect dollar-space pairwise intervals under heteroscedasticity.
- **Compact Letter Display (CLD):** Category `{'Electronics': 'a', 'Home & Kitchen': 'b', 'Apparel': 'c', 'Books & Media': 'd'}`; 8 cells give `Books & Media` Prime & Standard sharing `'g'`.

### 7. Whether All Visualizations Are Statistically Meaningful — **PASS**
- All 9 figures regenerated and visually audited post-fix:
  - Proper point-range/CI plots (no truncated-axis bar charts on non-zero scales).
  - Exact `0.1`-step CSAT bins (zero aliasing).
  - Separate benchmark axes in Figure 09 (`B1`, `B2`, `B3`) — no mixed effect-size scales.
  - Zero text, legend, or gridline collisions; colorblind-safe Okabe-Ito-inspired palette.

### 8. Whether Every Notebook Cell Executes Successfully — **PASS**
- `notebooks/advanced_statistical_analysis.ipynb`: **26 cells total**, **13/13 code cells executed** in live `ipykernel` Python 3.14.8 kernel, **`0` errors**, **`0` empty code cell outputs**, all programmatic audit assertions passed (including HC3 Wald `F` scale regression guard and PNG file-size checks).

### 9. Whether Conclusions Are Supported by Actual Outputs — **PASS**
- Every numerical claim in markdown cells is dynamically formatted directly from live computed `results` dicts/dataframes (zero stale hardcoded test values).
- Explicit **observational association ≠ causation** warning, **synthetic data disclosure**, cross-sectional LTV/frequency caveat, and Holm-Bonferroni study-wide multiplicity table (`6/7` primary tests remain rejected; `region` true-null remains non-significant, `p = 0.5359`).

---

## Remaining Environment / Non-Statistical Notes
1. **`rpds-py` DLL Block (OS Policy):** Windows Application Control blocks the `rpds` binary used by `jsonschema`/`nbformat`/`nbconvert`. This does not affect data analysis, plots, or notebook validity in Jupyter/VS Code; `run_analysis.py` executes `.ipynb` directly via `jupyter_client` + `ipykernel` without invoking `rpds`.
2. **Benign `pyzmq` Handle-Teardown Exit Code (`-1073741816` / `0xC0000008`):** After `run_analysis.py` prints `DONE`, finishes all writes, and passes all `13/13` notebook cells with `0` errors, the Windows `pyzmq` / `ipykernel` client teardown raises `STATUS_INVALID_HANDLE` (`0xC0000008`) on interpreter exit under Python 3.14.8. All output files, CSVs, JSONs, plots, and the executed `.ipynb` are verified complete and non-empty.
3. **Observational Study Caveat:** Real marketplace Prime analysis requires randomized experiments or quasi-experimental adjustment (e.g., DiD / matching) to isolate causal lift from member self-selection.
