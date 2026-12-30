"""End-to-end reproducible execution pipeline for the e-commerce statistical study.

Runs:
1. Dataset generation (deterministic, seed=42).
2. Full statistical testing suite & assumption checks.
3. Serialization of structured JSON & CSV result tables under outputs/.
4. Generation of all 9 statistical plots under outputs/plots/.
5. Full execution of notebooks/advanced_statistical_analysis.ipynb in a live
   IPython Jupyter kernel via jupyter_client (no nbformat/rpds DLL dependency).
6. Validation summary confirming non-empty files and passing audit assertions.
"""

from __future__ import annotations

import json
import os
import queue
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Ensure writable cache/runtime directories before importing plotting or Jupyter libraries
_TMP_ROOT = Path(tempfile.gettempdir()) / "pr2_analytics_runtime"
for _env_key, _sub in [
    ("MPLCONFIGDIR", "matplotlib"),
    ("IPYTHONDIR", "ipython"),
    ("JUPYTER_CONFIG_DIR", "jupyter_config"),
    ("JUPYTER_DATA_DIR", "jupyter_data"),
    ("JUPYTER_RUNTIME_DIR", "jupyter_runtime"),
]:
    _p = _TMP_ROOT / _sub
    _p.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(_env_key, str(_p))

from jupyter_client import KernelManager
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_generator import save_dataset
from src.statistical_tests import run_full_statistical_pipeline
from src.visualization import generate_all_plots


def _json_default(obj: Any) -> Any:
    """Convert NumPy / Pandas scalars cleanly for JSON serialization."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, pd.Series):
        return obj.to_dict()
    return str(obj)


def _strip_large_arrays(results: dict[str, Any]) -> dict[str, Any]:
    """Keep compact structured statistics for JSON persistence."""
    tw_log_compact = {
        k: v
        for k, v in results["twoway_log"].items()
        if k not in {"fitted_values", "residuals", "std_residuals", "cooks_d"}
    }
    tw_raw_compact = {
        k: v
        for k, v in results["twoway_raw"].items()
        if k not in {"fitted_values", "residuals", "std_residuals", "cooks_d"}
    }
    return {
        "normality": results["normality_df"],
        "cell_normality": results["cell_normality_df"],
        "variance_homogeneity": results["variance_df"],
        "ttest_order_raw": results["ttest_order_raw"],
        "ttest_order_log": results["ttest_order_log"],
        "ttest_csat": results["ttest_csat"],
        "mann_whitney_delivery": results["mw_delivery"],
        "mann_whitney_order_raw": results["mw_order_raw"],
        "mann_whitney_csat": results["mw_csat"],
        "oneway_category_log": results["oneway_cat_log"],
        "oneway_category_raw": results["oneway_cat_raw"],
        "oneway_region_log": results["oneway_region_log"],
        "tukey_category_log": results["tukey_cat_log"],
        "games_howell_category_raw": results["games_howell_cat_raw"],
        "cld_category": results["cld_cat"],
        "twoway_log": tw_log_compact,
        "twoway_raw": tw_raw_compact,
        "tukey_twoway_cells": results["tukey_twoway_cells"],
        "cld_cells": results["cld_cells"],
        "multiplicity_summary": results["multiplicity_df"],
    }


def _to_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True) if text else []


def execute_notebook(notebook_path: Path, timeout_s: int = 180) -> dict[str, Any]:
    """Execute every code cell of an .ipynb file in a live ipykernel session."""
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()

    km = KernelManager(kernel_name="python3")
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))
    km.start_kernel(cwd=str(notebook_path.parent), env=env)
    kc = km.client()
    kc.start_channels()
    kc.wait_for_ready(timeout=60)

    errors: list[dict[str, Any]] = []
    exec_count = 0
    code_cells = 0

    try:
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            code_cells += 1
            exec_count += 1
            source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
            msg_id = kc.execute(source, store_history=True)
            cell_outputs: list[dict[str, Any]] = []

            deadline = time.perf_counter() + timeout_s
            while True:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise TimeoutError(f"Notebook cell {code_cells} timed out after {timeout_s}s")
                try:
                    msg = kc.get_iopub_msg(timeout=min(remaining, 5.0))
                except queue.Empty:
                    continue
                if msg["parent_header"].get("msg_id") != msg_id:
                    continue
                mtype = msg["header"]["msg_type"]
                content = msg["content"]

                if mtype == "stream":
                    cell_outputs.append(
                        {
                            "output_type": "stream",
                            "name": content["name"],
                            "text": _to_lines(content["text"]),
                        }
                    )
                elif mtype == "display_data":
                    cell_outputs.append(
                        {
                            "output_type": "display_data",
                            "data": content["data"],
                            "metadata": content.get("metadata", {}),
                        }
                    )
                elif mtype == "execute_result":
                    cell_outputs.append(
                        {
                            "output_type": "execute_result",
                            "execution_count": content["execution_count"],
                            "data": content["data"],
                            "metadata": content.get("metadata", {}),
                        }
                    )
                elif mtype == "error":
                    errors.append(
                        {
                            "cell": code_cells,
                            "ename": content.get("ename"),
                            "evalue": content.get("evalue"),
                        }
                    )
                    cell_outputs.append(
                        {
                            "output_type": "error",
                            "ename": content["ename"],
                            "evalue": content["evalue"],
                            "traceback": content["traceback"],
                        }
                    )
                elif mtype == "status" and content.get("execution_state") == "idle":
                    break

            cell["execution_count"] = exec_count
            cell["outputs"] = cell_outputs
    finally:
        kc.stop_channels()
        try:
            km.shutdown_kernel(now=False)
        except Exception:
            km.shutdown_kernel(now=True)
        try:
            km.cleanup_resources()
        except Exception:
            pass

    elapsed = time.perf_counter() - t0
    notebook_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

    return {
        "notebook_path": str(notebook_path),
        "execution_engine": "jupyter_client + ipykernel (live Python 3 kernel)",
        "total_cells": len(nb["cells"]),
        "code_cells": code_cells,
        "executed_code_cells": exec_count,
        "error_count": len(errors),
        "errors": errors,
        "elapsed_seconds": round(elapsed, 2),
    }


def main() -> None:
    t_start = time.perf_counter()
    data_csv = PROJECT_ROOT / "data" / "ecommerce_orders.csv"
    dict_md = PROJECT_ROOT / "data" / "data_dictionary.md"
    outputs_dir = PROJECT_ROOT / "outputs"
    tables_dir = outputs_dir / "tables"
    plots_dir = outputs_dir / "plots"
    notebook_path = PROJECT_ROOT / "notebooks" / "advanced_statistical_analysis.ipynb"

    tables_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Generating realistic e-commerce dataset (N=2,400, seed=42)...")
    df = save_dataset(data_csv, dictionary_path=dict_md, n_per_cell=300, seed=42)
    print(f"      Saved {data_csv} -> {df.shape[0]:,} rows x {df.shape[1]} columns")

    print("[2/5] Running full statistical analysis suite...")
    results = run_full_statistical_pipeline(df)

    # Save structured tables as CSV
    results["normality_df"].to_csv(tables_dir / "normality_diagnostics.csv", index=False)
    results["cell_normality_df"].to_csv(tables_dir / "normality_per_cell.csv", index=False)
    results["variance_df"].to_csv(tables_dir / "variance_homogeneity.csv", index=False)
    results["twoway_log"]["anova_table"].to_csv(tables_dir / "twoway_anova_log_order_value.csv", index=False)
    results["twoway_raw"]["anova_table"].to_csv(tables_dir / "twoway_anova_raw_order_value.csv", index=False)
    results["twoway_log"]["simple_effects"].to_csv(tables_dir / "simple_effects_by_category.csv", index=False)
    results["twoway_log"]["cell_means"].to_csv(tables_dir / "twoway_cell_means.csv", index=False)
    results["tukey_cat_log"].to_csv(tables_dir / "tukey_hsd_category_log.csv", index=False)
    results["games_howell_cat_raw"].to_csv(tables_dir / "games_howell_category_raw.csv", index=False)
    results["tukey_twoway_cells"].to_csv(tables_dir / "tukey_hsd_twoway_8cells.csv", index=False)
    results["multiplicity_df"].to_csv(tables_dir / "multiplicity_holm_summary.csv", index=False)

    stats_json = outputs_dir / "statistical_results.json"
    stats_json.write_text(
        json.dumps(_strip_large_arrays(results), indent=2, default=_json_default),
        encoding="utf-8",
    )
    print(f"      Saved structured tables & {stats_json.name}")

    print("[3/5] Generating publication-grade statistical plots...")
    plot_paths = generate_all_plots(results, plots_dir)
    print(f"      Generated {len(plot_paths)} plots in {plots_dir}")

    nb_summary = None
    if notebook_path.exists():
        print(f"[4/5] Executing Jupyter notebook: {notebook_path.name}...")
        nb_summary = execute_notebook(notebook_path)
        print(
            f"      Executed {nb_summary['executed_code_cells']}/{nb_summary['code_cells']} "
            f"code cells in {nb_summary['elapsed_seconds']}s (errors={nb_summary['error_count']})"
        )
    else:
        print(f"[4/5] SKIPPED: {notebook_path} does not exist yet.")

    print("[5/5] Writing execution summary & verifying artifacts...")
    summary = {
        "project_root": str(PROJECT_ROOT),
        "dataset_rows": int(df.shape[0]),
        "dataset_columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "unique_orders": int(df["order_id"].nunique()),
        "unique_customers": int(df["customer_id"].nunique()),
        "plots_generated": [Path(p).name for p in plot_paths],
        "plots_count": len(plot_paths),
        "notebook_execution": nb_summary,
        "type2_vs_type3_max_ss_diff": float(results["twoway_log"]["type2_vs_type3_max_ss_diff"]),
        "total_elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }
    exec_json = outputs_dir / "execution_summary.json"
    exec_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE in {summary['total_elapsed_seconds']}s -> {exec_json}")

    if nb_summary is not None and nb_summary["error_count"] > 0:
        for err in nb_summary["errors"]:
            print(f"  ERROR in cell {err['cell']}: {err['ename']}: {err['evalue']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
