"""Generate the Responsible-AI report on the held-out test window.

    python -m fraud.responsible.report

Outputs (in reports/): fairness_metrics.csv, fairness_summary.json,
shap_importance.csv, shap_importance.png, responsible_ai_report.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fraud.config import load_config  # noqa: E402
from fraud.constants import FAIRNESS_ATTRIBUTES, TARGET  # noqa: E402
from fraud.data.ingest import load_raw, time_split  # noqa: E402
from fraud.responsible.fairness import add_group_columns, disparity_summary, group_metrics  # noqa: E402


def global_shap(model, raw: pd.DataFrame, out_dir: Path, sample: int = 5000) -> pd.DataFrame:
    part = raw.sample(min(sample, len(raw)), random_state=0)
    shap = model.shap_values(part)
    importance = shap.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").reset_index()
    importance.columns = ["feature", "mean_abs_shap"]
    importance.to_csv(out_dir / "shap_importance.csv", index=False)
    top = importance.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#2a6f97")
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.set_title("Global feature importance (TreeSHAP, test sample)")
    fig.tight_layout()
    fig.savefig(out_dir / "shap_importance.png", dpi=130)
    plt.close(fig)
    return importance


def local_example(model, raw: pd.DataFrame, proba: np.ndarray) -> dict:
    idx = int(np.argmax(proba))
    row = raw.iloc[[idx]]
    return {"fraud_probability": float(proba[idx]), "actual_is_fraud": int(row[TARGET].iloc[0]),
            "top_contributions": model.explain(row.drop(columns=[TARGET]), top_k=5)[0]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out_dir = Path(cfg["artifacts"]["report_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    model = joblib.load(Path(cfg["artifacts"]["model_dir"]) / "model.joblib")
    d = cfg["data"]
    df = load_raw(d["raw_dir"], d["transaction_file"], d.get("identity_file"), d.get("sample_rows"))
    test = time_split(df, cfg["split"]["train_frac"], cfg["split"]["val_frac"])["test"]
    proba = model.predict_proba(test)
    flagged = proba >= model.review_threshold
    y = test[TARGET].to_numpy()

    grouped = add_group_columns(test)
    tables, summaries = [], []
    for attr in FAIRNESS_ATTRIBUTES:
        if attr not in grouped.columns:
            continue
        table = group_metrics(grouped, attr, y, flagged)
        tables.append(table)
        summaries.append(disparity_summary(table))
    metrics = pd.concat(tables, ignore_index=True)
    metrics.to_csv(out_dir / "fairness_metrics.csv", index=False)
    (out_dir / "fairness_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    lines = [
        "# Responsible AI report (auto-generated)", "",
        f"- Model version: `{model.version}` (champion: {model.mode})",
        f"- Test window: {len(test):,} transactions, fraud rate {y.mean():.2%}",
        f"- Decision analysed: flagged = score >= review threshold ({model.review_threshold:.4f})", "",
        "## Fairness by proxy group", "",
        "Groups are proxies, not protected attributes. `reliable=False` rows have too little data to compare.", "",
    ]
    for table, summary in zip(tables, summaries, strict=True):
        lines += [f"### {summary['attribute']}", "",
                  table.drop(columns="attribute").round(4).to_markdown(index=False), ""]
        if "fpr_ratio" in summary:
            verdict = "**DISPARITY FLAGGED**" if summary["flagged"] else "within project limits"
            lines += [f"FPR ratio (max/min) = {summary['fpr_ratio']:.2f} (worst: {summary['fpr_worst_group']}), "
                      f"TPR gap = {summary['tpr_gap']:.3f} (worst: {summary['tpr_worst_group']}) -> {verdict}", ""]
        else:
            lines += [summary["note"], ""]
    lines += ["## Explainability", ""]
    if model.explainable:
        importance = global_shap(model, test, out_dir)
        lines += ["![SHAP importance](shap_importance.png)", "",
                  importance.head(15).round(4).to_markdown(index=False), "",
                  "### Local explanation of the highest-scored test transaction", "",
                  "```json", json.dumps(local_example(model, test, proba), indent=2), "```", ""]
    else:
        lines += [f"TreeSHAP needs a LightGBM model; the champion is {model.mode}.", ""]
    (out_dir / "responsible_ai_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {out_dir}/responsible_ai_report.md")
    flagged_attrs = [s["attribute"] for s in summaries if s.get("flagged")]
    print(f"Disparities flagged for: {flagged_attrs or 'none'}")


if __name__ == "__main__":
    main()
