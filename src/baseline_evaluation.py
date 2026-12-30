"""Fixed-origin evaluation of daily store-family naive baselines.

The input is Week 1's cleaned train_clean.csv.gz. No future sales are used
to build a forecast. Run with python src/baseline_evaluation.py --data PATH.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KEY = ["store_nbr", "family"]
HORIZON = 16


def load_history(path):
    df = pd.read_csv(path, usecols=["date", *KEY, "sales"],
                     parse_dates=["date"], dtype={"store_nbr": "int16", "family": "category"},
                     float_precision="round_trip")
    if df[["date", *KEY, "sales"]].isna().any().any():
        raise ValueError("Missing required values in observed history")
    if df.duplicated(["date", *KEY]).any() or (df.sales < 0).any():
        raise ValueError("Duplicate keys or negative sales require review")
    # Reindex the calendar so a missing day never shifts a lag.
    wide = df.pivot(index="date", columns=KEY, values="sales").sort_index()
    return wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), name="date"))


def split_dates(wide, horizon=HORIZON):
    if horizon < 1 or len(wide) < 2*horizon+7:
        raise ValueError("Insufficient daily history")
    end = wide.index[-1]
    return {"validation": pd.date_range(end-pd.Timedelta(days=2*horizon-1), periods=horizon),
            "test": pd.date_range(end-pd.Timedelta(days=horizon-1), periods=horizon)}


def predict(history, dates):
    """Forecast all horizons from one origin. Fallback uses only pre-origin data."""
    if history.empty or history.index.max() >= dates.min():
        raise ValueError("History must end before the forecast window")
    if len(history) < 7:
        raise ValueError("Insufficient history for seasonal baseline")
    last = history.ffill().iloc[-1]
    # Match weekday to the most recent available observation of that weekday.
    # A full pre-origin history is used for fallback when a week has a gap.
    weekdays = {}
    for day in range(7):
        subset = history.loc[history.index.dayofweek == day]
        weekdays[day] = subset.ffill().iloc[-1] if len(subset) else last * np.nan
    naive = np.tile(last.to_numpy(), (len(dates), 1))
    seasonal = np.stack([weekdays[d.dayofweek].to_numpy() for d in dates])
    return {"naive": pd.DataFrame(naive, index=dates, columns=history.columns),
            "seasonal_naive_7": pd.DataFrame(seasonal, index=dates, columns=history.columns)}


def evaluate(wide):
    rows, totals, daily = [], [], []
    for split, dates in split_dates(wide).items():
        history = wide.loc[wide.index < dates[0]]
        actual = wide.reindex(dates)
        for model, pred in predict(history, dates).items():
            mask = actual.notna() & pred.notna()
            error = (pred - actual).where(mask)
            count = mask.sum(axis=0)
            abs_sum = error.abs().sum(axis=0)
            sq_sum = error.pow(2).sum(axis=0)
            result = pd.DataFrame({"n": count, "mae": abs_sum / count,
                                   "rmse": np.sqrt(sq_sum / count)})
            result = result.reset_index()
            result.insert(0, "model", model)
            result.insert(0, "split", split)
            rows.append(result)
            n = int(count.sum())
            totals.append(dict(split=split, model=model, n=n,
                               mae=float(abs_sum.sum()/n), rmse=float(np.sqrt(sq_sum.sum()/n))))
            # Use the same observed and predicted pairs for each daily total.
            daily.append(pd.DataFrame({"date": dates, "split": split, "model": model,
                "actual": actual.where(mask).sum(axis=1, min_count=1).to_numpy(),
                "predicted": pred.where(mask).sum(axis=1, min_count=1).to_numpy(),
                "n": mask.sum(axis=1).to_numpy()}))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(totals), pd.concat(daily, ignore_index=True)


def figures(summary, daily, folder):
    folder.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    for split in ["validation", "test"]:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        sub = daily[daily.split.eq(split)]
        first = sub[sub.model.eq("naive")]
        ax.plot(first.date, first.actual, color="#172e43", marker="o", label="Actual")
        for model, color, label in [("naive","#b65a21","Naive"),("seasonal_naive_7","#007b70","Seasonal naive (7 days)")]:
            part = sub[sub.model.eq(model)]
            ax.plot(part.date, part.predicted, color=color, linestyle="--", label=label)
        ax.set(title=f"{split.title()} | Daily sales across stores and families",
               ylabel="Sales (source scale)", xlabel="Date")
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(folder / f"actual_vs_predicted_{split}.png", dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, metric in zip(axes, ["mae", "rmse"]):
        pivot = summary.pivot(index="split", columns="model", values=metric).reindex(["validation","test"])
        pivot[["naive","seasonal_naive_7"]].plot.bar(ax=ax, color=["#b65a21","#007b70"], rot=0)
        ax.set(title=metric.upper(), xlabel="", ylabel="Error (source scale)")
        ax.legend(["Naive","Seasonal naive"], fontsize=8)
    fig.suptitle("Pooled forecast errors by split")
    fig.tight_layout()
    fig.savefig(folder / "baseline_error_comparison.png", dpi=160)
    plt.close(fig)


def run(data, root):
    wide = load_history(data)
    detail, summary, daily = evaluate(wide)
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    detail.to_csv(reports/"baseline_evaluation.csv", index=False, float_format="%.8f")
    summary.to_csv(reports/"baseline_summary.csv", index=False, float_format="%.8f")
    daily.to_csv(reports/"daily_comparison.csv", index=False, float_format="%.8f")
    figures(summary, daily, reports/"figures")
    return detail, summary, daily


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root/"data/interim/train_clean.csv.gz")
    args = parser.parse_args()
    _, summary, _ = run(args.data, root)
    print(summary.to_string(index=False))
