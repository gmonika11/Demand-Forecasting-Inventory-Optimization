"""Project 1, Week 1. Run from any directory with python src/data_cleaning.py.

Read only data/raw. Retain observed sales at date × store × family. Keep diagnostic
tables separate so that neither future observations nor repeated store totals
become accidental features. A failing validation stops the build.
"""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import os
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAY = ["date", "store_nbr"]
KEY = DAY + ["family"]
SCHEMA = {
    "train": ["id", *KEY, "sales", "onpromotion"],
    "test": ["id", *KEY, "onpromotion"],
    "stores": ["store_nbr", "city", "state", "type", "cluster"],
    "transactions": DAY + ["transactions"],
    "oil": ["date", "dcoilwtico"],
    "holidays_events": ["date", "type", "locale", "locale_name", "description", "transferred"],
    "sample_submission": ["id", "sales"],
}
KEYS = {"train": KEY, "test": KEY, "stores": ["store_nbr"], "transactions": DAY,
        "holidays_events": SCHEMA["holidays_events"], "oil": ["date"], "sample_submission": ["id"]}
COUNTS = {"id", "store_nbr", "onpromotion", "cluster", "transactions"}
MEASURES = {"sales", "dcoilwtico"}
FILES = {name: name + "_clean.csv" for name in SCHEMA}
FILES.update(train="train_clean.csv.gz", oil="oil_daily.csv", sample_submission="submission_template.csv")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate(name, df):
    """Validate the source contract. Return normalized types and audit rows."""
    require(list(df.columns) == SCHEMA[name], f"{name}: unexpected columns {list(df.columns)}")
    raw_duplicates = int(df.duplicated().sum())
    profile = []
    for col in df:
        s = df[col]
        before = str(s.dtype)
        trimmed = 0
        if col == "date":
            require(s.astype("string").str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False).all(),
                    f"{name}: expected YYYY-MM-DD dates")
            df[col] = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
        elif col in COUNTS | MEASURES:
            num = pd.to_numeric(s, errors="raise")
            require(np.isfinite(num.dropna()).all(), f"{name}.{col}: infinite number")
            if col in COUNTS:
                require((num % 1 == 0).all() and (num >= 0).all(),
                        f"{name}.{col}: negative, missing or fractional count")
                if col == "store_nbr":
                    require((num > 0).all(), f"{name}: nonpositive store")
                df[col] = num.astype("int64")
            else:
                df[col] = num.astype("float64")
        elif col == "transferred":
            require(s.astype(str).isin(["True", "False"]).all(), "Unrecognized transfer status")
            df[col] = s.astype(str).eq("True")
        else:
            clean = s.astype("string").str.strip()
            trimmed = int(clean.ne(s).sum())
            clean = clean.replace("", pd.NA)
            df[col] = clean.astype("object").astype("category") if col == "family" else clean
        nulls = int(df[col].isna().sum())
        require(nulls == 0 or col == "dcoilwtico", f"{name}.{col}: {nulls} missing/invalid")
        profile.append(dict(source=name, column=col, input_dtype=before, cleaned_dtype=str(df[col].dtype),
                            missing=nulls, trimmed=trimmed, distinct=int(df[col].nunique())))
    dup_key = int(df.duplicated(KEYS[name]).sum())
    dup_id = int(df.id.duplicated().sum()) if "id" in df else 0
    require(not (raw_duplicates or dup_key or dup_id),
            f"{name}: duplicate rows={raw_duplicates}, keys={dup_key}, ids={dup_id}. Investigate first.")
    if name == "train":
        require(not df.sales.lt(0).any(), "Negative sales require return records or a documented policy")
    audit = dict(source=name, rows_in=len(df), columns_in=len(df.columns), missing_in=int(df.isna().sum().sum()),
                 duplicate_rows=raw_duplicates, duplicate_keys=dup_key, duplicate_ids=dup_id if "id" in df else None,
                 key=" + ".join(KEYS[name]), first_date=df.date.min().date() if "date" in df else None,
                 last_date=df.date.max().date() if "date" in df else None)
    return df, audit, profile


def check_links(tables):
    train, test = tables["train"], tables["test"]
    stores = tables["stores"].store_nbr
    for name in ("train", "test", "transactions"):
        require(tables[name].store_nbr.isin(stores).all(), f"{name}: unknown store")
    require(set(test.family) <= set(train.family), "Unknown test family")
    require(not test.id.isin(train.id).any(), "Overlapping IDs")
    require(test.date.min() > train.date.max(), "Forecast and training dates overlap")
    require(test.id.equals(tables["sample_submission"].id), "Template IDs or order differ from test")
    require(tables["sample_submission"].sales.eq(0).all(), "Non-placeholder submission detected")
    require(tables["transactions"].date.between(train.date.min(), train.date.max()).all(),
            "Transaction dates outside training window")
    require(tables["oil"].dcoilwtico.dropna().gt(0).all(), "Review nonpositive oil price")


def calendar_table(train, test, events, n_pairs):
    dates = pd.date_range(train.date.min(), test.date.max(), name="date")
    cal = pd.DataFrame(index=dates)
    cal["period"] = np.where(dates <= train.date.max(), "train", "test")
    cal["expected_rows"] = n_pairs
    cal["observed_rows"] = pd.concat([train.groupby("date").size(), test.groupby("date").size()]).reindex(dates, fill_value=0)
    cal["missing_rows"] = cal.expected_rows - cal.observed_rows
    national = events.loc[events.locale.eq("National") & ~events.transferred]
    cal["national_events"] = national.groupby("date").description.agg(" | ".join).reindex(dates, fill_value="")
    return cal.reset_index()


def daily_oil(oil, dates):
    """Only carry an earlier quote forward. Keep the original price and provenance."""
    out = pd.DataFrame({"date": dates}).merge(oil, on="date", how="left", validate="one_to_one", indicator=True)
    out["quote_status"] = np.select([out.pop("_merge").eq("left_only"), out.dcoilwtico.isna()],
                                    ["no_row", "blank"], default="observed")
    out["quote_date"] = out.date.where(out.dcoilwtico.notna()).ffill()
    out["last_known_oil"] = out.dcoilwtico.ffill()
    out["quote_age_days"] = (out.date - out.quote_date).dt.days.astype("Int64")
    return out


def store_coverage(train, transactions, dates, stores):
    """One row per calendar day and store, including dates that have no sales record."""
    idx = pd.MultiIndex.from_product([dates, sorted(stores)], names=DAY)
    summary = train.groupby(DAY).sales.agg(family_rows="size", recorded_sales="sum")
    summary = summary.reindex(idx).reset_index()
    summary["family_rows"] = summary.family_rows.fillna(0).astype(int)
    out = summary.merge(transactions, how="left", on=DAY, validate="one_to_one")
    out["transactions"] = out.transactions.astype("Int64")
    out["status"] = np.select(
        [out.family_rows.eq(0), out.recorded_sales.eq(0), out.transactions.isna()],
        ["sales_record_missing", "all_families_zero", "positive_sales_no_count"], default="positive_sales_with_count")
    return out


def zero_windows(train, coverage, dates, stores, families):
    """Return consecutive dated runs. No calendar gap or silent store can extend a run.

    A review candidate starts after >=21 positive days in the prior 28 calendar
    days. Runs require 3+ zeros with positive store sales and transactions.
    This is a retrospective diagnostic only. Inventory is unobserved.
    """
    pairs = pd.MultiIndex.from_product([sorted(stores), sorted(families)], names=["store_nbr", "family"])
    # Rows are successive dates, columns are store-family combinations.
    sales = train.pivot(index="date", columns=["store_nbr", "family"], values="sales").reindex(index=dates, columns=pairs)
    counts = coverage.pivot(index="date", columns="store_nbr", values="transactions").reindex(index=dates, columns=sorted(stores))
    active = counts.fillna(0).gt(0).to_numpy(dtype=bool)
    values = sales.to_numpy()
    positive = values > 0
    store_sold = positive.reshape(len(dates), len(stores), len(families)).any(axis=2)
    eligible = (values == 0) & np.repeat(active & store_sold, len(families), axis=1)
    # Transpose before scanning to keep the starts and ends paired by series.
    changes = np.diff(eligible.T.astype("int8"), axis=1, prepend=0, append=0)
    which, start = np.nonzero(changes == 1)
    which_end, stop = np.nonzero(changes == -1)
    require(np.array_equal(which, which_end), "Run pairing failed")
    keep = stop - start >= 3
    which, start, stop = which[keep], start[keep], stop[keep]
    cum = np.vstack([np.zeros(len(pairs), dtype=int), positive.cumsum(axis=0)])
    prior = cum[start, which] - cum[np.maximum(start-28, 0), which]
    runs = pairs[which].to_frame(index=False)
    runs["start_date"] = dates[start]
    runs["end_date"] = dates[stop-1]
    runs["days"] = stop-start
    runs["positive_days_prior_28"] = prior
    runs["history_days"] = np.minimum(start, 28)
    runs["review"] = (start >= 28) & (prior >= 21)
    runs["ends_at_cutoff"] = stop == len(dates)
    # Retrospective context. "Next day" uses a later outcome and must stay out of modeling.
    next_day = pd.array([pd.NA] * len(runs), dtype="boolean")
    in_range = stop < len(dates)
    known = in_range.copy()
    known[in_range] = np.isfinite(values[stop[in_range], which[in_range]])
    next_day[known] = positive[stop[known], which[known]]
    runs["next_day_positive"] = next_day
    # Return series-level completeness even if a pair is absent throughout.
    series = pairs.to_frame(index=False)
    series["observed_days"] = np.isfinite(values).sum(axis=0)
    series["missing_days"] = len(dates) - series.observed_days
    series["zero_days"] = (values == 0).sum(axis=0)
    series["positive_days"] = positive.sum(axis=0)
    return runs.sort_values(["start_date", "store_nbr", "family"]), series


def write_csv(df, path):
    if path.suffix == ".gz":
        with path.open("wb") as raw:
            with gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=5, mtime=0) as dest:
                df.to_csv(dest, index=False, lineterminator="\n", date_format="%Y-%m-%d")
    else:
        df.to_csv(path, index=False, lineterminator="\n", date_format="%Y-%m-%d")


def build(root=ROOT):
    root = Path(root).resolve()
    raw = root / "data/raw"
    sources = {name: raw / (name + ".csv") for name in SCHEMA}
    missing = [p.name for p in sources.values() if not p.is_file()]
    require(not missing, f"Missing in data/raw: {missing}")
    hashes = {name: digest(p) for name, p in sources.items()}
    dfs, audits, profiles = {}, [], []
    for name, path in sources.items():
        print(f"Checking {path.name}", flush=True)
        table = pd.read_csv(path, float_precision="round_trip", encoding="utf-8-sig",
                            dtype={"family": "category"} if name in ("train", "test") else None)
        dfs[name], audit, profile = validate(name, table)
        audits.append(audit)
        profiles.extend(profile)
    check_links(dfs)
    train, test = dfs["train"], dfs["test"]
    families = sorted(train.family.unique())
    stores = sorted(dfs["stores"].store_nbr.unique())
    events = dfs["holidays_events"]
    cal = calendar_table(train, test, events, len(stores)*len(families))
    dates = pd.DatetimeIndex(cal.loc[cal.period.eq("train"), "date"])
    gaps = cal[cal.missing_rows.gt(0)]
    coverage = store_coverage(train, dfs["transactions"], dates, stores)
    oil = daily_oil(dfs["oil"], cal.date)
    require(oil.dcoilwtico.notna().sum() == dfs["oil"].dcoilwtico.notna().sum(), "Oil outside date window")
    require(len(dfs["oil"]) == oil.quote_status.ne("no_row").sum(), "Oil rows outside date window")
    runs, series = zero_windows(train, coverage, dates, stores, families)
    review = runs.loc[runs.review].copy()
    review["stores_same_start"] = review.groupby(["family", "start_date"], observed=True).store_nbr.transform("nunique")
    review["local_shortlist"] = (review.days.le(7) & review.positive_days_prior_28.eq(28)
                                 & review.stores_same_start.eq(1) & review.next_day_positive.fillna(False))
    require(series.missing_days.sum() == gaps.loc[gaps.period.eq("train"), "missing_rows"].sum(),
            "Calendar and series counts disagree")
    fractional = train.sales.mod(1).ne(0)
    units = train.assign(fractional=fractional, negative=train.sales.lt(0),
                         zeros=train.sales.eq(0)).groupby("family", observed=True).agg(
        rows=("sales", "size"), zero_rows=("zeros", "sum"), fractional_rows=("fractional", "sum"),
        negative_rows=("negative", "sum"), median_sales=("sales", "median"), max_sales=("sales", "max"))
    units["fractional_pct"] = (units.fractional_rows / units.rows * 100).round(3)
    units = units.reset_index()
    high = train.nlargest(20, "sales").copy()
    # Keep the original id. Numeric store order replaces the source's text-like ordering.
    out = dict(dfs)
    out["train"] = train.sort_values(KEY).reset_index(drop=True)
    out["test"] = test.sort_values(KEY).reset_index(drop=True)
    out["stores"] = dfs["stores"].sort_values("store_nbr")
    out["transactions"] = dfs["transactions"].sort_values(DAY)
    out["holidays_events"] = events.sort_values("date", kind="stable")
    out["oil"] = oil
    out["train"]["is_zero_sale"] = out["train"].sales.eq(0).astype("int8")
    # Template stays in its original ID order. Align predictions to it using id.
    for a in audits:
        name = a["source"]
        a.update(rows_out=len(out[name]), columns_out=len(out[name].columns), output=FILES[name],
                 raw_sha256=hashes[name])
    metrics = dict(
        train_rows=len(train), test_rows=len(test), stores=len(stores), families=len(families),
        pairs=len(series), days=len(dates), observed_dates=train.date.nunique(), test_days=test.date.nunique(),
        first_day=str(dates[0].date()), last_day=str(dates[-1].date()),
        test_first=str(test.date.min().date()), test_last=str(test.date.max().date()),
        absent_dates=int((cal.period.eq("train") & cal.observed_rows.eq(0)).sum()),
        missing_keys=int(series.missing_days.sum()), test_missing_keys=int(cal.loc[cal.period.eq("test"), "missing_rows"].sum()),
        partial_dates=int((cal.observed_rows.gt(0) & cal.missing_rows.gt(0)).sum()),
        duplicate_keys=sum(x["duplicate_keys"] for x in audits), duplicate_rows=sum(x["duplicate_rows"] for x in audits),
        negative_sales=int(train.sales.lt(0).sum()), zero_sales=int(train.sales.eq(0).sum()),
        fractional_sales=int(fractional.sum()), fractional_families=int(units.fractional_rows.gt(0).sum()),
        maximum=float(train.sales.max()), total_sales=float(train.sales.sum()),
        no_positive_history=int(series.positive_days.eq(0).sum()),
        missing_transactions=int((coverage.family_rows.gt(0) & coverage.transactions.isna()).sum()),
        positive_no_count=int(coverage.status.eq("positive_sales_no_count").sum()),
        all_zero_store_days=int(coverage.status.eq("all_families_zero").sum()),
        all_zero_no_count=int((coverage.status.eq("all_families_zero") & coverage.transactions.isna()).sum()),
        no_transaction_dates=int(train.date.nunique() - dfs["transactions"].date.nunique()),
        oil_quotes=int(oil.dcoilwtico.count()), oil_blanks=int(oil.quote_status.eq("blank").sum()),
        oil_no_row=int(oil.quote_status.eq("no_row").sum()), oil_carried=int((oil.quote_age_days > 0).sum()),
        oil_unresolved=int(oil.last_known_oil.isna().sum()), oil_max_age=int(oil.quote_age_days.max()),
        event_dates=events.date.nunique(), multi_event_dates=int((events.groupby("date").size() > 1).sum()),
        transferred=int(events.transferred.sum()), runs=len(runs), candidates=len(review),
        candidate_days=int(review.days.sum()), candidate_pairs=len(review[["store_nbr","family"]].drop_duplicates()),
        candidate_stores=review.store_nbr.nunique(), candidate_families=review.family.nunique(),
        open_runs=int(review.ends_at_cutoff.sum()), local_reviews=int(review.local_shortlist.sum()),
        shared_start=int(review.stores_same_start.gt(1).sum()))
    source_summary = pd.DataFrame(audits)
    source_summary["duplicate_ids"] = source_summary.duplicate_ids.astype("Int64")
    details = {"source_audit": source_summary, "column_profile": pd.DataFrame(profiles),
               "family_units": units, "largest_sales": high, "series_coverage": series,
               "calendar_gaps": gaps, "zero_runs": runs,
               "transaction_gaps": coverage.loc[coverage.status.eq("positive_sales_no_count")]}
    additional = {"store_day_coverage": coverage, "calendar_coverage": cal, "zero_run_review": review}
    # Stage the entire build and check the serialized data before publishing any output.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        interim, audit_dir = Path(tmp)/"data/interim", Path(tmp)/"reports/audit"
        for folder in (interim, audit_dir):
            folder.mkdir(parents=True)
        for name, frame in out.items():
            write_csv(frame, interim/FILES[name])
        for name, frame in additional.items():
            write_csv(frame, interim/(name+".csv"))
        for name, frame in details.items():
            write_csv(frame, audit_dir/(name+".csv"))
        print("Verifying all original sales by ID and all output tables", flush=True)
        for name in SCHEMA:
            frame = out[name]
            datecols = [x for x in ["date", "quote_date"] if x in frame]
            back = pd.read_csv(interim/FILES[name], parse_dates=datecols, float_precision="round_trip",
                               dtype={"family":"category"} if "family" in frame else None)
            pd.testing.assert_frame_equal(frame.reset_index(drop=True), back, check_dtype=False,
                                          check_categorical=False, check_exact=True)
            if name in ("train", "test"):
                original = dfs[name].sort_values("id").reset_index(drop=True)
                recovered = back[SCHEMA[name]].sort_values("id").reset_index(drop=True)
                pd.testing.assert_frame_equal(original, recovered, check_exact=True)
        require(hashes == {n: digest(p) for n, p in sources.items()}, "Raw input changed during run")
        (audit_dir/"metrics.json").write_text(json.dumps(metrics, indent=2, default=int)+"\n", encoding="utf-8")
        for folder in [interim, audit_dir]:
            final = root/folder.relative_to(tmp)
            final.mkdir(exist_ok=True, parents=True)
            for file in folder.iterdir():
                os.replace(file, final/file.name)
    print(f"Verified {len(train):,} training rows and {len(test):,} forecast rows.")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Project root containing data/raw")
    print(json.dumps(build(parser.parse_args().root), indent=2, default=int))
