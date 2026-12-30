# Member 3 — Week 2 forecast evaluation

Copy these files into the matching folders of the team repository on branch
`member-3-forecast-evaluation`. Keep the existing team files.

- `notebooks/04_baseline_evaluation.ipynb` — executed evaluation notebook
- `src/baseline_evaluation.py` — reusable evaluation and plotting code
- `reports/baseline_evaluation.csv` — metrics by split, model, store and family
- `reports/baseline_summary.csv` — pooled metrics
- `reports/daily_comparison.csv` — daily values used in the plots
- `reports/baseline_report.md` — methods, findings and limitations
- `reports/figures/` — three PNG charts
- `tests/test_baselines.py` — five automated tests

Install dependencies with `python -m pip install -r requirements.txt`.
The script expects `data/interim/train_clean.csv.gz`. If your team kept the
Week 1 upload inside `Cleaned_Interim_Dataset/`, pass the actual location with
`python src/baseline_evaluation.py --data Cleaned_Interim_Dataset/data/interim/train_clean.csv.gz`.
The notebook supports both locations. Run from the project root or notebooks
folder. The dataset is deliberately excluded from this package because the team
already has it.

The split dates are provisional until Member 2 confirms the split plan.
