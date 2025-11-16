# Titanic Data Cleaning & Preprocessing

**Repository:** titanic-cleaning

**Author:** Atharva27-dot

---

## Project overview
This repository contains a small data-cleaning pipeline for the Titanic dataset. The goal is to demonstrate typical preprocessing steps used in machine learning projects: exploration, missing-value handling, encoding categorical variables, scaling numerical features, detecting/removing outliers, and saving a cleaned dataset.

Files included
- `titanic.csv` — raw dataset (original)
- `titanic_cleaned.csv` — cleaned dataset (output)
- `titanic_cleaning.py` — Python script implementing the preprocessing steps

---

## What I did (brief)
1. **Exploratory checks**: inspected shape, columns, data types and null value counts.
2. **Missing value handling**: filled numerical nulls using median/mean (as noted in the script) and categorical nulls with a sensible fill (`'Unknown'` or mode).
3. **Encoding**: converted categorical variables (e.g., `Sex`, `Embarked`) into numeric form. The script shows examples of both label encoding and one-hot encoding.
4. **Scaling**: standardized or normalized numerical features where appropriate (e.g., `Age`, `Fare`) before saving the cleaned version.
5. **Outlier detection**: used boxplots / IQR method to detect outliers and optionally removed them.
6. **Saved results**: output written to `titanic_cleaned.csv` for future modeling steps.

---

## How to run
1. Make sure you have Python 3.8+ installed.
2. Install dependencies (use a virtual environment if you prefer):

```bash
pip install -r requirements.txt
```

If `requirements.txt` is not present, the minimal packages are:
```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

3. Run the cleaning script from the project folder:

```bash
python titanic_cleaning.py
```

After running, you should see `titanic_cleaned.csv` created/updated.

---

## Notes about the script
- The script is written to be easy to follow and commented. Typical sections include `load data`, `EDA`, `missing value handling`, `encoding`, `scaling`, `outlier handling`, and `save`.
- If you'd like to change imputation strategies (mean/median/KNN), modify the relevant section and re-run.

---

## Suggestions / Improvements (optional)
- Add `README` screenshots demonstrating outputs (boxplots, null-value tables).
- Add `requirements.txt` and a `Makefile` or simple `run.sh` for reproducibility.
- Add Jupyter notebook for step-by-step visual results and inline plots.
- Add tests (smoke test) to ensure script runs and output contains expected columns.

---

## Submission
This repository is ready to be submitted for the Task 1 assignment. It contains the code, raw dataset, and cleaned dataset as required.

---

## Contact
If you want me to update the README with more details (examples of code snippets, dataset summary table, or to create `requirements.txt`), reply and I will add them.

