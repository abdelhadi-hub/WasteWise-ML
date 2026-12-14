# WasteWise ML
### Exploring the drivers of municipal solid waste generation with Machine Learning

WasteWise ML is a small, reproducible tabular-ML project built with **Python, Pandas and Scikit-learn**. It uses the World Bank's *What a Waste 3.0* country-level dataset to investigate whether country-level socioeconomic and demographic indicators can help explain municipal solid waste generation.

> **Research framing:** This is an exploratory cross-sectional prediction exercise, not a causal study and not a forecast of future waste generation. Country-level data are heterogeneous and may refer to different reporting years. Results should be interpreted cautiously.

## Research question
Can country-level characteristics (such as population, GDP per capita, urbanization and income group, where available) help estimate municipal solid waste generation per person?

## Dataset
- **Publisher:** World Bank, *What a Waste 3.0 – Global Database*
- **Coverage:** 217 countries/economies and 262 cities across the full database.
- **This project uses:** the country-level Excel dataset.
- **License:** Creative Commons Attribution 4.0 (CC BY 4.0).
- **Official catalog:** https://datacatalog.worldbank.org/infrastructure-data/search/dataset/0039597/what-a-waste-global-database
- **Direct Excel download:** https://datacatalogfiles.worldbank.org/ddh-published/0039597/DR0095901/What_a_Waste_3.0_COUNTRY_Dataset_%26_Codebook.xlsx

### Get the data
1. Download the country-level Excel file from the official link above.
2. Put it in `data/raw/` and name it `what_a_waste_country.xlsx`.
3. Do not commit the raw file unless you have checked the dataset's terms and your repository size. The source is public and CC BY 4.0; retain attribution.

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Run

```bash
python src/train.py
```

The script:
1. Reads the workbook and lists the available sheets/columns.
2. Attempts to identify the waste-generation target and candidate explanatory variables.
3. Cleans missing values and encodes categorical features using Scikit-learn pipelines.
4. Compares a Dummy baseline, Ridge Regression, Decision Tree and Random Forest.
5. Reports MAE, RMSE and R² using a held-out test set and cross-validation where sample size permits.
6. Saves the best pipeline and evaluation outputs.

If automatic column detection cannot identify the correct columns, run:

```bash
python src/train.py --list-columns
```

Then explicitly map columns (use the exact names printed by the script):

```bash
python src/train.py --target "EXACT_TARGET_COLUMN" --features "FEATURE_1,FEATURE_2,FEATURE_3"
```

The default target is **waste generated per capita**, where a matching column exists. If it is unavailable, the script may use total waste generation. Always verify the selected target and features printed in the terminal before interpreting results.

## Project structure

```text
WasteWise-ML/
├── data/
│   ├── raw/                 # Downloaded original workbook (not included)
│   └── processed/
├── models/                  # Saved trained model pipeline
├── reports/                 # Metrics and plots
├── src/
│   └── train.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Scientific and methodological notes
- The dataset is a repository of country observations collected from different sources; indicators may not share a common reference year.
- Country-level sample size is small for complex ML. Prefer simple models and report uncertainty.
- A random split can be optimistic when countries have similar regional/income profiles. Treat scores as exploratory, not proof of generalization to every country.
- Do not use identifiers such as country name, ISO code or row number as predictive features.
- Avoid target leakage: do not include variables mathematically derived from the target as inputs.
- R² can be negative on a test set. That means the model performed worse than predicting the test-set mean.
- Feature importance is associative, not causal.

## Possible next steps
- Add a temporal dataset with consistent annual observations before attempting forecasting.
- Validate using a region-held-out or income-group-held-out evaluation.
- Compare results with a simple per-capita baseline.
- Investigate data quality, missingness and source-year differences.

## Attribution
World Bank. *What a Waste 3.0 – Global Database*. https://datacatalog.worldbank.org/infrastructure-data/search/dataset/0039597/what-a-waste-global-database. Licensed under CC BY 4.0. Please retain attribution to the World Bank and consult the workbook codebook and source notes.
