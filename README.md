# Ford Car Price Prediction Model

![Python](https://img.shields.io/badge/Python-3.14.3-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Linear%20Regression-F7931E?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-EDA%20%26%20Preprocessing-150458?logo=pandas&logoColor=white)

A machine learning project that explores used Ford car listings and predicts vehicle resale prices using **Linear Regression** in scikit-learn. The notebook performs exploratory data analysis (EDA) across 17,966 records and directly compares **One-Hot Encoding** against **Label Encoding** on categorical features to measure their impact on regression performance.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Dataset Overview](#dataset-overview)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Workflow & Methodology](#workflow--methodology)
- [Model Results & Comparison](#model-results--comparison)
- [Getting Started](#getting-started)
- [Tech Stack](#tech-stack)
- [Known Observations & Future Improvements](#known-observations--future-improvements)
- [Author](#author)

---

## Project Overview

Predicting used car prices is a classic tabular regression problem influenced by both numerical attributes (age, mileage, engine size, fuel economy, tax) and nominal categorical attributes (model, transmission, fuel type).

This repository implements an end-to-end Jupyter Notebook pipeline that:

1. Loads and inspects `ford.csv` (17,966 rows × 9 columns, zero missing values).
2. Visualizes feature distributions, correlations, and price relationships with Matplotlib and Seaborn.
3. Prepares two parallel feature sets — **One-Hot Encoded** (34 features) and **Label Encoded** (8 features) — with `StandardScaler`.
4. Trains and evaluates two `LinearRegression` models using a 67% / 33% train-test split (`random_state=44`).
5. Compares model performance using **R²** and **Adjusted R²**.

**Headline Result:** One-Hot Encoding achieved **R² = 0.8503** (**Adjusted R² = 0.8494**), outperforming Label Encoding (**R² = 0.7376**, **Adjusted R² = 0.7373**) by **+11.27 percentage points** in R².

---

## Repository Structure

```text
Ford_car_Price-Prediction-Model/
├── Ford_car_price_prediction.ipynb   # Main analysis, EDA, preprocessing, and modeling notebook (48 cells)
├── ford.csv                          # Used Ford car dataset (17,966 rows × 9 columns, ~911 KB)
└── README.md                         # Project documentation
```

---

## Dataset Overview

- **File:** `ford.csv`
- **Records:** `17,966` rows
- **Features:** `9` columns (`8` input features + `1` target variable `price`)
- **Missing Values:** `0` across all columns
- **Duplicate Rows:** `154` exact duplicates present in the raw file
- **Target Variable:** `price` (numeric; currency is not explicitly labeled in the CSV, though UK Ford model names, road tax bands, and MPG values correspond to GBP pricing)

### Feature Summary

| Column | Type | Unique Values | Min – Max | Mean / Median | Correlation with `price` | Description |
| :--- | :--- | ---: | :--- | :--- | ---: | :--- |
| `model` | Categorical | 24 raw (23 trimmed) | — | — | — | Ford car model name (e.g., Fiesta, Focus, Kuga) |
| `year` | Integer | 23 | 1996 – 2060* | 2016.87 / 2017.00 | `+0.6360` | Registration / manufacturing year |
| `price` | Integer (Target) | 3,511 | 495 – 54,995 | 12,279.53 / 11,291.00 | `1.0000` | Listed resale price |
| `transmission` | Categorical | 3 | — | — | — | Gearbox type (`Manual`, `Automatic`, `Semi-Auto`) |
| `mileage` | Integer | 13,528 | 1 – 177,644 | 23,362.61 / 18,242.50 | `-0.5307` | Total distance driven |
| `fuelType` | Categorical | 5 | — | — | — | Fuel category (`Petrol`, `Diesel`, `Hybrid`, `Electric`, `Other`) |
| `tax` | Integer | 36 | 0 – 580 | 113.33 / 145.00 | `+0.4069` | Annual road tax (`2,153` rows are `0`) |
| `mpg` | Float | 90 | 20.8 – 201.8 | 57.91 / 58.90 | `-0.3464` | Fuel efficiency in miles per gallon |
| `engineSize` | Float | 16 | 0.0 – 5.0* | 1.35 / 1.20 | `+0.4112` | Engine displacement in liters (`51` rows are `0.0`) |

*\*Data quality note: see [Known Observations & Future Improvements](#known-observations--future-improvements) for details on the `year = 2060` entry and `engineSize = 0.0` entries.*

### Categorical Feature Distributions

- **Top `model` values:** `Fiesta` (`6,557`, 36.50%), `Focus` (`4,588`, 25.54%), `Kuga` (`2,225`, 12.38%), `EcoSport` (`1,143`, 6.36%), `C-MAX` (`543`, 3.02%), `Ka+` (`531`, 2.96%), `Mondeo` (`526`, 2.93%)
- **`transmission`:** `Manual` (`15,518`, 86.37%), `Automatic` (`1,361`, 7.58%), `Semi-Auto` (`1,087`, 6.05%)
- **`fuelType`:** `Petrol` (`12,179`, 67.79%), `Diesel` (`5,762`, 32.07%), `Hybrid` (`22`, 0.12%), `Electric` (`2`, 0.01%), `Other` (`1`, 0.01%)

> **Whitespace Note:** `17,965` of `17,966` rows in `model` contain a leading space (e.g., `' Focus'`). One row has `'Focus'` without a leading space, causing `model` to appear as **24** unique categories instead of **23**.

---

## Exploratory Data Analysis

The notebook generates 8 Seaborn/Matplotlib visualizations to understand price drivers and feature distributions:

| Visualization | Code / Plot Type | Purpose |
| :--- | :--- | :--- |
| Price distribution | `sns.histplot(df['price'], bins=50, kde=True)` | Inspect target skewness, spread, and long tail |
| Correlation matrix | `sns.heatmap(df.corr(numeric_only=True), annot=True)` | Quantify linear relationships among numeric features |
| Price by year | `sns.boxplot(x='year', y='price', data=df)` | Observe depreciation trend and spot the `2060` outlier |
| Price vs. mileage | `sns.scatterplot(x='mileage', y='price', data=df)` | Check inverse relationship and variance with mileage |
| Price by engine size | `sns.boxplot(x='engineSize', y='price', data=df)` | Compare resale price ranges across displacements |
| Price by transmission | `sns.boxplot(x='transmission', y='price', data=df)` | Compare `Manual`, `Automatic`, and `Semi-Auto` pricing |
| Price by fuel type | `sns.boxplot(x='fuelType', y='price', data=df)` | Compare price distributions across fuel categories |
| Price by model | `sns.boxplot(x=df['model'], y=df['price'])` | Examine valuation differences across Ford models |

Key linear correlations observed against `price`:

- **Strongest positive driver:** `year` (`+0.6360`) — newer vehicles command significantly higher prices.
- **Strongest negative driver:** `mileage` (`-0.5307`) — higher mileage lowers resale value.
- **Moderate positive drivers:** `engineSize` (`+0.4112`) and `tax` (`+0.4069`).
- **Moderate negative driver:** `mpg` (`-0.3464`) — higher-efficiency compact models tend to be priced lower than larger performance/SUV models.

---

## Workflow & Methodology

```mermaid
flowchart TD
    A["Load ford.csv<br/>(17,966 × 9)"] --> B["Inspection & EDA<br/>(info, histplot, heatmap,<br/>boxplots, scatterplot)"]
    B --> C["Split Features (X) & Target (y = price)"]
    C --> D["Branch 1: One-Hot Encoding<br/>pd.get_dummies(drop_first=True)<br/>→ 34 features"]
    C --> E["Branch 2: Label Encoding<br/>LabelEncoder per categorical col<br/>→ 8 features"]
    D --> F["StandardScaler on numerical cols<br/>(year, mileage, tax, mpg, engineSize)"]
    E --> G["StandardScaler on all 8 cols"]
    F --> H["train_test_split<br/>(test_size=0.33, random_state=44)<br/>12,037 train / 5,929 test"]
    G --> I["train_test_split<br/>(test_size=0.33, random_state=44)<br/>12,037 train / 5,929 test"]
    H --> J["LinearRegression (model)<br/>R² = 0.8503 | Adj. R² = 0.8494"]
    I --> K["LinearRegression (model2)<br/>R² = 0.7376 | Adj. R² = 0.7373"]
```

### Preprocessing & Modeling Details

- **Categorical columns encoded:** `model`, `transmission`, `fuelType`
- **Numerical columns:** `year`, `mileage`, `tax`, `mpg`, `engineSize`
- **Model 1 (`model`):** `pd.get_dummies(..., drop_first=True)` produces **34 features** (`5` numerical + `23` model dummies + `2` transmission dummies + `4` fuelType dummies). The notebook casts `x_encoded` to `int`, then applies `StandardScaler` to the 5 numerical columns.
- **Model 2 (`model2`):** `LabelEncoder` maps each categorical column to integer labels, producing **8 features**. `StandardScaler` is then applied to all 8 columns.
- **Train-Test Split:** `test_size=0.33`, `random_state=44` (`12,037` training rows, `5,929` test rows).
- **Algorithm:** `sklearn.linear_model.LinearRegression` (default hyperparameters).
- **Adjusted R² Formula:**

  $$\text{Adjusted } R^2 = 1 - \frac{(1 - R^2)(n - 1)}{n - p - 1}$$

  where `n = 5,929` (test set size) and `p` is the number of input features (`34` for One-Hot Encoding, `8` for Label Encoding).

---

## Model Results & Comparison

Evaluated on the same `5,929`-row test split (`random_state=44`):

| Model | Encoding Strategy | Feature Count (`p`) | Scaling | R² Score | Adjusted R² Score |
| :--- | :--- | ---: | :--- | ---: | ---: |
| `model` | One-Hot Encoding (`drop_first=True`) | 34 | `StandardScaler` (numerical cols) | **0.8503** (`0.850299`) | **0.8494** (`0.849436`) |
| `model2` | Label Encoding | 8 | `StandardScaler` (all cols) | `0.7376` (`0.737630`) | `0.7373` (`0.737276`) |

### Why One-Hot Encoding Wins

`LabelEncoder` assigns arbitrary integer orders to nominal categories (for example, encoding Ford models alphabetically from `0` to `23` and `fuelType` from `0` to `4`). Linear Regression treats those integers as continuous, equally spaced quantities — an assumption that doesn't hold for car models or fuel types.

One-Hot Encoding gives each category its own binary indicator, allowing Linear Regression to learn an independent price offset per model, transmission, and fuel type. This raises **R² by +0.1127 (+11.27 percentage points)** and **Adjusted R² by +0.1122 (+11.22 percentage points)** with only a tiny penalty from the added features (`0.8503` vs. `0.8494`).

---

## Getting Started

### Prerequisites

- Python `3.x` (the notebook metadata uses Python `3.14.3`)
- `pip`

### 1. Clone the Repository

```bash
git clone https://github.com/Sammed3012/Ford_car_Price-Prediction-Model.git
cd Ford_car_Price-Prediction-Model
```

### 2. Install Dependencies

There is no `requirements.txt` in the repository yet, so install the required packages directly:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 3. Launch and Run the Notebook

```bash
jupyter notebook Ford_car_price_prediction.ipynb
```

Select **Kernel → Restart & Run All** to reproduce the EDA plots and both Linear Regression benchmarks. Keep `ford.csv` in the same directory as the notebook, as it is loaded via a relative path (`pd.read_csv('ford.csv')`).

---

## Tech Stack

- **Language:** Python (`3.14.3`)
- **Environment:** Jupyter Notebook (`nbformat 4.5`)
- **Data Manipulation:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** scikit-learn (`LabelEncoder`, `StandardScaler`, `train_test_split`, `LinearRegression`, `r2_score`, `mean_absolute_error`, `mean_squared_error`)

---

## Known Observations & Future Improvements

Reviewing the notebook and raw dataset revealed several concrete opportunities to strengthen accuracy, data hygiene, and reproducibility:

1. **Preserve float precision during encoding:** Cell 19 runs `x_encoded = x_encoded.astype(int)`, which converts boolean dummy columns to `0`/`1` as intended, but also truncates `mpg` (e.g., `57.7 → 57`) and `engineSize` (e.g., `1.5 → 1`). Cast only the dummy columns (`dtype=int` in `pd.get_dummies`) to retain exact decimal values.
2. **Prevent data leakage when scaling:** `StandardScaler.fit_transform()` is currently called on the entire feature matrix *before* `train_test_split`. Wrapping preprocessing and modeling inside a `sklearn.pipeline.Pipeline` (with `ColumnTransformer` + `OneHotEncoder`) ensures scalers and encoders are fit strictly on training data.
3. **Avoid mutating `x` in place:** Cell 21 uses `xLabel = x`, which modifies `x` directly rather than working on `x.copy()`.
4. **Clean `ford.csv` data quality issues:**
   - Strip whitespace from `model` (`df['model'] = df['model'].str.strip()`) to collapse the duplicate `' Focus'` / `'Focus'` categories from `24` down to `23`.
   - Remove or review the `154` exact duplicate rows.
   - Inspect/fix the anomalous row with `year = 2060` (`Fiesta`, `Automatic`, `54,807` miles, price `6,495`).
   - Handle the `51` records where `engineSize == 0.0` (e.g., Kuga, Focus, Fiesta, EcoSport, KA, Ka+).
5. **Report additional error metrics:** `mean_absolute_error` and `mean_squared_error` are already imported in Cell 30 — logging MAE, MSE, and RMSE alongside R² and Adjusted R² would show prediction error directly in price units.
6. **Compare stronger models & validate:** Benchmark regularized linear models (`Ridge`, `Lasso`) and non-linear regressors (`RandomForestRegressor`, `GradientBoostingRegressor`, `XGBoost`) using k-fold cross-validation, plus feature engineering such as vehicle age (`reference_year - year`).
7. **Packaging:** Add a `requirements.txt` and consider saving the trained pipeline (e.g., via `joblib`) for inference or a lightweight demo UI (e.g., Streamlit).

---

## Author

- **Sammed3012** — [GitHub Repository](https://github.com/Sammed3012/Ford_car_Price-Prediction-Model)
