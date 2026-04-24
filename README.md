# Predictive Paradox — Electricity Demand Forecasting

**IITG.ai Recruitment Task | XGBoost-Based Next-Hour Grid Demand Prediction**

---

## Quick Start

```bash
# Clone the repo, then install dependencies
pip install xgboost scikit-learn pandas numpy matplotlib seaborn openpyxl

# Place the three dataset files in the same folder as the notebook, then run:
jupyter notebook predictive_paradox_pipeline.ipynb
```

**Dataset files required (place in same directory as notebook):**
- `PGCB_date_power_demand.xlsx`
- `weather_data.xlsx`
- `economic_full_1.csv`

---

## Final Results

| Metric | Value |
|--------|-------|
| **Test MAPE** | **4.819 %** |
| Test MAE | 559 MW |
| Test RMSE | 828 MW |
| Test Period | Jan 2023 – Dec 2023 (full year hold-out) |
| Training Period | Apr 2015 – Dec 2022 |
| Best XGBoost iteration | 475 / 1000 |

> **Interpretation:** A MAPE of ~4.8% means our one-step-ahead forecast is off by less than 5% on average. For a national grid running at 9,000–12,000 MW, this translates to roughly 559 MW absolute error per hour — an acceptable margin for short-term dispatch planning.

---

## 1. Data Preparation & Structural Integrity

### 1a. PGCB Demand Data

**Duplicate timestamps:**  
The raw PGCB file contained **432 duplicate datetime entries**. These appear to come from overlapping data exports or multiple sub-interval recordings merged into one file. The resolution strategy was to **take the mean `demand_mw` across all duplicates** for each timestamp — averaging is preferable to keeping the first/last because it avoids introducing a systematic bias toward either earlier or later readings.

**Irregular timestamp gaps:**  
After deduplication, the data was re-indexed onto a clean hourly grid using `pd.date_range`. Short gaps of up to **6 consecutive hours** were filled using linear time-based interpolation — this window is small enough that interpolated values remain physically realistic (demand doesn't jump wildly over 6 hours under normal conditions). Rows where the gap exceeded 6 hours were left as NaN and subsequently dropped.

**Anomaly detection — rolling IQR method:**  
The raw data contains severe undocumented spikes (e.g., values exceeding 156,000 MW, which is physically impossible for the Bangladesh national grid whose peak historically sits around 15,000–16,000 MW). A **7-day (168-hour) rolling IQR** was computed for each row. Any point falling outside `median ± 4 × IQR` was flagged as an anomaly (49 rows flagged). Flagged values were **replaced with the local rolling median** rather than dropped, preserving the time-series continuity. Additionally, a hard physical cap of [100 MW, 20,000 MW] was applied; no rows fell outside this range after the IQR-based correction.

Why rolling IQR instead of a simple global z-score? Because demand has strong daily and seasonal patterns — a value that looks extreme globally may be completely normal for, say, a summer afternoon peak. Rolling IQR is *locally adaptive* and therefore far less prone to false positives.

### 1b. Weather Data

The weather Excel file had 3 metadata rows before the actual column headers, so `skiprows=3` was used. All value columns were cast to numeric; rows with unparseable timestamps were dropped. Duplicate timestamps were resolved by averaging. Weather columns were **left-joined** onto the hourly PGCB series; remaining NaNs (hours where weather data was unavailable) were filled using **forward-fill followed by backward-fill** — a safe choice since temperature and humidity change slowly hour-to-hour.

### 1c. Annual Macroeconomic Indicators

The World Bank CSV provides one row per indicator across years. Seven indicators relevant to long-run electricity demand were selected:

| Indicator | Rationale |
|-----------|-----------|
| GDP (current US$) | Overall economic activity drives industrial & commercial energy use |
| GDP growth (%) | Captures acceleration/deceleration of economic activity |
| Inflation, consumer prices (%) | Affects energy pricing and consumption behavior |
| Urban population | Urbanisation increases grid-connected consumption |
| Total population | More people → more residential demand |
| Electric power consumption (kWh per capita) | Direct measure of electrification level |
| Access to electricity (% of population) | Coverage expansion directly increases grid load |

**Integration mechanism:** Each indicator was reshaped into a `(year, value)` series. Years with missing values (e.g., 2024 for some indicators) were forward-filled from the last known year. The resulting `econ_df` was then **left-joined to the hourly demand DataFrame on `calendar year`**, so every hourly row picks up the macro-level context of the year it falls in. This is the correct and leak-free approach since annual indicators are published after the year ends — they are always available for past years and using them for training does not create any future leakage.

---

## 2. Feature Engineering

Since XGBoost treats each row as an **independent observation**, there is no built-in sense of sequence. All temporal context must be **explicitly encoded as tabular columns**. The features are grouped into five families:

### 2a. Calendar / Cyclical Time Features

| Feature | Why it helps |
|---------|-------------|
| `hour` (0–23) | Captures the intra-day demand curve (low at 3 AM, peaks at ~8 PM) |
| `day_of_week` (0–6) | Weekday vs. weekend consumption patterns differ significantly |
| `month` (1–12) | Seasonal variation (winter heating, summer cooling, Ramadan fasting hours) |
| `day_of_year`, `week_of_year` | Finer seasonal granularity |
| `quarter` | Broad seasonal grouping |
| `is_weekend` | Binary flag — simplest way to capture the Mon–Fri vs Sat–Sun split |
| `hour_sin`, `hour_cos` | **Cyclical encoding** so that hour 23 and hour 0 are numerically adjacent (plain integer encoding treats them as maximally far apart) |
| `month_sin`, `month_cos` | Same principle for month (Dec and Jan are adjacent seasons) |
| `dow_sin`, `dow_cos` | Same for day of week |

### 2b. Lag Demand Features

These are the **most important features** — they give the model a window into recent history without violating the tabular, no-look-ahead constraint.

| Feature | Interpretation |
|---------|---------------|
| `lag_1` | Demand 1 hour ago — by far the strongest single predictor (high autocorrelation) |
| `lag_2`, `lag_3` | Captures short-term momentum (rising or falling demand) |
| `lag_6` | Half-day offset — useful for morning-to-afternoon transitions |
| `lag_12` | Half-day lag — similar period of the opposite half of the day |
| `lag_24` | **Same hour yesterday** — captures the dominant daily seasonality cycle |
| `lag_48` | Same hour two days ago — reinforces daily pattern, handles day-to-day variability |
| `lag_168` | **Same hour last week** — captures the weekly seasonality cycle (e.g., Friday evening peak vs. Sunday trough) |

**Key design rule:** All lags are computed using `.shift(n)` on the raw `demand_mw` column, which means they always refer to past observations relative to the current row. The target `y` is `demand_mw.shift(-1)` (next hour). There is zero leakage.

### 2c. Rolling Aggregate Features

Rolling windows summarise the **recent statistical behaviour** of demand, giving the model information about trends and variability:

| Feature | Window | Purpose |
|---------|--------|---------|
| `roll_mean_3h` | 3 h | Very recent trend — is demand rising or falling? |
| `roll_mean_6h` | 6 h | Quarter-day average |
| `roll_mean_12h` | 12 h | Half-day average — separates morning and evening profiles |
| `roll_mean_24h` | 24 h | Full-day average — today's baseline demand level |
| `roll_mean_168h` | 168 h | Weekly average — removes noise, shows the week-level demand baseline |
| `roll_std_*` | same | Volatility signal — high std suggests unusual conditions (storms, outages, events) |
| `roll_max_24h` | 24 h | Peak demand in the last day |
| `roll_min_24h` | 24 h | Trough demand in the last day |

All rolling features use `.shift(1)` before computing the window — this ensures the current hour's demand is never included in its own feature, preventing target leakage.

### 2d. Weather Features

Temperature, humidity, apparent temperature, precipitation, dew point, soil temperature, wind direction, cloud cover, and sunshine duration. Weather has a direct causal link to electricity demand: high temperature → air conditioning load spike; low temperature → heating load; rainy/cloudy days reduce solar generation and change consumption patterns.

### 2e. Economic Features

Seven annual macroeconomic indicators (described above) provide the **long-run demand level context**. They help the model understand why 2022 demand is structurally higher than 2016 demand even on an identical summer afternoon — the economy grew, electrification increased, and population rose.

---

## 3. Train / Test Strategy

```
Training set : 2015-04-26 → 2022-12-31   (66,722 hourly rows)
Test set     : 2023-01-01 → 2023-12-31   ( 8,760 hourly rows)
```

**Chronological separation is strict:**
- No row in the test set appears in training.
- All lag and rolling features for each row use only values from rows with earlier timestamps.
- The 90/10 early-stopping validation split was also done chronologically (last 10% of the training period), not randomly.

**Why 2023 as the test year?**  
2023 is the most recent complete year in the dataset — it represents the most challenging and realistic hold-out scenario. The model has never seen 2023 data during training, making this a true out-of-sample evaluation.

---

## 4. Model — XGBoost Regressor

XGBoost was chosen because it is:
- A **tree-based** method permitted by the task constraints
- Natively handles mixed feature types (floats, integers, cyclical encodings)
- Robust to feature scale differences (no normalisation required)
- Fast to train on tabular data with ~66k rows and 49 features

**Hyperparameters used:**

```python
XGBRegressor(
    n_estimators       = 1000,
    learning_rate      = 0.05,
    max_depth          = 7,
    subsample          = 0.8,
    colsample_bytree   = 0.8,
    min_child_weight   = 5,
    reg_alpha          = 0.1,    # L1 regularisation
    reg_lambda         = 1.0,    # L2 regularisation
    early_stopping_rounds = 50,
    eval_metric        = 'mape',
    tree_method        = 'hist', # fast histogram-based training
)
```

Early stopping on the chronological validation set (2022 last 10%) chose iteration **475**, avoiding overfitting to training patterns.

---

## 5. Feature Importance — Key Drivers of Grid Demand

![Feature Importance](feature_importance.png)

![Group Importance](group_importance.png)

**Top findings:**

1. **`lag_1` dominates** — the single most important feature by a wide margin. Electricity demand in Bangladesh has very high hour-to-hour autocorrelation; knowing what demand was at t is extremely informative about demand at t+1.

2. **Rolling mean features (especially `roll_mean_3h`, `roll_mean_24h`)** rank second as a group — they encode both the recent trend and the daily baseline level.

3. **`lag_24` and `lag_168`** — same-hour-yesterday and same-hour-last-week are both strongly influential, confirming that daily and weekly seasonality are the dominant demand cycles.

4. **Weather (`temp_c`, `humidity_pct`, `apparent_temp_c`)** — temperature is the most influential single weather variable, especially during the hot summer months (May–July), where air-conditioning load creates demand spikes that raw lag features can't fully anticipate.

5. **Economic indicators (`elec_kwh_per_cap`, `gdp_usd`)** — contribute a small but non-trivial share of importance. They help the model calibrate the overall demand level across years, accounting for the structural growth of the Bangladeshi economy and grid.

6. **Calendar features (`hour_sin`, `hour_cos`, `month`)** — lower importance than lags but essential for generalisation to unseen hours/months where lag features may be less predictive (e.g., after a holiday disruption).

**Monthly MAPE breakdown (2023):**

| Month | MAPE (%) |
|-------|----------|
| Jan   | 2.08 |
| Feb   | 2.36 |
| Mar   | 3.56 |
| Apr   | 6.59 |
| May   | 8.55 |
| Jun   | 7.30 |
| Jul   | 7.27 |
| Aug   | 5.33 |
| Sep   | 5.79 |
| Oct   | 3.30 |
| Nov   | 2.90 |
| Dec   | 2.66 |

The model is most accurate in winter months (Jan–Feb, Nov–Dec) where demand is stable and predictable. Error is highest in April–July — the pre-monsoon and early-monsoon period in Bangladesh, when demand is highly sensitive to sudden temperature swings and unpredictable cooling loads. This is expected behaviour and aligns with domain knowledge.

---

## 6. Repository Structure

```
predictive_paradox/
├── predictive_paradox_pipeline.ipynb   ← main notebook (end-to-end pipeline)
├── README.md                           ← this file (summary report)
├── PGCB_date_power_demand.xlsx         ← input data (not committed to git)
├── weather_data.xlsx                   ← input data (not committed to git)
├── economic_full_1.csv                 ← input data (not committed to git)
├── demand_cleaning.png                 ← Figure 1: before/after anomaly removal
├── actual_vs_predicted_jan2023.png     ← Figure 2: Jan 2023 forecast vs actual
├── monthly_mape.png                    ← Figure 3: monthly MAPE breakdown
├── feature_importance.png              ← Figure 4: top-25 feature importance
└── group_importance.png                ← Figure 5: group-level importance
```

---

## 7. Limitations & Possible Improvements

- **Holidays / special events:** Eid, national holidays, and load-shedding events cause sudden demand drops that lag features cannot predict. Incorporating a Bangladesh public-holiday calendar would likely improve summer MAPE significantly.
- **Multi-step forecasting:** The current pipeline is strictly one-step-ahead. Rolling multi-step predictions would require a recursive strategy and careful leakage prevention.
- **Regional weather:** Only one weather station's data is used. Bangladesh is geographically diverse; a weighted multi-station approach could improve accuracy.
- **Feature selection:** A simple forward/backward selection pass could prune low-importance features and slightly reduce overfitting.

---

*Submitted for IITG.ai Predictive Paradox recruitment task.*
