# Project 2: Supervised Learning — Fraud Detection Pipeline

**DecodeLabs Data Science Industrial Training Kit — Batch 2026**

## Goal

Build and tune a classification model to identify fraudulent transactions in a highly imbalanced dataset, using a leak-free pipeline, SMOTE-based resampling, and evaluation based on Precision, Recall, and ROC-AUC (not Accuracy).

---

## Dataset

- **Source:** Sparkov synthetic credit card transactions dataset
- **Size:** 1,296,675 rows × 23 columns
- **Target:** `is_fraud`
- **Class balance:** 99.42% legitimate / 0.58% fraudulent — highly imbalanced

---

## Step 1: Load & Inspect

Loaded the CSV and confirmed shape, class imbalance, no missing values, and reviewed summary statistics with `df.info()` and `df.describe()`.

```python
df = pd.read_csv('creditcard.csv')
print(df.shape)
print(df['is_fraud'].value_counts(normalize=True) * 100)
```

---

## Step 2: Feature Engineering

Raw fields (timestamps, names, addresses, card numbers) aren't directly usable by a model — either because they're pure identifiers (leak risk / no generalizable signal) or need transformation to expose predictive structure.

### 2a. Convert date columns to datetime
```python
df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'])
df['dob'] = pd.to_datetime(df['dob'])
```

### 2b. Age feature
```python
df['age'] = (df['trans_date_trans_time'] - df['dob']).dt.days // 365
```
Customer's age at time of transaction — a potential fraud signal.

### 2c. Time-based features
```python
df['hour'] = df['trans_date_trans_time'].dt.hour
df['day_of_week'] = df['trans_date_trans_time'].dt.dayofweek
```
Captures time-of-day / day-of-week fraud patterns without using the raw (near-unique) timestamp.

### 2d. Distance feature (Haversine formula)
```python
def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    return 2 * 6371 * np.arcsin(np.sqrt(a))  # 6371 = Earth radius (km)

df['distance_km'] = haversine(df['lat'], df['long'], df['merch_lat'], df['merch_long'])
```
Replaces 4 raw coordinate columns with one meaningful "distance from home" signal — a classic fraud indicator.

### 2e. Drop identifiers, raw PII, and now-redundant columns
```python
drop_cols = ['Unnamed: 0', 'trans_date_trans_time', 'cc_num', 'first', 'last',
             'street', 'city', 'state', 'zip', 'trans_num', 'unix_time',
             'dob', 'lat', 'long', 'merch_lat', 'merch_long']
df = df.drop(columns=drop_cols)
```
Prevents the model from "memorizing" identifiers (e.g. `cc_num`) instead of learning genuine fraud patterns — a classic overfitting/leakage trap.

**Result:** 11 columns remaining: `merchant`, `category`, `amt`, `gender`, `city_pop`, `job`, `is_fraud`, `age`, `hour`, `day_of_week`, `distance_km`.

---

## Step 3: Encode Categorical Features

Checked cardinality first to choose the right encoding strategy:

| Column | Unique values | Strategy |
|---|---|---|
| `gender` | 2 | One-hot |
| `category` | 14 | One-hot |
| `merchant` | 693 | Frequency encoding |
| `job` | 494 | Frequency encoding |

### 3a. One-hot encode low-cardinality columns
```python
df = pd.get_dummies(df, columns=['gender', 'category'], drop_first=True)
```
`drop_first=True` avoids the **dummy variable trap** — keeping all dummy columns creates perfect multicollinearity (e.g. `gender_M` = 1 − `gender_F`), which destabilizes linear models like Logistic Regression. Dropping one column per feature removes the redundancy without losing information (the dropped category becomes the implicit baseline).

### 3b. Frequency encode high-cardinality columns
```python
merchant_freq = df['merchant'].value_counts(normalize=True)
job_freq = df['job'].value_counts(normalize=True)
df['merchant_freq'] = df['merchant'].map(merchant_freq)
df['job_freq'] = df['job'].map(job_freq)
df = df.drop(columns=['merchant', 'job'])
```
One-hot encoding 693 + 494 categories would create ~1,187 sparse columns — impractical and overfitting-prone. Frequency encoding compresses each into a single informative number.

*(Note: computing frequencies on the full dataset before the train/test split is a mild leakage simplification, accepted here for practicality — the effect is small since these are near-uniform, high-cardinality distributions.)*

**Result:** 23 fully numeric columns, no missing values — model-ready.

---

## Step 4: Stratified Train/Test Split

```python
from sklearn.model_selection import train_test_split

X = df.drop(columns=['is_fraud'])
y = df['is_fraud']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
```

**Why this is the most critical step:** everything downstream (scaling, SMOTE) must only ever "learn" from training data. `stratify=y` ensures both the train and test sets preserve the same ~99.42%/0.58% fraud ratio — without it, a plain random split could accidentally starve the test set of fraud examples.

**Result:** Train (1,037,340 rows) and Test (259,335 rows), both preserving the original class ratio almost exactly.

---

## Step 5–6: Leak-Free Pipelines with `imblearn`

Used `imblearn.pipeline.Pipeline` (not `sklearn.pipeline.Pipeline`) because standard sklearn pipelines don't support resampling steps like SMOTE, which change the number of rows.

### Logistic Regression pipeline (needs scaling)
```python
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

lr_pipeline = Pipeline(steps=[
    ('scaler', StandardScaler()),
    ('smote', SMOTE(random_state=42)),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])
```

### Random Forest pipeline (no scaling needed)
```python
from sklearn.ensemble import RandomForestClassifier

rf_pipeline = Pipeline(steps=[
    ('smote', SMOTE(random_state=42)),
    ('classifier', RandomForestClassifier(random_state=42))
])
```

Tree-based models split on thresholds, so feature scale doesn't affect their splits — scaling would be wasted computation, not harmful, but unnecessary.

**Order matters:** scaler → SMOTE → classifier. Because these are `imblearn` pipelines, when fit inside cross-validation, SMOTE only ever resamples the training fold — never touching validation/test data. This directly avoids the "Data Leakage Catastrophe" (applying SMOTE before splitting).

---

## Step 7: Hyperparameter Tuning with GridSearchCV

Scored on **ROC-AUC**, never accuracy — with 99.4% legitimate transactions, a model that always predicts "legitimate" would score ~99.4% accuracy while catching zero fraud.

### Logistic Regression — full training set
```python
lr_param_grid = {
    'smote__k_neighbors': [3, 5],
    'classifier__C': [0.01, 0.1, 1.0]
}
lr_grid = GridSearchCV(lr_pipeline, lr_param_grid, scoring='roc_auc', cv=3, n_jobs=-1)
lr_grid.fit(X_train, y_train)
```
**Best params:** `C=1.0`, `k_neighbors=3` → **Best CV ROC-AUC: 0.914**

### Random Forest — tuned on a stratified subsample
A full-grid search on ~1.03M rows proved computationally impractical (a single fit ran for 6+ hours without completing). Switched to a **stratified subsample** (150,000 rows, preserving the 99.42%/0.58% ratio) for hyperparameter search — a standard, valid technique since GridSearchCV's job is to compare *relative* hyperparameter performance, which holds on a representative subsample.

```python
X_train_sub, _, y_train_sub, _ = train_test_split(
    X_train, y_train, train_size=150000, stratify=y_train, random_state=42
)

rf_param_grid = {
    'smote__k_neighbors': [3, 5],
    'classifier__n_estimators': [100, 200],
    'classifier__max_depth': [10, 20, None]
}
rf_grid = GridSearchCV(rf_pipeline, rf_param_grid, scoring='roc_auc', cv=3, n_jobs=-1)
rf_grid.fit(X_train_sub, y_train_sub)
```
**Best params:** `max_depth=None`, `n_estimators=200`, `k_neighbors=5` → **Best CV ROC-AUC: 0.984**

### Final models — retrained on the full training set
Once hyperparameters were chosen, both final pipelines were retrained on the complete `X_train` (~1.03M rows) for the strongest possible final model:

```python
final_lr_pipeline = Pipeline(steps=[
    ('scaler', StandardScaler()),
    ('smote', SMOTE(k_neighbors=3, random_state=42)),
    ('classifier', LogisticRegression(C=1.0, max_iter=1000, random_state=42))
])
final_lr_pipeline.fit(X_train, y_train)

final_rf_pipeline = Pipeline(steps=[
    ('smote', SMOTE(k_neighbors=5, random_state=42)),
    ('classifier', RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1))
])
final_rf_pipeline.fit(X_train, y_train)
```

---

## Step 8: Final Evaluation on the Untouched Test Set

```python
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_score, recall_score, f1_score

def evaluate_model(name, pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    print(confusion_matrix(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_proba))
```

### Results

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Precision | 0.036 (3.6%) | **0.848 (84.8%)** |
| Recall | 0.761 (76.1%) | 0.837 (83.7%) |
| F1 Score | 0.068 | **0.842** |
| ROC-AUC | 0.914 | **0.997** |
| False Positives | 30,758 | **226** |
| False Negatives | 358 | 244 |

**Confusion Matrix — Logistic Regression**
```
[[227076  30758]
 [   358   1143]]
```

**Confusion Matrix — Random Forest**
```
[[257608    226]
 [   244   1257]]
```

---

## Interpretation

- **Logistic Regression** achieved high recall (76.1%) but at a severe cost: only 3.6% precision, meaning **~27 false alarms for every real fraud caught** (30,758 false positives). In production, this would overwhelm customer service and erode cardholder trust through constant wrongful declines/flags.
- **Random Forest** dominated on every meaningful axis: higher recall (83.7%), vastly higher precision (84.8%), near-perfect ROC-AUC (0.997), and only 226 false positives — a 136x reduction in false alarms compared to Logistic Regression.
- **Why the gap is so large:** engineered features like `distance_km`, `hour`, and `merchant_freq` likely have non-linear relationships with fraud risk. Random Forest's tree-based splits naturally capture this non-linearity; Logistic Regression, as a linear model, cannot — regardless of tuning.
- **Business takeaway:** Random Forest is the clear model to deploy. Its confusion matrix reflects a realistic, manageable false-positive rate while still catching the large majority of fraud — directly addressing the "Illusion of Accuracy" trap and validating the Precision/Recall/ROC-AUC-first evaluation approach emphasized throughout this project.

---

## Key Techniques Demonstrated

- Feature engineering from raw timestamps, coordinates, and categoricals (age, time features, Haversine distance, frequency encoding)
- Stratified train/test splitting to preserve extreme class imbalance
- `imblearn.pipeline.Pipeline` to keep SMOTE strictly isolated from validation/test data (zero-leakage design)
- SMOTE-based synthetic oversampling instead of naive duplication or undersampling
- GridSearchCV hyperparameter tuning scored on ROC-AUC, with a practical stratified-subsample workaround for compute-constrained tuning
- Final evaluation using Precision, Recall, F1, and ROC-AUC — deliberately discarding Accuracy as a misleading metric on imbalanced data
