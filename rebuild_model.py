import os
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import GradientBoostingRegressor

print("Starting model retraining...")

# 1. Load Dataset
df = pd.read_csv('data/Boston.csv')
if 'Unnamed: 0' in df.columns:
    df.drop(columns=['Unnamed: 0'], inplace=True)

# 2. Rename columns
df = df.rename(columns={
    'crim':    'crime_rate',
    'zn':      'residential_land',
    'indus':   'industrial_acres',
    'chas':    'charles_river',
    'nox':     'nitric_oxide',
    'rm':      'avg_rooms',
    'age':     'old_units_ratio',
    'dis':     'employment_dist',
    'rad':     'highway_access',
    'tax':     'property_tax',
    'ptratio': 'pupil_teacher_ratio',
    'black':   'black_proportion',
    'lstat':   'lower_status_pct',
    'medv':    'Price'
})

# 3. Impute missing values
num_cols = df.select_dtypes(include=np.number).columns.tolist()
for col in num_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)

# 4. Outlier capping (Winsorization) using IQR
skip_cols = ['charles_river', 'Price']
cap_cols = [c for c in num_cols if c not in skip_cols]
for col in cap_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[col] = df[col].clip(lower=lower, upper=upper)

# 5. Log transformation on highly skewed features
skewed_feats = ['crime_rate', 'residential_land', 'employment_dist', 'highway_access', 'pupil_teacher_ratio', 'black_proportion', 'lower_status_pct']
for col in skewed_feats:
    if col in df.columns:
        df[col] = np.log1p(df[col])

# 6. Feature Engineering
df['rooms_per_crime']     = df['avg_rooms'] / (df['crime_rate'] + 1e-6)
df['tax_per_room']        = df['property_tax'] / (df['avg_rooms'] + 1e-6)
df['industry_pollution']  = df['industrial_acres'] * df['nitric_oxide']

# 7. Split Features & Target
TARGET = 'Price'
X = df.drop(columns=[TARGET])
y = df[TARGET]

# 8. Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# 9. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 10. Gradient Boosting Tuning
print("Tuning Gradient Boosting model...")
gb_param_dist = {
    'n_estimators'  : [100, 200, 300, 500],
    'learning_rate' : [0.01, 0.05, 0.1, 0.2],
    'max_depth'     : [3, 4, 5, 6],
    'min_samples_split': [2, 5, 10],
    'subsample'     : [0.7, 0.8, 0.9, 1.0],
    'max_features'  : ['sqrt', 'log2', None]
}

gb_search = RandomizedSearchCV(
    GradientBoostingRegressor(random_state=42),
    param_distributions=gb_param_dist,
    n_iter=30,
    cv=5,
    scoring='r2',
    n_jobs=-1,
    random_state=42,
    verbose=1
)
gb_search.fit(X_train, y_train)

best_gb = gb_search.best_estimator_
print(f"Best parameters: {gb_search.best_params_}")
print(f"Best Train CV R2: {gb_search.best_score_:.4f}")

# 11. Evaluate on test set
y_pred = best_gb.predict(X_test)
from sklearn.metrics import r2_score, mean_squared_error
test_r2 = r2_score(y_test, y_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"Test R2 Score: {test_r2:.4f}")
print(f"Test RMSE    : {test_rmse:.4f}")

# 12. Save Scaler & Model
model_path = 'best_model_gradient_boosting.pkl'
scaler_path = 'scaler.pkl'

with open(model_path, 'wb') as f:
    pickle.dump(best_gb, f)

with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)

print(f"Saved {model_path} ({os.path.getsize(model_path)/1024:.1f} KB)")
print(f"Saved {scaler_path} ({os.path.getsize(scaler_path)/1024:.1f} KB)")
print("Model retraining successfully complete!")
