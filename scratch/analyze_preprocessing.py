import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv('data/Boston.csv')
if 'Unnamed: 0' in df.columns:
    df.drop(columns=['Unnamed: 0'], inplace=True)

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

num_cols = df.select_dtypes(include=np.number).columns.tolist()
for col in num_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)

skip_cols = ['charles_river', 'Price']
cap_cols = [c for c in num_cols if c not in skip_cols]

fences = {}
for col in cap_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    fences[col] = (lower, upper)
    df[col] = df[col].clip(lower=lower, upper=upper)

skew_threshold = 0.75
skewed_feats = []
for col in cap_cols:
    sk = df[col].skew()
    if abs(sk) > skew_threshold and df[col].min() >= 0:
        df[col] = np.log1p(df[col])
        skewed_feats.append(col)

print("SKEWED_FEATURES =", skewed_feats)
print("FENCES =", fences)
