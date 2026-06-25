# --- CELL 2 ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.model_selection import train_test_split

import warnings
warnings.filterwarnings('ignore')

# Plot styling
sns.set_theme(style='darkgrid', palette='muted')
plt.rcParams['figure.dpi'] = 100
plt.rcParams['font.size'] = 11

%matplotlib inline
print('✅ Libraries imported successfully')

# --- CELL 4 ---
df = pd.read_csv('data/Boston.csv')

# Drop the unnamed index column if present
if 'Unnamed: 0' in df.columns:
    df.drop(columns=['Unnamed: 0'], inplace=True)

print('Shape:', df.shape)
df.head()

# --- CELL 6 ---
# Rename columns to descriptive names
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

print('✅ Columns after renaming:')
print(df.columns.tolist())
df.head()

# --- CELL 9 ---
# Shape, dtypes, non-null counts
print('=' * 50)
print(f'  Rows    : {df.shape[0]}')
print(f'  Columns : {df.shape[1]}')
print('=' * 50)
df.info()

# --- CELL 10 ---
# Detailed statistical summary
print('📋 Statistical Summary:')
df.describe().T.style.background_gradient(cmap='Blues')

# --- CELL 11 ---
# Data types and unique value counts
dtype_df = pd.DataFrame({
    'Data Type'   : df.dtypes,
    'Unique Values': df.nunique(),
    'Missing Values': df.isnull().sum(),
    'Missing %'   : (df.isnull().sum() / len(df) * 100).round(2)
})
print('📋 Column Overview:')
dtype_df

# --- CELL 13 ---
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100

missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing %', ascending=False)

if missing_df.empty:
    print('✅ No missing values found in the dataset!')
else:
    print(missing_df)
    plt.figure(figsize=(12, 4))
    sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap='viridis')
    plt.title('Missing Values Heatmap')
    plt.tight_layout()
    plt.show()

# --- CELL 15 ---
target = 'Price'

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Target Variable: Price', fontsize=14, fontweight='bold')

axes[0].hist(df[target], bins=30, color='steelblue', edgecolor='white', alpha=0.85)
axes[0].set_title('Distribution (Histogram)')
axes[0].set_xlabel(target)
axes[0].set_ylabel('Frequency')

df[target].plot(kind='kde', ax=axes[1], color='coral', linewidth=2)
axes[1].set_title('Density (KDE)')
axes[1].set_xlabel(target)

axes[2].boxplot(df[target], patch_artist=True,
                boxprops=dict(facecolor='mediumseagreen', color='black'))
axes[2].set_title('Box Plot')
axes[2].set_ylabel(target)

plt.tight_layout()
plt.show()

print(f'Skewness : {df[target].skew():.4f}')
print(f'Kurtosis : {df[target].kurt():.4f}')
print(f'Mean     : {df[target].mean():.2f}')
print(f'Median   : {df[target].median():.2f}')
print(f'Std Dev  : {df[target].std():.2f}')

# --- CELL 17 ---
features = [c for c in df.columns if c != target]
n_cols = 3
n_rows = (len(features) + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, n_rows * 4))
axes = axes.flatten()

for i, col in enumerate(features):
    axes[i].hist(df[col], bins=30, color='slateblue', edgecolor='white', alpha=0.8)
    axes[i].set_title(col, fontsize=10, fontweight='bold')
    axes[i].set_xlabel('')
    skew_val = df[col].skew()
    axes[i].annotate(f'Skew: {skew_val:.2f}', xy=(0.68, 0.92),
                     xycoords='axes fraction', fontsize=8,
                     color='red' if abs(skew_val) > 1 else 'green')

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Feature Distributions', fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()

# --- CELL 18 ---
skew_df = df[features].skew().reset_index()
skew_df.columns = ['Feature', 'Skewness']
skew_df['Skewness'] = skew_df['Skewness'].round(4)
skew_df['Level'] = skew_df['Skewness'].apply(
    lambda x: '⚠️ High' if abs(x) > 1 else ('🔶 Moderate' if abs(x) > 0.5 else '✅ Normal')
)
skew_df = skew_df.sort_values('Skewness', key=abs, ascending=False)
print('Skewness of All Features:')
skew_df

# --- CELL 20 ---
fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, n_rows * 4))
axes = axes.flatten()

for i, col in enumerate(features):
    axes[i].boxplot(df[col].dropna(), patch_artist=True,
                    boxprops=dict(facecolor='lightcoral', color='darkred'),
                    medianprops=dict(color='navy', linewidth=2))
    axes[i].set_title(col, fontsize=10, fontweight='bold')

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Box Plots — Outlier Detection', fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()

# --- CELL 21 ---
outlier_summary = {}
for col in df.select_dtypes(include=np.number).columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    n_out = ((df[col] < lower) | (df[col] > upper)).sum()
    outlier_summary[col] = {
        'Lower Fence': round(lower, 2),
        'Upper Fence': round(upper, 2),
        'Outlier Count': n_out,
        'Outlier %': round(n_out / len(df) * 100, 2)
    }

outlier_df = pd.DataFrame(outlier_summary).T
outlier_df = outlier_df.sort_values('Outlier Count', ascending=False)
print('📋 IQR Outlier Summary:')
outlier_df

# --- CELL 23 ---
plt.figure(figsize=(13, 10))
corr_matrix = df.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

sns.heatmap(
    corr_matrix, mask=mask, annot=True, fmt='.2f',
    cmap='coolwarm', center=0, linewidths=0.5,
    annot_kws={'size': 8}, square=True
)
plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# --- CELL 24 ---
corr_target = df.corr()[target].drop(target).sort_values()
colors = ['#e74c3c' if x < 0 else '#2ecc71' for x in corr_target.values]

plt.figure(figsize=(10, 7))
bars = plt.barh(corr_target.index, corr_target.values, color=colors, edgecolor='white', height=0.7)
plt.axvline(0, color='black', linewidth=1)
plt.title(f'Correlation of Features with {target}', fontsize=13, fontweight='bold')
plt.xlabel('Pearson Correlation Coefficient')

for bar, val in zip(bars, corr_target.values):
    plt.text(val + (0.01 if val >= 0 else -0.01), bar.get_y() + bar.get_height()/2,
             f'{val:.2f}', va='center', ha='left' if val >= 0 else 'right', fontsize=9)

plt.tight_layout()
plt.show()

print('\n🔝 Top Positive Correlations with target:')
print(corr_target[corr_target > 0].sort_values(ascending=False).to_string())
print('\n🔻 Top Negative Correlations with target:')
print(corr_target[corr_target < 0].sort_values().to_string())

# --- CELL 26 ---
fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, n_rows * 4))
axes = axes.flatten()

for i, col in enumerate(features):
    axes[i].scatter(df[col], df[target], alpha=0.4, s=15, color='royalblue')
    m, b = np.polyfit(df[col].fillna(df[col].median()), df[target], 1)
    x_line = np.linspace(df[col].min(), df[col].max(), 100)
    axes[i].plot(x_line, m * x_line + b, color='red', linewidth=1.5)
    corr_val = df[col].corr(df[target])
    axes[i].set_title(f'{col}\n(r = {corr_val:.2f})', fontsize=9, fontweight='bold')
    axes[i].set_xlabel(col, fontsize=8)
    axes[i].set_ylabel(target, fontsize=8)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle(f'Feature vs {target} (with Regression Line)', fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()

# --- CELL 28 ---
top_features = corr_target.abs().sort_values(ascending=False).head(5).index.tolist()
pair_cols = top_features + [target]

print(f'Top 5 features: {top_features}')

pair_plot = sns.pairplot(df[pair_cols], diag_kind='kde', plot_kws={'alpha': 0.4, 's': 15},
                         diag_kws={'fill': True})
pair_plot.fig.suptitle('Pair Plot — Top 5 Correlated Features + Target', y=1.02, fontsize=13)
plt.show()

# --- CELL 30 ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

df['charles_river'].value_counts().plot(
    kind='bar', ax=axes[0], color=['#3498db', '#e74c3c'],
    edgecolor='white', rot=0
)
axes[0].set_title('Charles River — Count Distribution')
axes[0].set_xticklabels(['Not Bounded (0)', 'Bounded (1)'])
axes[0].set_ylabel('Count')

df.boxplot(column=target, by='charles_river', ax=axes[1], patch_artist=True)
axes[1].set_title(f'{target} by Charles River')
axes[1].set_xlabel('Charles River (0 = No, 1 = Yes)')
plt.suptitle('')

plt.tight_layout()
plt.show()

group0 = df[df['charles_river'] == 0][target]
group1 = df[df['charles_river'] == 1][target]
t_stat, p_val = stats.ttest_ind(group0, group1)
print(f'\n📊 T-Test Results:')
print(f'  Mean (Not Bounded) : {group0.mean():.2f}')
print(f'  Mean (Bounded)     : {group1.mean():.2f}')
print(f'  T-Statistic        : {t_stat:.4f}')
print(f'  P-Value            : {p_val:.4f}')
print(f'  Significant        : {"Yes ✅" if p_val < 0.05 else "No ❌"}')

# --- CELL 33 ---
print(f'Missing values before treatment: {df.isnull().sum().sum()}')

num_cols = df.select_dtypes(include=np.number).columns.tolist()
for col in num_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)
        print(f'  Filled {col} with median')

print(f'Missing values after treatment : {df.isnull().sum().sum()}')
print('✅ Missing value treatment complete')

# --- CELL 35 ---
skip_cols = ['charles_river', target]
cap_cols = [c for c in num_cols if c not in skip_cols]

df_original = df.copy()

for col in cap_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    before = ((df[col] < lower) | (df[col] > upper)).sum()
    df[col] = df[col].clip(lower=lower, upper=upper)
    after  = ((df[col] < lower) | (df[col] > upper)).sum()
    print(f'{col:25s}  Outliers before: {before:3d}  →  after: {after}')

print('\n✅ Outlier capping (Winsorization) applied')

# --- CELL 37 ---
skew_threshold = 0.75
skewed_feats = []

for col in cap_cols:
    sk = df[col].skew()
    if abs(sk) > skew_threshold and df[col].min() >= 0:
        df[col] = np.log1p(df[col])
        skewed_feats.append(col)
        print(f'  log1p applied to: {col}  (skew was {sk:.3f})')

if not skewed_feats:
    print('No highly skewed features found above threshold.')

print(f'\n✅ Log transformation applied to {len(skewed_feats)} feature(s)')

# --- CELL 38 ---
before_skew = df_original[cap_cols].skew()
after_skew  = df[cap_cols].skew()

skew_compare = pd.DataFrame({
    'Skew Before': before_skew.round(4),
    'Skew After' : after_skew.round(4)
})
skew_compare['Improved'] = abs(skew_compare['Skew Before']) > abs(skew_compare['Skew After'])
skew_compare['Improved'] = skew_compare['Improved'].map({True: '✅', False: '—'})
print('Skewness Comparison (Before vs After):')
skew_compare

# --- CELL 40 ---
df['rooms_per_crime']     = df['avg_rooms'] / (df['crime_rate'] + 1e-6)
df['tax_per_room']        = df['property_tax'] / (df['avg_rooms'] + 1e-6)
df['industry_pollution']  = df['industrial_acres'] * df['nitric_oxide']

print('✅ New engineered features:')
print('  - rooms_per_crime    : avg_rooms / crime_rate')
print('  - tax_per_room       : property_tax / avg_rooms')
print('  - industry_pollution : industrial_acres * nitric_oxide')
print(f'\nDataset shape after feature engineering: {df.shape}')
df[['rooms_per_crime', 'tax_per_room', 'industry_pollution']].describe()

# --- CELL 42 ---
TARGET = 'Price'
X = df.drop(columns=[TARGET])
y = df[TARGET]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print('📦 Train-Test Split Summary:')
print(f'  Training samples : {X_train.shape[0]}  ({X_train.shape[0]/len(X_scaled)*100:.1f}%)')
print(f'  Test samples     : {X_test.shape[0]}   ({X_test.shape[0]/len(X_scaled)*100:.1f}%)')
print(f'  Features         : {X_train.shape[1]}')
print('\n✅ Data is ready for model training!')

# --- CELL 45 ---
import pickle
import time
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    AdaBoostRegressor, ExtraTreesRegressor
)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error,
    r2_score, mean_absolute_percentage_error
)

# Try importing XGBoost (install if not available)
try:
    from xgboost import XGBRegressor
    xgb_available = True
    print('✅ XGBoost available')
except ImportError:
    xgb_available = False
    print('⚠️  XGBoost not installed. Run: pip install xgboost')

print('✅ All model libraries imported')

# --- CELL 47 ---
def evaluate_model(name, model, X_tr, X_te, y_tr, y_te):
    """Fit model and return a dict of evaluation metrics."""
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)

    r2   = r2_score(y_te, y_pred)
    mae  = mean_absolute_error(y_te, y_pred)
    rmse = np.sqrt(mean_squared_error(y_te, y_pred))
    mape = mean_absolute_percentage_error(y_te, y_pred) * 100

    # 5-Fold Cross-Validation R²
    cv_scores = cross_val_score(model, X_tr, y_tr, cv=5, scoring='r2')
    cv_mean   = cv_scores.mean()
    cv_std    = cv_scores.std()

    return {
        'Model'     : name,
        'R²'        : round(r2, 4),
        'MAE'       : round(mae, 4),
        'RMSE'      : round(rmse, 4),
        'MAPE (%)'  : round(mape, 4),
        'CV R² Mean': round(cv_mean, 4),
        'CV R² Std' : round(cv_std, 4)
    }

print('✅ evaluate_model() helper defined')

# --- CELL 49 ---
baseline_models = {
    'Linear Regression'    : LinearRegression(),
    'Ridge Regression'     : Ridge(),
    'Lasso Regression'     : Lasso(),
    'ElasticNet'           : ElasticNet(),
    'Decision Tree'        : DecisionTreeRegressor(random_state=42),
    'Random Forest'        : RandomForestRegressor(random_state=42),
    'Gradient Boosting'    : GradientBoostingRegressor(random_state=42),
    'AdaBoost'             : AdaBoostRegressor(random_state=42),
    'Extra Trees'          : ExtraTreesRegressor(random_state=42),
    'K-Nearest Neighbors'  : KNeighborsRegressor(),
    'SVR'                  : SVR(),
}

if xgb_available:
    baseline_models['XGBoost'] = XGBRegressor(random_state=42, verbosity=0)

results = []
print('Training baseline models...\n')
for name, model in baseline_models.items():
    start = time.time()
    res = evaluate_model(name, model, X_train, X_test, y_train, y_test)
    elapsed = time.time() - start
    res['Time (s)'] = round(elapsed, 2)
    results.append(res)
    print(f"  {name:25s}  R²={res['R²']:.4f}  RMSE={res['RMSE']:.4f}  Time={elapsed:.2f}s")

results_df = pd.DataFrame(results).sort_values('R²', ascending=False).reset_index(drop=True)
print('\n✅ Baseline training complete!')

# --- CELL 50 ---
# Display styled leaderboard
print('📊 Baseline Model Leaderboard:')
results_df.style \
    .background_gradient(subset=['R²', 'CV R² Mean'], cmap='Greens') \
    .background_gradient(subset=['MAE', 'RMSE', 'MAPE (%)'], cmap='Reds_r') \
    .format(precision=4) \
    .set_caption('Higher R² and lower errors are better')

# --- CELL 51 ---
# Visual comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Baseline Model Comparison', fontsize=14, fontweight='bold')

palette = sns.color_palette('viridis', len(results_df))

# R² bar chart
bars = axes[0].barh(results_df['Model'][::-1], results_df['R²'][::-1],
                    color=palette, edgecolor='white')
axes[0].set_xlabel('R² Score')
axes[0].set_title('R² Score (Higher is Better)')
axes[0].axvline(0.8, color='red', linestyle='--', linewidth=1, label='0.80 threshold')
axes[0].legend()
for bar, val in zip(bars, results_df['R²'][::-1]):
    axes[0].text(val + 0.005, bar.get_y() + bar.get_height()/2,
                 f'{val:.3f}', va='center', fontsize=8)

# RMSE bar chart
bars2 = axes[1].barh(results_df['Model'][::-1], results_df['RMSE'][::-1],
                     color=palette[::-1], edgecolor='white')
axes[1].set_xlabel('RMSE')
axes[1].set_title('RMSE (Lower is Better)')
for bar, val in zip(bars2, results_df['RMSE'][::-1]):
    axes[1].text(val + 0.05, bar.get_y() + bar.get_height()/2,
                 f'{val:.3f}', va='center', fontsize=8)

plt.tight_layout()
plt.show()

print(f"\n🏆 Best Baseline Model: {results_df.iloc[0]['Model']}  (R²={results_df.iloc[0]['R²']})")

# --- CELL 53 ---
# Pick top 3 baseline models for tuning
top3_names = results_df['Model'].head(3).tolist()
print(f'🔬 Models selected for hyperparameter tuning: {top3_names}')

# --- CELL 54 ---
# ── Random Forest Tuning ──────────────────────────────────────────────────────
print('=' * 60)
print('  Tuning: Random Forest (RandomizedSearchCV)')
print('=' * 60)

rf_param_dist = {
    'n_estimators'     : [100, 200, 300, 500],
    'max_depth'        : [None, 5, 10, 15, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf' : [1, 2, 4],
    'max_features'     : ['sqrt', 'log2', 0.5]
}

rf_search = RandomizedSearchCV(
    RandomForestRegressor(random_state=42),
    param_distributions=rf_param_dist,
    n_iter=30,
    cv=5,
    scoring='r2',
    n_jobs=-1,
    random_state=42,
    verbose=1
)
rf_search.fit(X_train, y_train)

print(f'\n  Best Params : {rf_search.best_params_}')
print(f'  Best CV R²  : {rf_search.best_score_:.4f}')
best_rf = rf_search.best_estimator_

# --- CELL 55 ---
# ── Gradient Boosting Tuning ──────────────────────────────────────────────────
print('=' * 60)
print('  Tuning: Gradient Boosting (RandomizedSearchCV)')
print('=' * 60)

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

print(f'\n  Best Params : {gb_search.best_params_}')
print(f'  Best CV R²  : {gb_search.best_score_:.4f}')
best_gb = gb_search.best_estimator_

# --- CELL 56 ---
# ── XGBoost Tuning (if available) ────────────────────────────────────────────
if xgb_available:
    print('=' * 60)
    print('  Tuning: XGBoost (RandomizedSearchCV)')
    print('=' * 60)

    xgb_param_dist = {
        'n_estimators'    : [100, 200, 300, 500],
        'learning_rate'   : [0.01, 0.05, 0.1, 0.2],
        'max_depth'       : [3, 4, 5, 6, 8],
        'subsample'       : [0.6, 0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.6, 0.7, 0.8, 1.0],
        'reg_alpha'       : [0, 0.1, 0.5, 1.0],
        'reg_lambda'      : [1.0, 1.5, 2.0]
    }

    xgb_search = RandomizedSearchCV(
        XGBRegressor(random_state=42, verbosity=0),
        param_distributions=xgb_param_dist,
        n_iter=30,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    xgb_search.fit(X_train, y_train)

    print(f'\n  Best Params : {xgb_search.best_params_}')
    print(f'  Best CV R²  : {xgb_search.best_score_:.4f}')
    best_xgb = xgb_search.best_estimator_
else:
    print('⚠️  XGBoost not available, skipping XGBoost tuning.')

# --- CELL 57 ---
# ── Extra Trees Tuning (GridSearchCV — smaller grid) ──────────────────────────
print('=' * 60)
print('  Tuning: Extra Trees (GridSearchCV)')
print('=' * 60)

et_param_grid = {
    'n_estimators': [100, 300],
    'max_depth'   : [None, 10, 20],
    'max_features': ['sqrt', 'log2']
}

et_search = GridSearchCV(
    ExtraTreesRegressor(random_state=42),
    param_grid=et_param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1,
    verbose=1
)
et_search.fit(X_train, y_train)

print(f'\n  Best Params : {et_search.best_params_}')
print(f'  Best CV R²  : {et_search.best_score_:.4f}')
best_et = et_search.best_estimator_

# --- CELL 58 ---
# ── Ridge Tuning (GridSearchCV) ───────────────────────────────────────────────
print('=' * 60)
print('  Tuning: Ridge Regression (GridSearchCV)')
print('=' * 60)

ridge_param_grid = {
    'alpha': [0.01, 0.1, 1.0, 5.0, 10.0, 50.0, 100.0]
}

ridge_search = GridSearchCV(
    Ridge(),
    param_grid=ridge_param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1,
    verbose=0
)
ridge_search.fit(X_train, y_train)

print(f'\n  Best Params : {ridge_search.best_params_}')
print(f'  Best CV R²  : {ridge_search.best_score_:.4f}')
best_ridge = ridge_search.best_estimator_

# --- CELL 60 ---
tuned_models = {
    'Random Forest (Tuned)'    : best_rf,
    'Gradient Boosting (Tuned)': best_gb,
    'Extra Trees (Tuned)'      : best_et,
    'Ridge (Tuned)'            : best_ridge,
}
if xgb_available:
    tuned_models['XGBoost (Tuned)'] = best_xgb

tuned_results = []
print('Evaluating tuned models...\n')
for name, model in tuned_models.items():
    res = evaluate_model(name, model, X_train, X_test, y_train, y_test)
    tuned_results.append(res)
    print(f"  {name:30s}  R²={res['R²']:.4f}  RMSE={res['RMSE']:.4f}")

tuned_df = pd.DataFrame(tuned_results).sort_values('R²', ascending=False).reset_index(drop=True)
print('\n✅ Tuned model evaluation complete!')

# --- CELL 61 ---
# Combine baseline + tuned results into one leaderboard
all_results_df = pd.concat([results_df.drop(columns=['Time (s)'], errors='ignore'),
                             tuned_df], ignore_index=True)
all_results_df = all_results_df.sort_values('R²', ascending=False).reset_index(drop=True)

print('🏆 Final Model Leaderboard (Baseline + Tuned):')
all_results_df.style \
    .background_gradient(subset=['R²', 'CV R² Mean'], cmap='Greens') \
    .background_gradient(subset=['MAE', 'RMSE', 'MAPE (%)'], cmap='Reds_r') \
    .format(precision=4) \
    .highlight_max(subset=['R²', 'CV R² Mean'], color='gold') \
    .highlight_min(subset=['MAE', 'RMSE', 'MAPE (%)'], color='lightgreen')

# --- CELL 62 ---
# Visual: Grouped metric comparison
top10 = all_results_df.head(10)

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.suptitle('Model Performance Comparison (Top 10)', fontsize=15, fontweight='bold')

metrics = ['R²', 'MAE', 'RMSE', 'MAPE (%)']
cmaps   = ['Greens', 'Oranges', 'Reds', 'Purples']
better  = ['higher', 'lower', 'lower', 'lower']

for ax, metric, cmap, direction in zip(axes.flatten(), metrics, cmaps, better):
    data = top10.sort_values(metric, ascending=(direction == 'lower'))
    colors = plt.cm.get_cmap(cmap)(np.linspace(0.4, 0.9, len(data)))
    bars = ax.barh(data['Model'], data[metric], color=colors, edgecolor='white')
    ax.set_title(f'{metric}  ({direction} is better)', fontweight='bold')
    ax.set_xlabel(metric)
    for bar, val in zip(bars, data[metric]):
        ax.text(val * 1.005 if val > 0 else val - 0.005,
                bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=8)

plt.tight_layout()
plt.show()

# --- CELL 64 ---
# Identify the best model by R²
best_model_name = all_results_df.iloc[0]['Model']
best_model_metrics = all_results_df.iloc[0]

# Map name → fitted estimator object
all_fitted = {**baseline_models, **tuned_models}
best_model = all_fitted[best_model_name]

print('=' * 55)
print(f'  🏆 Best Model : {best_model_name}')
print('=' * 55)
print(f"  R²           : {best_model_metrics['R²']}")
print(f"  MAE          : {best_model_metrics['MAE']}")
print(f"  RMSE         : {best_model_metrics['RMSE']}")
print(f"  MAPE (%)     : {best_model_metrics['MAPE (%)']}")
print(f"  CV R² Mean   : {best_model_metrics['CV R² Mean']} ± {best_model_metrics['CV R² Std']}")

# --- CELL 65 ---
# Predict on test set with the best model
y_pred_best = best_model.predict(X_test)
residuals   = y_test.values - y_pred_best

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle(f'Best Model Diagnostics: {best_model_name}', fontsize=13, fontweight='bold')

# 1. Actual vs Predicted
axes[0].scatter(y_test, y_pred_best, alpha=0.5, s=25, color='steelblue', edgecolor='none')
lo = min(y_test.min(), y_pred_best.min())
hi = max(y_test.max(), y_pred_best.max())
axes[0].plot([lo, hi], [lo, hi], 'r--', linewidth=2, label='Perfect Fit')
axes[0].set_xlabel('Actual Price')
axes[0].set_ylabel('Predicted Price')
axes[0].set_title('Actual vs Predicted')
axes[0].legend()

# 2. Residuals vs Predicted
axes[1].scatter(y_pred_best, residuals, alpha=0.5, s=25, color='coral', edgecolor='none')
axes[1].axhline(0, color='black', linewidth=1.5, linestyle='--')
axes[1].set_xlabel('Predicted Price')
axes[1].set_ylabel('Residual')
axes[1].set_title('Residuals vs Predicted')

# 3. Residual Distribution
axes[2].hist(residuals, bins=30, color='mediumseagreen', edgecolor='white', alpha=0.85)
axes[2].axvline(0, color='red', linestyle='--')
axes[2].set_xlabel('Residual')
axes[2].set_ylabel('Frequency')
axes[2].set_title('Residual Distribution')

plt.tight_layout()
plt.show()

# --- CELL 66 ---
# Q-Q Plot for residual normality
fig, ax = plt.subplots(figsize=(6, 5))
stats.probplot(residuals, dist='norm', plot=ax)
ax.set_title(f'Q-Q Plot of Residuals — {best_model_name}', fontweight='bold')
plt.tight_layout()
plt.show()

# --- CELL 67 ---
# Feature Importance (if supported by the best model)
if hasattr(best_model, 'feature_importances_'):
    importances = pd.Series(best_model.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=True)

    plt.figure(figsize=(10, 7))
    colors_fi = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(importances)))
    importances.plot(kind='barh', color=colors_fi, edgecolor='white')
    plt.title(f'Feature Importances — {best_model_name}', fontsize=13, fontweight='bold')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.show()

    top5_imp = importances.sort_values(ascending=False).head(5)
    print('\n🔝 Top 5 Most Important Features:')
    for feat, imp in top5_imp.items():
        print(f'  {feat:25s} : {imp:.4f}')
elif hasattr(best_model, 'coef_'):
    coefs = pd.Series(np.abs(best_model.coef_), index=X.columns).sort_values(ascending=True)
    plt.figure(figsize=(10, 7))
    coefs.plot(kind='barh', color='steelblue', edgecolor='white')
    plt.title(f'Coefficient Magnitudes — {best_model_name}', fontsize=13, fontweight='bold')
    plt.xlabel('|Coefficient|')
    plt.tight_layout()
    plt.show()
else:
    print('Feature importance not available for this model type.')

# --- CELL 69 ---
import os

# Build a safe filename from the model name
safe_name = best_model_name.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('-', '')
model_path  = f'best_model_{safe_name}.pkl'
scaler_path = 'scaler.pkl'

# Save best model
with open(model_path, 'wb') as f:
    pickle.dump(best_model, f)

# Save the scaler (needed to preprocess new input data)
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)

model_size  = os.path.getsize(model_path) / 1024
scaler_size = os.path.getsize(scaler_path) / 1024

print('=' * 55)
print('  ✅ Files saved successfully!')
print('=' * 55)
print(f'  Model  → {model_path:40s} ({model_size:.1f} KB)')
print(f'  Scaler → {scaler_path:40s} ({scaler_size:.1f} KB)')
print(f'\n  Best Model  : {best_model_name}')
print(f'  R² on Test  : {best_model_metrics["R²"]}')
print(f'  RMSE        : {best_model_metrics["RMSE"]}')

# --- CELL 71 ---
# Load the saved model and scaler from disk
with open(model_path, 'rb') as f:
    loaded_model = pickle.load(f)

with open(scaler_path, 'rb') as f:
    loaded_scaler = pickle.load(f)

# Verify predictions match
y_pred_loaded = loaded_model.predict(X_test)
r2_loaded     = r2_score(y_test, y_pred_loaded)

print('✅ Model loaded from disk successfully!')
print(f'  Loaded model R² : {r2_loaded:.4f}')
print(f'  Original model R²: {best_model_metrics["R²"]}')
assert round(r2_loaded, 4) == best_model_metrics['R²'], 'Mismatch!'
print('  ✅ Predictions match — model integrity verified!')

# --- CELL 73 ---
# Example: predict house price for a new sample
# Fill values in the same column order as X

sample = pd.DataFrame([{
    'crime_rate'        : 0.005,
    'residential_land'  : 18.0,
    'industrial_acres'  : 2.31,
    'charles_river'     : 0,
    'nitric_oxide'      : 0.538,
    'avg_rooms'         : 6.5,
    'old_units_ratio'   : 65.2,
    'employment_dist'   : 4.09,
    'highway_access'    : 1,
    'property_tax'      : 296.0,
    'pupil_teacher_ratio': 15.3,
    'black_proportion'  : 396.9,
    'lower_status_pct'  : 4.98,
    'rooms_per_crime'   : 6.5 / (0.005 + 1e-6),
    'tax_per_room'      : 296.0 / (6.5 + 1e-6),
    'industry_pollution': 2.31 * 0.538
}])

# Ensure column order matches training
sample = sample[X.columns]

# Scale using the saved scaler
sample_scaled = loaded_scaler.transform(sample)

# Predict
predicted_price = loaded_model.predict(sample_scaled)[0]

print('🏠 New Sample Prediction')
print('=' * 40)
print(f'  Predicted Price: ${predicted_price:.2f}k')
print(f'  (i.e., ~${predicted_price * 1000:,.0f})')

# --- CELL 75 ---
final_summary = {
    'Stage': [
        'Data Loading & Renaming',
        'EDA',
        'Preprocessing',
        'Feature Engineering',
        'Feature Scaling',
        'Baseline Models Trained',
        'Models Hyperparameter-Tuned',
        'Best Model',
        'Best R²  (Test)',
        'Best RMSE (Test)',
        'Model Saved'
    ],
    'Detail': [
        f'{df.shape[0]} rows × {df.shape[1]} cols | medv → Price',
        'Distributions, outliers, correlation, scatter, pair plot',
        'Missing value imputation, IQR capping, log1p transform',
        '3 interaction features added',
        'StandardScaler | 80/20 train-test split',
        str(len(baseline_models)),
        'RF, GB, XGBoost, Extra Trees, Ridge (RandomizedSearchCV / GridSearchCV)',
        best_model_name,
        str(best_model_metrics['R²']),
        str(best_model_metrics['RMSE']),
        f'{model_path}  +  {scaler_path}'
    ],
    'Status': ['✅'] * 11
}

final_df = pd.DataFrame(final_summary)
print('🎉 House Price Prediction — Project Complete!')
final_df
