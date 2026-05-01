import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'data'
OUT = BASE / 'outputs'
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA / 'sample_index_close.csv', parse_dates=['date'])
df = df.sort_values('date')
df['return'] = df['close'].pct_change()
df['rolling_vol_20d'] = df['return'].rolling(20).std() * np.sqrt(252)
df['lag_return'] = df['return'].shift(1)
df = df.dropna().reset_index(drop=True)

# Simple AR(1) by least squares: return_t = a + b * return_{t-1}
X = np.column_stack([np.ones(len(df)), df['lag_return'].values])
y = df['return'].values
beta = np.linalg.inv(X.T @ X) @ X.T @ y
df['pred_return'] = X @ beta

# Direction accuracy
acc = (np.sign(df['pred_return']) == np.sign(df['return'])).mean()
summary = pd.DataFrame({
    'metric': ['intercept','lag_return_coef','direction_accuracy','mean_daily_return','annualized_volatility'],
    'value': [beta[0], beta[1], acc, df['return'].mean(), df['return'].std() * np.sqrt(252)]
})
df.to_csv(OUT / 'model_result.csv', index=False)
summary.to_csv(OUT / 'summary_metrics.csv', index=False)

plt.figure(figsize=(8,4.5))
plt.plot(df['date'], df['rolling_vol_20d'])
plt.xlabel('Date')
plt.ylabel('20D Annualized Volatility')
plt.tight_layout()
plt.savefig(OUT / 'rolling_volatility.png', dpi=180)

plt.figure(figsize=(8,4.5))
plt.scatter(df['return'], df['pred_return'], s=12, alpha=0.7)
plt.xlabel('Actual Return')
plt.ylabel('Predicted Return')
plt.tight_layout()
plt.savefig(OUT / 'return_prediction_scatter.png', dpi=180)
print(summary)
