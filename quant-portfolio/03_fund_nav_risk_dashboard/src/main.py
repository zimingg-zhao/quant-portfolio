import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'data'
OUT = BASE / 'outputs'
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA / 'sample_fund_nav.csv', parse_dates=['date'])
df = df.sort_values(['fund','date'])
df['ret'] = df.groupby('fund')['nav'].pct_change()

def max_drawdown(nav):
    running_max = nav.cummax()
    return (nav / running_max - 1).min()

metrics=[]
for fund, g in df.dropna().groupby('fund'):
    nav = g['nav'].reset_index(drop=True)
    ret = g['ret'].reset_index(drop=True)
    annual_ret = nav.iloc[-1] ** (52/len(nav)) - 1
    annual_vol = ret.std(ddof=1) * np.sqrt(52)
    sharpe = ret.mean() * 52 / annual_vol if annual_vol != 0 else np.nan
    metrics.append([fund, annual_ret, annual_vol, max_drawdown(nav), sharpe])
metrics = pd.DataFrame(metrics, columns=['fund','annualized_return','annualized_volatility','max_drawdown','sharpe_ratio'])
metrics.to_csv(OUT / 'risk_metrics.csv', index=False)

pivot = df.pivot(index='date', columns='fund', values='nav')
plt.figure(figsize=(8,4.5))
for c in pivot.columns:
    plt.plot(pivot.index, pivot[c], label=c)
plt.xlabel('Date')
plt.ylabel('Net Asset Value')
plt.legend()
plt.tight_layout()
plt.savefig(OUT / 'fund_nav_comparison.png', dpi=180)

plt.figure(figsize=(8,4.5))
plt.bar(metrics['fund'], metrics['max_drawdown'])
plt.xlabel('Fund')
plt.ylabel('Max Drawdown')
plt.tight_layout()
plt.savefig(OUT / 'max_drawdown_bar.png', dpi=180)
print(metrics)
