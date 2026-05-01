import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'data'
OUT = BASE / 'outputs'
OUT.mkdir(exist_ok=True)

prices = pd.read_csv(DATA / 'sample_prices.csv', parse_dates=['date'])
factors = pd.read_csv(DATA / 'sample_factors.csv', parse_dates=['date'])

# monthly return for each stock
prices = prices.sort_values(['ticker', 'date'])
prices['ret_next'] = prices.groupby('ticker')['close'].pct_change().shift(-1)

# factor standardization by month
def zscore(x):
    std = x.std(ddof=0)
    return (x - x.mean()) / (std if std != 0 else 1)

for col in ['momentum', 'value', 'quality', 'volatility']:
    factors[col + '_z'] = factors.groupby('date')[col].transform(zscore)

factors['score'] = factors['momentum_z'] + factors['value_z'] + factors['quality_z'] - factors['volatility_z']
merged = factors.merge(prices[['date','ticker','ret_next']], on=['date','ticker'], how='left').dropna()

portfolio_returns = []
benchmark_returns = []
for d, g in merged.groupby('date'):
    top = g.nlargest(5, 'score')
    portfolio_returns.append([d, top['ret_next'].mean()])
    benchmark_returns.append([d, g['ret_next'].mean()])

res = pd.DataFrame(portfolio_returns, columns=['date','strategy_ret'])
bench = pd.DataFrame(benchmark_returns, columns=['date','benchmark_ret'])
res = res.merge(bench, on='date')
res['strategy_nav'] = (1 + res['strategy_ret']).cumprod()
res['benchmark_nav'] = (1 + res['benchmark_ret']).cumprod()

def max_drawdown(nav):
    running_max = nav.cummax()
    dd = nav / running_max - 1
    return dd.min()

def annualized_return(nav, periods_per_year=12):
    n = len(nav)
    return nav.iloc[-1] ** (periods_per_year / n) - 1

def annualized_vol(ret, periods_per_year=12):
    return ret.std(ddof=1) * np.sqrt(periods_per_year)

def sharpe(ret, periods_per_year=12):
    vol = annualized_vol(ret, periods_per_year)
    return ret.mean() * periods_per_year / vol if vol != 0 else np.nan

metrics = pd.DataFrame({
    'metric': ['Annualized Return','Annualized Volatility','Max Drawdown','Sharpe Ratio'],
    'strategy': [annualized_return(res['strategy_nav']), annualized_vol(res['strategy_ret']), max_drawdown(res['strategy_nav']), sharpe(res['strategy_ret'])],
    'benchmark': [annualized_return(res['benchmark_nav']), annualized_vol(res['benchmark_ret']), max_drawdown(res['benchmark_nav']), sharpe(res['benchmark_ret'])]
})

res.to_csv(OUT / 'backtest_result.csv', index=False)
metrics.to_csv(OUT / 'performance_metrics.csv', index=False)

plt.figure(figsize=(8,4.5))
plt.plot(res['date'], res['strategy_nav'], label='Multi-factor Strategy')
plt.plot(res['date'], res['benchmark_nav'], label='Equal-weight Benchmark')
plt.xlabel('Date')
plt.ylabel('Net Asset Value')
plt.legend()
plt.tight_layout()
plt.savefig(OUT / 'nav_comparison.png', dpi=180)
print(metrics)
