import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from scipy.stats import spearmanr

DATA_PATH = "data/sample_factor_panel.csv"
OUTPUT_DIR = "outputs"

def annual_return(nav, periods_per_year=252/5):
    total = nav.iloc[-1] / nav.iloc[0] - 1
    years = len(nav) / periods_per_year
    return (1 + total) ** (1 / years) - 1

def annual_volatility(ret, periods_per_year=252/5):
    return ret.std() * np.sqrt(periods_per_year)

def max_drawdown(nav):
    peak = nav.cummax()
    return (nav / peak - 1).min()

def sharpe_ratio(ret, periods_per_year=252/5):
    vol = annual_volatility(ret, periods_per_year)
    return np.nan if vol == 0 else ret.mean() * periods_per_year / vol

def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    features = ["size", "value", "quality", "momentum", "vol_20"]
    target = "fwd_return_5d"
    all_dates = sorted(df["date"].unique())
    train_window = 160
    rebalance_step = 5
    predictions = []

    for i in range(train_window, len(all_dates) - rebalance_step, rebalance_step):
        train_dates = all_dates[i-train_window:i]
        test_date = all_dates[i]
        train = df[df["date"].isin(train_dates)]
        test = df[df["date"] == test_date].copy()

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("rf", RandomForestRegressor(
                n_estimators=60,
                max_depth=4,
                min_samples_leaf=8,
                random_state=42,
                n_jobs=1
            ))
        ])
        model.fit(train[features], train[target])
        test["pred_fwd_return_5d"] = model.predict(test[features])
        predictions.append(test[["date", "ticker", target, "pred_fwd_return_5d"]])

    pred = pd.concat(predictions, ignore_index=True)
    pred.to_csv(f"{OUTPUT_DIR}/predictions.csv", index=False)

    ic_rows = []
    for d, g in pred.groupby("date"):
        ic = g[target].corr(g["pred_fwd_return_5d"])
        rank_ic = spearmanr(g[target], g["pred_fwd_return_5d"]).correlation
        ic_rows.append([d, ic, rank_ic])
    ic_df = pd.DataFrame(ic_rows, columns=["date", "IC", "RankIC"])
    ic_df.to_csv(f"{OUTPUT_DIR}/ic_series.csv", index=False)

    portfolio_rows = []
    for d, g in pred.groupby("date"):
        g = g.sort_values("pred_fwd_return_5d", ascending=False)
        n_top = max(1, int(len(g) * 0.2))
        portfolio_rows.append([d, g.head(n_top)[target].mean(), g[target].mean()])
    port = pd.DataFrame(portfolio_rows, columns=["date", "strategy_5d_return", "benchmark_5d_return"])
    port["strategy_nav"] = (1 + port["strategy_5d_return"]).cumprod()
    port["benchmark_nav"] = (1 + port["benchmark_5d_return"]).cumprod()
    port.to_csv(f"{OUTPUT_DIR}/portfolio_backtest.csv", index=False)

    strategy_ret = port["strategy_5d_return"]
    benchmark_ret = port["benchmark_5d_return"]
    metrics = pd.DataFrame([
        ["Strategy", annual_return(port["strategy_nav"]), annual_volatility(strategy_ret), max_drawdown(port["strategy_nav"]), sharpe_ratio(strategy_ret)],
        ["Benchmark", annual_return(port["benchmark_nav"]), annual_volatility(benchmark_ret), max_drawdown(port["benchmark_nav"]), sharpe_ratio(benchmark_ret)],
        ["Average IC", ic_df["IC"].mean(), np.nan, np.nan, np.nan],
        ["Average RankIC", ic_df["RankIC"].mean(), np.nan, np.nan, np.nan],
    ], columns=["item", "annual_return_or_ic", "annual_volatility", "max_drawdown", "sharpe"])
    metrics.to_csv(f"{OUTPUT_DIR}/performance_metrics.csv", index=False)

    plt.figure(figsize=(10, 5))
    plt.plot(port["date"], port["strategy_nav"], label="ML Alpha Strategy")
    plt.plot(port["date"], port["benchmark_nav"], label="Equal-weight Benchmark")
    plt.xlabel("Date")
    plt.ylabel("Net Asset Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/nav_comparison.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(ic_df["date"], ic_df["RankIC"], label="Rank IC")
    plt.axhline(0, linestyle="--")
    plt.xlabel("Date")
    plt.ylabel("Rank IC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/rank_ic_series.png", dpi=160)
    plt.close()

    print("机器学习 Alpha 因子预测与组合回测结果已输出。")
    print(metrics)

if __name__ == "__main__":
    main()
