import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

DATA_PATH = "data/sample_pair_prices.csv"
OUTPUT_DIR = "outputs"

def max_drawdown(nav):
    peak = nav.cummax()
    return (nav / peak - 1).min()

def sharpe_ratio(ret, periods_per_year=252):
    vol = ret.std() * np.sqrt(periods_per_year)
    return np.nan if vol == 0 else ret.mean() * periods_per_year / vol

def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    train = df.iloc[:220]

    model = LinearRegression()
    model.fit(train[["asset_x"]], train["asset_y"])
    alpha = model.intercept_
    beta = model.coef_[0]

    df["spread"] = df["asset_y"] - (alpha + beta * df["asset_x"])
    df["spread_mean_60"] = df["spread"].rolling(60).mean()
    df["spread_std_60"] = df["spread"].rolling(60).std()
    df["zscore"] = (df["spread"] - df["spread_mean_60"]) / df["spread_std_60"]

    entry = 1.5
    exit_level = 0.3
    position = 0
    positions = []

    for z in df["zscore"]:
        if np.isnan(z):
            positions.append(0)
            continue
        if position == 0:
            if z > entry:
                position = -1
            elif z < -entry:
                position = 1
        elif position == 1 and z > -exit_level:
            position = 0
        elif position == -1 and z < exit_level:
            position = 0
        positions.append(position)

    df["position"] = positions
    df["ret_x"] = df["asset_x"].pct_change().fillna(0)
    df["ret_y"] = df["asset_y"].pct_change().fillna(0)

    gross_ret = df["position"].shift(1).fillna(0) * (df["ret_y"] - beta * df["ret_x"])
    turnover = df["position"].diff().abs().fillna(0)
    transaction_cost = 0.0005
    df["strategy_return"] = gross_ret - turnover * transaction_cost
    df["strategy_nav"] = (1 + df["strategy_return"]).cumprod()

    df["benchmark_return"] = 0.5 * df["ret_x"] + 0.5 * df["ret_y"]
    df["benchmark_nav"] = (1 + df["benchmark_return"]).cumprod()

    df.dropna().to_csv(f"{OUTPUT_DIR}/pairs_trading_backtest.csv", index=False)

    metrics = pd.DataFrame([
        ["hedge_alpha", alpha],
        ["hedge_beta", beta],
        ["strategy_total_return", df["strategy_nav"].iloc[-1] - 1],
        ["strategy_annual_volatility", df["strategy_return"].std() * np.sqrt(252)],
        ["strategy_max_drawdown", max_drawdown(df["strategy_nav"])],
        ["strategy_sharpe", sharpe_ratio(df["strategy_return"])],
        ["trade_signal_changes", int((df["position"].diff().abs() > 0).sum())],
    ], columns=["item", "value"])
    metrics.to_csv(f"{OUTPUT_DIR}/performance_metrics.csv", index=False)

    plt.figure(figsize=(10, 5))
    plt.plot(df["date"], df["asset_x"], label="Asset X")
    plt.plot(df["date"], df["asset_y"] / beta, label="Asset Y adjusted by beta")
    plt.xlabel("Date")
    plt.ylabel("Adjusted Price")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/adjusted_price_comparison.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(df["date"], df["zscore"], label="Spread Z-score")
    plt.axhline(entry, linestyle="--")
    plt.axhline(-entry, linestyle="--")
    plt.axhline(0, linestyle="--")
    plt.xlabel("Date")
    plt.ylabel("Z-score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/spread_zscore.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(df["date"], df["strategy_nav"], label="Pairs Trading Strategy")
    plt.plot(df["date"], df["benchmark_nav"], label="Equal-weight Benchmark")
    plt.xlabel("Date")
    plt.ylabel("Net Asset Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/strategy_nav.png", dpi=160)
    plt.close()

    print("配对交易与统计套利策略结果已输出。")
    print(metrics)

if __name__ == "__main__":
    main()
