from dataclasses import dataclass
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.core.groupby.generic import DataFrameGroupBy


@dataclass
class AssetSpecificParams:
    z_score_entry_threshold: float | None = None
    z_score_notional_multiplier_pct: float | None = None
    max_notional_pct_of_equity: float | None = None
    z_score_exit_threshold: float | None = None


@dataclass
class BacktestConfig:
    asset_specific_params: dict[str, AssetSpecificParams] | None = None
    allowed_assets: list[str] | None = None
    data_file: str = "fundings_test_case.csv"
    output_pnl_curve: str = "backtest_pnl_curve.png"
    start_capital: float = 50_000.0
    base_notional_pct_of_equity: float = 0.20  # e.g., 20% of equity
    max_notional_pct_of_equity: float = 0.80  # e.g., 80% of equity
    z_score_notional_multiplier_pct: float = (
        0.10  # e.g., 10% more equity per Z-score point
    )
    margin_rate: float = 0.10
    fee_rate: float = 0.0005
    z_score_window: int = 72
    z_score_entry_threshold: float = 1.0
    z_score_exit_threshold: float = 0.1
    trade_hours: list[int] | None = None


class StrategyBacktester:
    def __init__(self, config: BacktestConfig):
        self.config: BacktestConfig = config
        self.effective_rates: pd.DataFrame | None = None
        self.signal_df: pd.DataFrame | None = None
        self.executed_trades: pd.DataFrame | None = None
        self.equity_curve: pd.DataFrame | None = None

    def run(self):
        print("Starting backtest...")
        self._load_and_prepare_data()
        self._generate_signals()

        if self.signal_df is None or self.signal_df.empty:
            self._handle_no_trades()
        else:
            self._simulate_portfolio()

        self._analyze_and_plot_results()
        print("Backtest complete.")

    def _load_and_prepare_data(self):
        df = pd.read_csv(self.config.data_file)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["funding_timestamp"] = pd.to_datetime(df["funding_timestamp"])
        df = df[df["timestamp"] <= df["funding_timestamp"]]

        idx = df.groupby(["ticker", "funding_timestamp"])["timestamp"].idxmax()
        df_effective = df.loc[idx].reset_index(drop=True)

        def parse_ticker(ticker: str) -> tuple[str, str]:
            asset = ticker.split("@")[0].split("-")[0]
            exchange = ticker.split("@")[1]
            return asset, exchange

        df_effective[["asset", "exchange"]] = df_effective["ticker"].apply(
            lambda x: pd.Series(parse_ticker(x))
        )

        self.effective_rates = df_effective
        print("Data loaded and prepared.")

    def _generate_signals(self):
        if self.effective_rates is None:
            raise ValueError("Effective rates must be loaded first.")

        df = self.effective_rates.pivot(
            index=["funding_timestamp", "asset"],
            columns="exchange",
            values="funding_rate",
        ).reset_index()

        if self.config.allowed_assets:
            df = df[df["asset"].isin(self.config.allowed_assets)]

        df.dropna(inplace=True)
        df["rate_difference"] = df["HYPERLIQUID"] - df["OKEX"]
        df.sort_values(by=["asset", "funding_timestamp"], inplace=True)

        # fmt: off
        def compute_indicators(group: pd.DataFrame, name: pd.Series):
            group = group.copy()
            group["asset"] = name
            group["rolling_mean"] = group["rate_difference"].rolling(self.config.z_score_window).mean()
            group["rolling_std"] = group["rate_difference"].rolling(self.config.z_score_window).std()
            group["z_score"] = (group["rate_difference"] - group["rolling_mean"]) / group["rolling_std"]
            return group
        # fmt: on

        # Ignore type issues: pandas-stubs is acting weird
        df = cast(
            pd.DataFrame,
            df.groupby("asset").apply(  # pyright: ignore[reportCallIssue]
                lambda x: compute_indicators(x, x.name),
                include_groups=False,  # pyright: ignore[reportCallIssue]
            ),
        )
        df.dropna(inplace=True)
        df.reset_index(drop=True, inplace=True)

        # --- Signal Generation (Entry Signal Only) ---
        df["entry_signal"] = False
        grouped_df: DataFrameGroupBy[str, Literal[True]] = df.groupby("asset")  # pyright: ignore[reportAssignmentType]
        for asset_name, group in grouped_df:
            current_entry_threshold = self.config.z_score_entry_threshold

            if (
                self.config.asset_specific_params
                and asset_name in self.config.asset_specific_params
            ):
                asset_params = self.config.asset_specific_params[asset_name]
                if asset_params.z_score_entry_threshold is not None:
                    current_entry_threshold = asset_params.z_score_entry_threshold

            z_abs = group["z_score"].abs()
            group_entry_signal = z_abs > current_entry_threshold
            df.loc[group.index, "entry_signal"] = group_entry_signal

        # Apply time-based filtering if trade_hours are specified
        if self.config.trade_hours:
            df["hour"] = df["funding_timestamp"].dt.hour
            df["entry_signal"] = df["entry_signal"] & df["hour"].isin(
                self.config.trade_hours
            )
            df.drop(columns=["hour"], inplace=True)

        self.signal_df = df.sort_values("funding_timestamp")

        print("Signals generated.")

    def _simulate_portfolio(self):
        if self.signal_df is None:
            return

        equity = self.config.start_capital
        all_timestamps = self.signal_df["funding_timestamp"].unique()
        first_fund_ts = cast(pd.Timestamp, all_timestamps.min())
        start_ts = first_fund_ts - pd.Timedelta(hours=1)
        equity_curve = [{"timestamp": start_ts, "equity": equity}]

        executed_trades: list[dict[str, Any]] = []
        open_positions: dict[str, dict[str, Any]] = {}

        signal_df_indexed = self.signal_df.set_index(["funding_timestamp", "asset"])
        timestamps: list[pd.Timestamp] = sorted(all_timestamps)

        for ts in timestamps:
            capital_for_new_trades = equity

            # --- 1. Accrue PnL for open positions ---
            assets_to_close: list[str] = []
            total_period_pnl = 0.0
            for asset, position in open_positions.items():
                try:
                    current_signal = cast(pd.Series, signal_df_indexed.loc[(ts, asset)])  # pyright: ignore[reportInvalidCast]
                    rate_diff = cast(float, current_signal["rate_difference"])

                    # The PnL for this period is the rate diff * notional
                    # The sign of the PnL depends on the direction of the original trade
                    entry_z_score = cast(float, position["entry_z_score"])
                    period_pnl = cast(
                        float,
                        np.sign(entry_z_score) * rate_diff * position["notional"],
                    )
                    position["cumulative_pnl"] += period_pnl
                    total_period_pnl += period_pnl

                    # --- 2. Check for exit signals ---
                    z_score = cast(float, current_signal["z_score"])
                    current_exit_threshold = self.config.z_score_exit_threshold
                    if (
                        self.config.asset_specific_params
                        and asset in self.config.asset_specific_params
                    ):
                        asset_params = self.config.asset_specific_params[asset]
                        if asset_params.z_score_exit_threshold is not None:
                            current_exit_threshold = asset_params.z_score_exit_threshold

                    if abs(z_score) < current_exit_threshold:
                        assets_to_close.append(asset)

                except KeyError:
                    # Data for this timestamp/asset might not exist, hold position
                    continue

            equity += total_period_pnl

            # --- 3. Close positions that hit exit criteria ---
            for asset in assets_to_close:
                position = open_positions.pop(asset)

                exit_fee = cast(float, position["notional"]) * self.config.fee_rate
                equity -= exit_fee

                entry_fee = cast(float, position["transaction_cost"])
                total_cost = entry_fee + exit_fee
                # fmt: off
                trade_summary = {
                    "asset": asset,
                    "entry_timestamp": position["entry_timestamp"],
                    "exit_timestamp": ts,
                    "notional": position["notional"],
                    "margin_used": position["margin"],
                    "entry_z_score": position["entry_z_score"],
                    "cumulative_pnl": position["cumulative_pnl"],
                    "transaction_cost": total_cost,
                    "net_pnl": position["cumulative_pnl"] - total_cost,
                }
                # fmt: on
                executed_trades.append(trade_summary)

            # --- 4. Check for new entry signals ---
            available_margin_capital = capital_for_new_trades

            try:
                period_signals = signal_df_indexed.loc[ts].reset_index()
            except KeyError:
                continue  # No signals for this timestamp

            # Sort by signal strength to prioritize trades
            period_signals = period_signals.reindex(
                period_signals["z_score"].abs().sort_values(ascending=False).index
            )

            for _, signal in period_signals.iterrows():
                asset = cast(str, signal["asset"])
                if asset in open_positions:
                    continue

                if not signal["entry_signal"]:
                    continue

                base_pct = self.config.base_notional_pct_of_equity
                max_pct = self.config.max_notional_pct_of_equity
                multiplier_pct = self.config.z_score_notional_multiplier_pct
                entry_thresh = self.config.z_score_entry_threshold

                if (
                    self.config.asset_specific_params
                    and asset in self.config.asset_specific_params
                ):
                    asset_params = self.config.asset_specific_params[asset]
                    if asset_params.z_score_entry_threshold is not None:
                        entry_thresh = asset_params.z_score_entry_threshold
                    if asset_params.z_score_notional_multiplier_pct is not None:
                        multiplier_pct = asset_params.z_score_notional_multiplier_pct
                    if asset_params.max_notional_pct_of_equity is not None:
                        max_pct = asset_params.max_notional_pct_of_equity

                z_abs = abs(cast(float, signal["z_score"]))
                base_notional = capital_for_new_trades * base_pct
                max_notional = capital_for_new_trades * max_pct

                # Calculate notional based on equity and Z-score strength
                dynamic_notional = base_notional + (
                    (z_abs - entry_thresh) * (capital_for_new_trades * multiplier_pct)
                )
                notional = cast(
                    float,
                    np.clip(dynamic_notional, base_notional, max_notional),
                )

                margin = notional * self.config.margin_rate

                if available_margin_capital > margin:
                    available_margin_capital -= margin

                    # Open new position
                    entry_fee = notional * self.config.fee_rate
                    equity -= entry_fee
                    open_positions[asset] = {
                        "entry_timestamp": ts,
                        "notional": notional,
                        "margin": margin,
                        "entry_z_score": signal["z_score"],
                        "cumulative_pnl": 0,  # PnL starts accruing from the next period
                        "transaction_cost": entry_fee,
                    }

            equity_curve.append({"timestamp": ts, "equity": equity})

        # --- Mark-to-market and close any remaining open positions at the end ---
        if open_positions:
            final_ts = timestamps[-1]
            for asset, position in open_positions.items():
                # PnL has already been accrued. Now subtract final exit fee
                exit_fee = cast(float, position["notional"]) * self.config.fee_rate
                equity -= exit_fee

                # Record the completed trade, but do not update equity further
                # PnL has already been accrued up to the final timestamp
                # fmt: off
                total_cost = cast(float, position["transaction_cost"]) + exit_fee
                trade_summary = {
                    "asset": asset,
                    "entry_timestamp": position["entry_timestamp"],
                    "exit_timestamp": final_ts,
                    "notional": position["notional"],
                    "margin_used": position["margin"],
                    "entry_z_score": position["entry_z_score"],
                    "cumulative_pnl": position["cumulative_pnl"],
                    "transaction_cost": total_cost,
                    "net_pnl": position["cumulative_pnl"] - total_cost,
                }
                # fmt: on
                executed_trades.append(trade_summary)

            equity_curve.append(
                {"timestamp": final_ts + pd.Timedelta(hours=1), "equity": equity}
            )

        self.executed_trades = (
            pd.DataFrame(executed_trades) if executed_trades else pd.DataFrame()
        )
        self.equity_curve = pd.DataFrame(equity_curve)
        print("Portfolio simulation complete.")

    def _analyze_and_plot_results(self):
        if self.equity_curve is None or self.executed_trades is None:
            print("Backtest results are not available.")
            return

        equity = self.equity_curve["equity"]
        trades = self.executed_trades
        start = self.config.start_capital
        end = equity.iloc[-1] if not equity.empty else start
        pnl = end - start

        returns = equity.pct_change().dropna()

        if not returns.empty and len(self.equity_curve) > 1:
            ts: pd.Series[pd.Timestamp] = self.equity_curve["timestamp"]
            duration_seconds = (ts.max() - ts.min()).total_seconds()
            duration_days = duration_seconds / (24 * 3600)

            if duration_days > 0:
                periods_per_year = len(returns) / duration_days * 365
                annualization_factor = cast(float, np.sqrt(periods_per_year))
            else:
                annualization_factor = 1.0
        else:
            annualization_factor = 1.0

        sharpe = (
            annualization_factor * returns.mean() / returns.std()
            if not returns.empty and returns.std() > 0
            else 0
        )
        drawdown = (equity / equity.cummax()) - 1
        max_drawdown = drawdown.min() if not drawdown.empty else 0

        print("\n--- Backtest Summary ---")
        print(f"Start Equity: ${start:,.2f}")
        print(f"End Equity:   ${end:,.2f}")
        print(f"Net PnL:      ${pnl:,.2f}")
        print(f"Sharpe Ratio: {sharpe:.2f}")
        print(f"Max Drawdown: {max_drawdown:.2%}")
        print(f"Total Trades: {len(trades)}")

        if not trades.empty:
            print("\n--- Trades ---")
            trades["holding_period_hours"] = (
                trades["exit_timestamp"] - trades["entry_timestamp"]
            ).dt.total_seconds() / 3600

            pd.set_option("display.width", 1000)
            pd.set_option("display.max_columns", 10)

            # fmt: off
            print(
                trades[[
                    "asset", "entry_timestamp", "exit_timestamp", "holding_period_hours",
                    "notional", "margin_used", "entry_z_score", "net_pnl",
                ]].round(2).to_string(index=False)
            )
            # fmt: on

        if not self.equity_curve.empty:
            df = self.equity_curve.dropna(subset=["timestamp"])
            plt.figure(figsize=(15, 7))
            plt.plot(df["timestamp"], df["equity"], marker=".")
            plt.title("Portfolio Equity Curve")
            plt.xlabel("Date")
            plt.ylabel("Equity ($)")
            plt.grid(True)
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(self.config.output_pnl_curve)
            print(f"\nSaved equity curve to '{self.config.output_pnl_curve}'")
            try:
                from IPython.core.getipython import get_ipython

                if get_ipython() is not None:
                    plt.show()
            except ImportError:
                pass

    def _handle_no_trades(self):
        print("\nNo valid trade signals found.")
        self.equity_curve = pd.DataFrame(
            [{"timestamp": pd.Timestamp.now(), "equity": self.config.start_capital}]
        )
        self.executed_trades = pd.DataFrame()


if __name__ == "__main__":
    config = BacktestConfig(
        # Assets with high autocorrelation and strong performance
        allowed_assets=["TIA", "ETH", "SOL"],
        # Increase selectivity for higher conviction trades
        z_score_entry_threshold=1.5,
        # Equity-based notional sizing
        max_notional_pct_of_equity=1.0,  # Max position size is 100% of equity
        z_score_notional_multiplier_pct=0.70,  # Increase position size by 70% of equity per Z-score point
        # Asset-specific tuning
        asset_specific_params={
            "TIA": AssetSpecificParams(
                max_notional_pct_of_equity=1.2,
            ),
        },
    )
    StrategyBacktester(config).run()
