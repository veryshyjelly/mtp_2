import numpy as np

class PerformanceEvaluator:
    def __init__(self):
        self.metrics = {
            "Cumulative_PnL": self.calc_cumulative_pnl,
            "Sharpe_Ratio": self.calc_sharpe_ratio,
            "Sortino_Ratio": self.calc_sortino_ratio,
            "Max_Drawdown": self.calc_max_drawdown,
            "Win_Rate": self.calc_win_rate,
            "Profit_Factor": self.calc_profit_factor
        }

    def register_metric(self, name, func):
        self.metrics[name] = func

    def evaluate(self, pnl_series):
        pnl_arr = np.array(pnl_series)
        return {name: func(pnl_arr) for name, func in self.metrics.items()}

    @staticmethod
    def calc_cumulative_pnl(pnl_series):
        return np.sum(pnl_series)

    @staticmethod
    def calc_sharpe_ratio(pnl_series, risk_free_rate=0.0):
        if len(pnl_series) == 0 or np.std(pnl_series) == 0:
            return 0.0
        # Daily data annualization for NSE (252 trading days)
        return (np.mean(pnl_series) - risk_free_rate) / np.std(pnl_series) * np.sqrt(252)

    @staticmethod
    def calc_sortino_ratio(pnl_series, risk_free_rate=0.0):
        if len(pnl_series) == 0:
            return 0.0
        mean_return = np.mean(pnl_series)
        # Filter for negative returns only (Downside Deviation)
        downside_returns = pnl_series[pnl_series < 0]
        if len(downside_returns) == 0 or np.std(downside_returns) == 0:
            return 0.0
        downside_std = np.std(downside_returns)
        return (mean_return - risk_free_rate) / downside_std * np.sqrt(252)

    @staticmethod
    def calc_max_drawdown(pnl_series):
        if len(pnl_series) == 0: return 0.0
        cumulative = np.cumsum(pnl_series)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = cumulative - running_max
        return np.min(drawdown)

    @staticmethod
    def calc_win_rate(pnl_series):
        wins = sum(1 for p in pnl_series if p > 0)
        total_trades = sum(1 for p in pnl_series if p != 0)
        return wins / total_trades if total_trades > 0 else 0.0
        
    @staticmethod
    def calc_profit_factor(pnl_series):
        profits = np.sum([p for p in pnl_series if p > 0])
        losses = np.abs(np.sum([p for p in pnl_series if p < 0]))
        return profits / losses if losses > 0 else float('inf')