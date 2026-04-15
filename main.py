import matplotlib.pyplot as plt
import numpy as np
from market_env import RealMarketEnvironment, RegimeDetector
from agents import SingleTaskAgent, RSMT2OAgent
from metrics import PerformanceEvaluator

def run_experiment():
    TICKER = "AAPL" # Change to any Yahoo Finance ticker (e.g., AAPL, SPY, BTC-USD)
    
    print(f"1. Generating Real Market Environment for {TICKER}...")
    # Initialize real data environment
    env = RealMarketEnvironment(ticker=TICKER, start_date="2020-01-01", end_date="2024-01-01")
    steps = env.steps
    
    # Extension: Regime Hysteresis to prevent flickering
    detector = RegimeDetector(sticky_steps=3)
    
    agents = {
        "Single-Task ASMG (Baseline)": SingleTaskAgent(input_dim=3),
        "RS-MT²O (Ours)": RSMT2OAgent(n_regimes=env.n_regimes, input_dim=3)
    }
    
    print(f"2. Simulating Agents over {steps} Historical Days...")
    for t in range(steps):
        state = env.states[t]
        raw_regime = env.regime_history[t]
        stable_regime = detector.update(raw_regime)
        inaction = env.is_inaction_zone(t)
        
        for name, agent in agents.items():
            if inaction:
                # Paper 8: Band of Inaction - Do not trade or update
                agent.pnl_history.append(0.0) 
            else:
                agent.act_and_train(t, state, env, stable_regime)
                    
        if t > 0 and t % 250 == 0:
            print(f"   Processed {t}/{steps} days...")

    print("\n3. Evaluating Performance...")
    evaluator = PerformanceEvaluator()
    
    # Custom Metric
    def custom_profit_factor(pnl_series):
        profits = np.sum([p for p in pnl_series if p > 0])
        losses = np.abs(np.sum([p for p in pnl_series if p < 0]))
        return profits / losses if losses > 0 else float('inf')
        
    evaluator.register_metric("Profit_Factor", custom_profit_factor)

    results_table = {}
    for name, agent in agents.items():
        results_table[name] = evaluator.evaluate(agent.pnl_history)
        
    print(f"\n{'Model':<28} | {'Cum PnL':<10} | {'Sharpe':<10} | {'Max DD':<10} | {'Profit Factor'}")
    print("-" * 80)
    for name, res in results_table.items():
        print(f"{name:<28} | {res['Cumulative_PnL']:<10.4f} | {res['Sharpe_Ratio']:<10.4f} | {res['Max_Drawdown']:<10.4f} | {res['Profit_Factor']:<10.4f}")

    # 4. Plotting
    plt.figure(figsize=(12, 6))
    for name, agent in agents.items():
        cumulative_pnl = np.cumsum(agent.pnl_history)
        # Convert log returns PnL back to percentage for better readability
        cumulative_pct = (np.exp(cumulative_pnl) - 1) * 100 
        
        plt.plot(cumulative_pct, label=f"{name} (Sharpe: {results_table[name]['Sharpe_Ratio']:.2f})")
        
    plt.title(f"Cumulative Performance on {TICKER}: RS-MT²O vs Baseline")
    plt.xlabel("Trading Days")
    plt.ylabel("Cumulative Returns (%) - Net of Transaction Costs")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_experiment()