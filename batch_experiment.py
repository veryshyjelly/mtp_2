import numpy as np
import matplotlib.pyplot as plt
import json
import os
from datetime import datetime
from market_env import RealMarketEnvironment, RegimeDetector
from agents import SingleTaskAgent, RSMT2OAgent
from metrics import PerformanceEvaluator

# --- EXPERIMENT CONFIGURATION ---
TICKERS =["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "BHARTIARTL.NS", "ICICIBANK.NS"] # Indian NIFTY 50 Stocks
START_DATE = "2016-01-01"
END_DATE = "2026-01-01"
NUM_RUNS = 10  # Number of independent Monte Carlo simulations per stock

def generate_latex_plots(structured_results):
    """
    Generates publication-ready grouped bar charts with error bars for LaTeX.
    Saves them as vector graphics (.pdf) in the 'figures/' directory.
    """
    os.makedirs("figures", exist_ok=True)
    
    tickers = structured_results["metadata"]["tickers"]
    experiments = structured_results["experiments"]
    
    metrics_to_plot = {
        "Sharpe_Ratio": "Mean Sharpe Ratio (Higher is Better)",
        "Sortino_Ratio": "Mean Sortino Ratio (Higher is Better)",
        "Max_Drawdown": "Maximum Drawdown (Closer to 0 is Better)"
    }
    
    x = np.arange(len(tickers))
    width = 0.35  # width of the bars
    
    for metric, ylabel in metrics_to_plot.items():
        baseline_means, baseline_stds = [], []
        rs_means, rs_stds = [],[]
        
        for t in tickers:
            if t not in experiments: continue
            
            b_data = experiments[t]["Single-Task ASMG (Baseline)"][metric]
            rs_data = experiments[t]["RS-MT²O (Ours)"][metric]
            
            baseline_means.append(b_data["mean"])
            baseline_stds.append(b_data["std_dev"])
            rs_means.append(rs_data["mean"])
            rs_stds.append(rs_data["std_dev"])
            
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot bars with error bars
        rects1 = ax.bar(x - width/2, baseline_means, width, yerr=baseline_stds, 
                        label='Single-Task ASMG (Baseline)', capsize=5, color='#e74c3c', alpha=0.8)
        rects2 = ax.bar(x + width/2, rs_means, width, yerr=rs_stds, 
                        label='RS-MT²O (Ours)', capsize=5, color='#2ecc71', alpha=0.8)

        # Formatting
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.set_title(f'Comparative Performance: {metric.replace("_", " ")}', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(tickers, fontsize=11)
        ax.legend(fontsize=11)
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        
        # Save as PDF for flawless LaTeX integration
        filename = f"figures/{metric.lower()}_comparison.pdf"
        plt.tight_layout()
        plt.savefig(filename, format='pdf', bbox_inches='tight')
        plt.close()
        print(f"Saved plot: {filename}")

def run_batch_experiment():
    evaluator = PerformanceEvaluator()
    
    # Custom Metric: Profit Factor
    def custom_profit_factor(pnl_series):
        profits = np.sum([p for p in pnl_series if p > 0])
        losses = np.abs(np.sum([p for p in pnl_series if p < 0]))
        return profits / losses if losses > 0 else 0.0
    evaluator.register_metric("Profit_Factor", custom_profit_factor)

    # Master dictionary to hold all structured results
    structured_results = {
        "metadata": {
            "tickers": TICKERS,
            "start_date": START_DATE,
            "end_date": END_DATE,
            "num_runs": NUM_RUNS,
            "timestamp": datetime.now().isoformat()
        },
        "experiments": {}
    }

    for ticker in TICKERS:
        print(f"\n{'='*50}\nProcessing Ticker: {ticker}\n{'='*50}")
        
        try:
            # 1. Load Market Data ONCE per ticker (Historical data doesn't change)
            env = RealMarketEnvironment(ticker=ticker, start_date=START_DATE, end_date=END_DATE)
            steps = env.steps
        except Exception as e:
            print(f"Skipping {ticker} due to error: {e}")
            continue

        # Data structure for this specific ticker
        ticker_results = {
            "Single-Task ASMG (Baseline)": {metric:[] for metric in evaluator.metrics.keys()},
            "RS-MT²O (Ours)": {metric:[] for metric in evaluator.metrics.keys()}
        }

        # 2. Run N independent Monte Carlo simulations
        for run in range(NUM_RUNS):
            print(f"  -> Monte Carlo Run {run + 1}/{NUM_RUNS}...")
            
            # Re-initialize fresh agents for each run
            agents = {
                "Single-Task ASMG (Baseline)": SingleTaskAgent(input_dim=3),
                "RS-MT²O (Ours)": RSMT2OAgent(n_regimes=env.n_regimes, input_dim=3)
            }
            detector = RegimeDetector(sticky_steps=3)
            
            # 3. Simulate through time
            for t in range(steps):
                state = env.states[t]
                stable_regime = detector.update(env.regime_history[t])
                inaction = env.is_inaction_zone(t)
                
                for name, agent in agents.items():
                    if inaction:
                        agent.pnl_history.append(0.0) # Paper 8: Band of inaction
                    else:
                        agent.act_and_train(t, state, env, stable_regime)
            
            # 4. Evaluate this specific run
            for name, agent in agents.items():
                metrics = evaluator.evaluate(agent.pnl_history)
                for metric_name, val in metrics.items():
                    ticker_results[name][metric_name].append(val)

        # 5. Calculate Statistical Aggregates (Mean and Std Dev)
        aggregated_stats = {}
        for agent_name, metrics in ticker_results.items():
            aggregated_stats[agent_name] = {}
            for metric_name, values in metrics.items():
                # Clean invalid values (like infinity) before stats
                clean_vals = [v for v in values if not np.isinf(v) and not np.isnan(v)]
                aggregated_stats[agent_name][metric_name] = {
                    "raw_runs": values,
                    "mean": float(np.mean(clean_vals)) if clean_vals else 0.0,
                    "std_dev": float(np.std(clean_vals)) if clean_vals else 0.0
                }
                
        # 6. Calculate "Win Rate vs Baseline" for RS-MT2O
        # (How often did RS-MT2O beat Single-Task in terms of Sharpe Ratio?)
        rs_mt2o_sharpes = aggregated_stats["RS-MT²O (Ours)"]["Sharpe_Ratio"]["raw_runs"]
        baseline_sharpes = aggregated_stats["Single-Task ASMG (Baseline)"]["Sharpe_Ratio"]["raw_runs"]
        
        wins = sum(1 for rs, base in zip(rs_mt2o_sharpes, baseline_sharpes) if rs > base)
        win_rate = (wins / NUM_RUNS) * 100.0
        
        aggregated_stats["Comparison"] = {
            "RS_MT2O_Sharpe_Win_Rate_Percent": win_rate
        }

        structured_results["experiments"][ticker] = aggregated_stats
        print(f"     [Result] RS-MT²O Mean Sharpe: {aggregated_stats['RS-MT²O (Ours)']['Sharpe_Ratio']['mean']:.4f}")
        print(f"     [Result] RS-MT²O Beat Baseline {win_rate}% of the time.")

    # 7. Export to JSON
    output_file = "simulation_results.json"
    with open(output_file, "w") as f:
        json.dump(structured_results, f, indent=4)
        
    print(f"\nSimulation complete! Structured data saved to '{output_file}'.")
    
    # 8. Generate LaTeX-ready plots
    print("Generating publication-ready plots for LaTeX...")
    generate_latex_plots(structured_results)

if __name__ == "__main__":
    run_batch_experiment()
