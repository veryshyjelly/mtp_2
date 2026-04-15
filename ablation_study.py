import numpy as np
import matplotlib.pyplot as plt
import os
from market_env import RealMarketEnvironment, RegimeDetector
from agents import RSMT2OAgent
from metrics import PerformanceEvaluator

def run_ablation():
    os.makedirs("figures", exist_ok=True)
    TICKER = "HDFCBANK.NS"
    print(f"Running Ablation Study on {TICKER}...")
    
    env = RealMarketEnvironment(ticker=TICKER, start_date="2016-01-01", end_date="2026-01-01")
    steps = env.steps
    evaluator = PerformanceEvaluator()
    
    # Hyperparameters to test
    gammas = [0.1, 1.0, 5.0]     # 0.1=High Transfer, 1.0=Balanced, 5.0=Isolated (No Transfer)
    mus =[0.01, 0.1, 0.5]       # 0.01=Too narrow, 0.1=Balanced, 0.5=Too wide/noisy
    NUM_RUNS = 5                 # 5 runs per config for speed
    
    results_gamma = {}
    results_mu = {}
    
    # --- 1. Test Gamma (Fixing mu=0.1) ---
    print("\n--- Testing Transfer Matrix Decay (Gamma) ---")
    for g in gammas:
        sharpes =[]
        for r in range(NUM_RUNS):
            agent = RSMT2OAgent(n_regimes=env.n_regimes, input_dim=3, gamma=g, mu=0.1)
            detector = RegimeDetector(sticky_steps=3)
            for t in range(steps):
                if env.is_inaction_zone(t):
                    agent.pnl_history.append(0.0)
                else:
                    agent.act_and_train(t, env.states[t], env, detector.update(env.regime_history[t]))
            sharpes.append(evaluator.evaluate(agent.pnl_history)["Sharpe_Ratio"])
        results_gamma[str(g)] = (np.mean(sharpes), np.std(sharpes))
        print(f"Gamma={g} | Mean Sharpe: {np.mean(sharpes):.4f}")

    # --- 2. Test Mu (Fixing gamma=1.0) ---
    print("\n--- Testing ASMG Smoothing Radius (Mu) ---")
    for m in mus:
        sharpes =[]
        for r in range(NUM_RUNS):
            agent = RSMT2OAgent(n_regimes=env.n_regimes, input_dim=3, gamma=1.0, mu=m)
            detector = RegimeDetector(sticky_steps=3)
            for t in range(steps):
                if env.is_inaction_zone(t):
                    agent.pnl_history.append(0.0)
                else:
                    agent.act_and_train(t, env.states[t], env, detector.update(env.regime_history[t]))
            sharpes.append(evaluator.evaluate(agent.pnl_history)["Sharpe_Ratio"])
        results_mu[str(m)] = (np.mean(sharpes), np.std(sharpes))
        print(f"Mu={m} | Mean Sharpe: {np.mean(sharpes):.4f}")

    # --- 3. Plotting for LaTeX ---
    # Plot Gamma Ablation
    fig, ax = plt.subplots(figsize=(6, 5))
    x_pos = np.arange(len(gammas))
    means = [results_gamma[str(g)][0] for g in gammas]
    stds = [results_gamma[str(g)][1] for g in gammas]
    ax.bar(x_pos, means, yerr=stds, capsize=5, color='#3498db', alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"$\gamma={g}$" for g in gammas])
    ax.set_title("Sensitivity to Transfer Decay ($\gamma$)")
    ax.set_ylabel("Mean Sharpe Ratio")
    plt.tight_layout()
    plt.savefig("figures/ablation_gamma.pdf")
    
    # Plot Mu Ablation
    fig, ax = plt.subplots(figsize=(6, 5))
    x_pos = np.arange(len(mus))
    means =[results_mu[str(m)][0] for m in mus]
    stds = [results_mu[str(m)][1] for m in mus]
    ax.bar(x_pos, means, yerr=stds, capsize=5, color='#9b59b6', alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"$\mu={m}$" for m in mus])
    ax.set_title("Sensitivity to ASMG Smoothing Radius ($\mu$)")
    ax.set_ylabel("Mean Sharpe Ratio")
    plt.tight_layout()
    plt.savefig("figures/ablation_mu.pdf")
    print("\nAblation plots saved to figures/ablation_gamma.pdf and figures/ablation_mu.pdf")

if __name__ == "__main__":
    run_ablation()