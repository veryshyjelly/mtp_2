import numpy as np
import pandas as pd
import torch
import yfinance as yf

class RegimeDetector:
    """Hysteresis filter to prevent regime flickering."""
    def __init__(self, sticky_steps=3):
        self.current = 0
        self.candidate = 0
        self.candidate_count = 0
        self.sticky_steps = sticky_steps

    def update(self, raw_regime):
        if raw_regime != self.current:
            if raw_regime == self.candidate:
                self.candidate_count += 1
            else:
                self.candidate = raw_regime
                self.candidate_count = 1
            
            if self.candidate_count >= self.sticky_steps:
                self.current = self.candidate
                self.candidate_count = 0
        return self.current

class RealMarketEnvironment:
    """
    Market Environment built on real historical stock data.
    Infers regimes from rolling volatility and uses High-Low as a spread proxy.
    """
    def __init__(self, ticker="AAPL", start_date="2020-01-01", end_date="2024-01-01", n_regimes=3):
        self.ticker = ticker
        self.n_regimes = n_regimes
        
        # Broker cost assumptions
        self.kappa = 0.001  # Base spread/commission cost (e.g., 0.1%)
        self.lam = 0.05     # Slippage multiplier during high volatility
        
        self._load_and_process_data(ticker, start_date, end_date)

    def _load_and_process_data(self, ticker, start_date, end_date):
        print(f"Downloading data for {ticker}...")
        df = yf.download(ticker, start=start_date, end=end_date, progress=False)
        
        if df.empty:
            raise ValueError(f"No data found for ticker {ticker}.")
            
        # 1. Calculate Returns
        df['Return'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # 2. Calculate Rolling Volatility (20-day window)
        df['Volatility'] = df['Return'].rolling(window=20).std()
        
        # 3. Spread Proxy: (High - Low) / Close
        # (Standard proxy when Bid-Ask order book data is unavailable)
        df['Spread_Proxy'] = (df['High'] - df['Low']) / df['Close']
        
        df = df.dropna().copy()
        
        # 4. Infer Regimes based on Volatility Quantiles
        # e.g., Bottom 33% = Calm (0), Mid 33% = Volatile (1), Top 33% = Crisis (2)
        quantiles = df['Volatility'].quantile([0.33, 0.66]).values
        def classify_regime(vol):
            if vol < quantiles[0]: return 0
            elif vol < quantiles[1]: return 1
            else: return 2
            
        df['Raw_Regime'] = df['Volatility'].apply(classify_regime)
        
        # Store necessary data as numpy arrays for fast lookup
        self.prices = df['Close'].values
        self.returns = df['Return'].values
        self.volatility = df['Volatility'].values
        self.spreads = df['Spread_Proxy'].values
        self.regime_history = df['Raw_Regime'].values
        
        # Build State Tensors: [Return, Volatility, Spread]
        self.states =[
            torch.tensor([ret, vol, spr], dtype=torch.float32) 
            for ret, vol, spr in zip(self.returns, self.volatility, self.spreads)
        ]
        self.steps = len(self.states) - 1 # Reserve last step for final reward calculation

    def peek_reward(self, t, current_position, new_position):
        """
        Estimate reward for the ASMG Gradient without advancing time.
        We look at the actual historical t+1 return.
        """
        if t >= self.steps: return 0.0
        
        # Actual future return
        price_return = self.returns[t+1]
        gross_pnl = new_position * price_return
        
        # Transaction costs (Paper 8 impact model)
        turnover = abs(new_position - current_position)
        cost = 0.0
        if turnover > 0:
            vol = self.volatility[t]
            cost = self.kappa * turnover + self.lam * vol * (turnover**2)
            
        return gross_pnl - cost

    def evaluate_action(self, t, current_position, new_position):
        """Exact same as peek_reward since history is deterministic."""
        return self.peek_reward(t, current_position, new_position)

    def is_inaction_zone(self, t):
        """
        Paper 8: Band of Inaction. 
        If the spread proxy is unusually high compared to recent volatility, don't trade.
        """
        spread = self.spreads[t]
        vol = self.volatility[t]
        # Tuning threshold: if spread proxy > 2x daily volatility
        return spread > 2.0 * vol