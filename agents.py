import torch
import torch.nn as nn
import numpy as np

# --- 1. Base Neural Network ---
class TradingPolicy(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh()
        )

    def get_action(self, state):
        with torch.no_grad():
            val = self.net(state).item()
            if val > 0.3: return 1.0
            elif val < -0.3: return -1.0
            else: return 0.0

def get_flat_params(model):
    return torch.cat([p.contiguous().view(-1) for p in model.parameters()])

def set_flat_params(model, flat_params):
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(flat_params[offset:offset + numel].view(p.shape))
        offset += numel

# --- 2. Base Agent Class (ASMG Optimizer) ---
class ASMGAgent:
    """Implements True ASMG (Paper 2): Mean AND Covariance adaptation."""
    # FIX: Replaced 'model_dim' with 'input_dim' to let it size itself dynamically
    def __init__(self, input_dim=3, lr_mu=0.05, lr_sigma=0.01, n_samples=20, mu=0.1):
        self.lr_mu = lr_mu
        self.lr_sigma = lr_sigma
        self.n_samples = n_samples
        self.mu_radius = mu # Renamed to avoid clashing with the 'mu' weights
        self.model = TradingPolicy(input_dim=input_dim)
        
        self.mu = get_flat_params(self.model)
        self.sigma = torch.ones_like(self.mu) * 0.1 
        self.current_position = 0.0
        self.pnl_history =[]

    def estimate_gradient(self, state, env, t):
        samples, rewards = [],[]
        
        for _ in range(self.n_samples):
            z = torch.randn_like(self.mu)
            x = self.mu + torch.sqrt(self.sigma) * z
            
            set_flat_params(self.model, x)
            action = self.model.get_action(state)
            r = env.peek_reward(t, self.current_position, action)
            
            samples.append(z)
            rewards.append(r)
            
        rewards = torch.tensor(rewards, dtype=torch.float32)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
        
        grad_mu = torch.zeros_like(self.mu)
        grad_sigma = torch.zeros_like(self.sigma)
        
        for z, r in zip(samples, rewards):
            grad_mu += (1.0 / self.sigma) * z * r
            grad_sigma += ((z**2) / self.sigma - 1.0) * r * 0.5
            
        return grad_mu / self.n_samples, grad_sigma / self.n_samples

# --- 3. RS-MT²O Agent (Our Proposed Model) ---
class RSMT2OAgent:
    def __init__(self, n_regimes=3, input_dim=3, gamma=1.0, mu=0.1):
        self.n_regimes = n_regimes
        self.gamma = gamma
        self.agents =[ASMGAgent(input_dim=input_dim, mu=mu) for _ in range(n_regimes)]
        self.param_dim = self.agents[0].mu.shape[0]
        self.W = self._build_diagonal_transfer_matrix()
        self.pnl_history =[]
        self.current_position = 0.0

    def _build_diagonal_transfer_matrix(self):
        W = torch.zeros((self.n_regimes, self.n_regimes, self.param_dim))
        for i in range(self.n_regimes):
            # USE self.gamma HERE
            row = torch.tensor([np.exp(-self.gamma * abs(i - j)) for j in range(self.n_regimes)])
            row = row / row.sum()
            row = torch.clamp(row, max=1.0)
            if row[i] < 0.5:
                scale = (1.0 - 0.5) / (1.0 - row[i])
                row = row * scale
                row[i] = 0.5
            W[i] = row.unsqueeze(1).expand(-1, self.param_dim)
        return W

    def act_and_train(self, t, state, env, active_regime):
        agent = self.agents[active_regime]
        
        grad_mu, grad_sigma = agent.estimate_gradient(state, env, t)
        
        all_mus = torch.stack([a.mu for a in self.agents]) # Shape: [N, d]
        transfer_weights = self.W[active_regime]           # Shape: [N, d]
        
        # direct element-wise multiplication as both are [N, d]
        mu_transfer = (transfer_weights * all_mus).sum(dim=0)
        
        # Update
        agent.mu = mu_transfer + agent.lr_mu * grad_mu
        agent.sigma = torch.clamp(agent.sigma + agent.lr_sigma * grad_sigma, min=1e-4)
        
        set_flat_params(agent.model, agent.mu)
        action = agent.model.get_action(state)
        
        reward = env.evaluate_action(t, self.current_position, action)
        self.current_position = action
        self.pnl_history.append(reward)

# --- 4. Standard Single-Task Baseline ---
class SingleTaskAgent(ASMGAgent):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pnl_history =[]
        
    def act_and_train(self, t, state, env, regime=None):
        # 1. Estimate gradient using ASMG (Paper 2)
        grad_mu, grad_sigma = self.estimate_gradient(state, env, t)
        
        # 2. Standard ASMG update (No MT2O Transfer)
        self.mu = self.mu + self.lr_mu * grad_mu
        self.sigma = torch.clamp(self.sigma + self.lr_sigma * grad_sigma, min=1e-4)
        
        # 3. Apply weights and act
        set_flat_params(self.model, self.mu)
        action = self.model.get_action(state)
        
        # 4. Evaluate and record
        reward = env.evaluate_action(t, self.current_position, action)
        self.current_position = action
        self.pnl_history.append(reward)