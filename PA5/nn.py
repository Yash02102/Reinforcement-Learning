import numpy as np
from algo import ValueFunctionWithApproximation

class ValueFunctionWithNN(ValueFunctionWithApproximation):
    def __init__(self,
                 state_dims):
        """
        state_dims: the number of dimensions of state space
        """
        import torch
        import torch.nn as nn

        torch.manual_seed(0)
        self.model = nn.Sequential(
            nn.Linear(state_dims, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        # A slightly larger learning rate helps the network converge
        # to a good approximation within 1000 training episodes.
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=0.005, betas=(0.9, 0.999)
        )
        self.loss_fn = nn.MSELoss()

    def __call__(self,s):
        import torch

        self.model.eval()
        with torch.no_grad():
            s_t = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
            value = self.model(s_t).item()
        return value

    def update(self,alpha,G,s_tau):
        import torch

        self.model.train()
        s_tau_t = torch.tensor(s_tau, dtype=torch.float32).unsqueeze(0)
        target = torch.tensor([[G]], dtype=torch.float32)

        pred = self.model(s_tau_t)
        loss = self.loss_fn(pred, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return None

