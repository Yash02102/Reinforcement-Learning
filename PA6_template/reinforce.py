from typing import Iterable
import numpy as np

class PiApproximationWithNN():
    def __init__(self,
                 state_dims,
                 num_actions,
                 alpha):
        """
        state_dims: the number of dimensions of state space
        action_dims: the number of possible actions
        alpha: learning rate
        """
        import torch
        import torch.nn as nn

        torch.manual_seed(0)
        self.num_actions = num_actions
        self.model = nn.Sequential(
            nn.Linear(state_dims, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, num_actions),
            nn.Softmax(dim=-1),
        )

        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=alpha, betas=(0.9, 0.999)
        )

        # Tips for TF users: You will need a function that collects the probability of action taken
        # actions; i.e. you need something like
        #
            # pi(.|s_t) = tf.constant([[.3,.6,.1], [.4,.4,.2]])
            # a_t = tf.constant([1, 2])
            # pi(a_t|s_t) =  [.6,.2]
        #
        # To implement this, you need a tf.gather_nd operation. You can use implement this by,
        #
            # tf.gather_nd(pi,tf.stack([tf.range(tf.shape(a_t)[0]),a_t],axis=1)),
        # assuming len(pi) == len(a_t) == batch_size

    def __call__(self,s) -> int:
        import torch

        self.model.eval()
        with torch.no_grad():
            s_t = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
            probs = self.model(s_t).squeeze(0).numpy()
        action = np.random.choice(self.num_actions, p=probs)
        return int(action)

    def update(self, s, a, gamma_t, delta):
        """
        s: state S_t
        a: action A_t
        gamma_t: gamma^t
        delta: G-v(S_t,w)
        """
        import torch

        self.model.train()
        s_t = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
        a_t = torch.tensor([a], dtype=torch.int64)

        probs = self.model(s_t)
        log_prob = torch.log(probs.gather(1, a_t.unsqueeze(1)))
        loss = -gamma_t * delta * log_prob

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

class Baseline(object):
    """
    The dumbest baseline; a constant for every state
    """
    def __init__(self,b):
        self.b = b

    def __call__(self,s) -> float:
        return self.b

    def update(self,s,G):
        pass

class VApproximationWithNN(Baseline):
    def __init__(self,
                 state_dims,
                 alpha):
        """
        state_dims: the number of dimensions of state space
        alpha: learning rate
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
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=alpha, betas=(0.9, 0.999)
        )
        self.loss_fn = nn.MSELoss()

    def __call__(self,s) -> float:
        import torch

        self.model.eval()
        with torch.no_grad():
            s_t = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
            value = self.model(s_t).item()
        return value

    def update(self,s,G):
        import torch

        self.model.train()
        s_t = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
        target = torch.tensor([[G]], dtype=torch.float32)
        pred = self.model(s_t)
        loss = self.loss_fn(pred, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


def REINFORCE(
    env, #open-ai environment
    gamma:float,
    num_episodes:int,
    pi:PiApproximationWithNN,
    V:Baseline) -> Iterable[float]:
    """
    implement REINFORCE algorithm with and without baseline.

    input:
        env: target environment; openai gym
        gamma: discount factor
        num_episode: #episodes to iterate
        pi: policy
        V: baseline
    output:
        a list that includes the G_0 for every episodes.
    """
    env.seed(0)
    returns = []

    for episode in range(num_episodes):
        s = env.reset()
        done = False
        states = []
        actions = []
        rewards = [0.0]

        while not done:
            a = pi(s)
            s_next, r, done, _ = env.step(a)
            states.append(s)
            actions.append(a)
            rewards.append(r)
            s = s_next

        G = 0.0
        returns_t = []
        for r in reversed(rewards[1:]):
            G = r + gamma * G
            returns_t.insert(0, G)

        returns.append(returns_t[0])

        for t in range(len(states)):
            s_t = states[t]
            a_t = actions[t]
            G_t = returns_t[t]

            baseline_value = V(s_t)
            delta = G_t - baseline_value
            V.update(s_t, G_t)
            pi.update(s_t, a_t, gamma ** t, delta)

    return returns

