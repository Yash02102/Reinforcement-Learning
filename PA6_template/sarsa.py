import numpy as np

class StateActionFeatureVectorWithTile():
    def __init__(self,
                 state_low:np.array,
                 state_high:np.array,
                 num_actions:int,
                 num_tilings:int,
                 tile_width:np.array):
        """
        state_low: possible minimum value for each dimension in state
        state_high: possible maimum value for each dimension in state
        num_actions: the number of possible actions
        num_tilings: # tilings
        tile_width: tile width for each dimension
        """
        self.state_low = np.array(state_low, dtype=float)
        self.state_high = np.array(state_high, dtype=float)
        self.num_actions = num_actions
        self.num_tilings = num_tilings
        self.tile_width = np.array(tile_width, dtype=float)

        # number of tiles in each dimension
        self.n_tiles = np.ceil((self.state_high - self.state_low) / self.tile_width).astype(int) + 1

        # offsets for each tiling so that all tilings cover the space evenly
        self.tile_offsets = np.array([
            self.state_low - (i / self.num_tilings) * self.tile_width
            for i in range(self.num_tilings)
        ])

        self.tiles_per_tiling = int(np.prod(self.n_tiles))

    def feature_vector_len(self) -> int:
        """
        return dimension of feature_vector: d = num_actions * num_tilings * num_tiles
        """
        return self.num_actions * self.num_tilings * self.tiles_per_tiling

    def __call__(self, s, done, a) -> np.array:
        """
        implement function x: S+ x A -> [0,1]^d
        if done is True, then return 0^d
        """
        d = self.feature_vector_len()
        feature = np.zeros(d)
        if done:
            return feature

        s = np.array(s, dtype=float)
        base_index = a * self.num_tilings * self.tiles_per_tiling
        for i in range(self.num_tilings):
            coord = np.floor((s - self.tile_offsets[i]) / self.tile_width).astype(int)
            coord = np.clip(coord, 0, self.n_tiles - 1)
            idx = np.ravel_multi_index(coord, self.n_tiles)
            feature[base_index + i * self.tiles_per_tiling + idx] = 1.0
        return feature

def SarsaLambda(
    env, # openai gym environment
    gamma:float, # discount factor
    lam:float, # decay rate
    alpha:float, # step size
    X:StateActionFeatureVectorWithTile,
    num_episode:int,
) -> np.array:
    """
    Implement True online Sarsa(\lambda)
    """

    def epsilon_greedy_policy(s,done,w,epsilon=.0):
        nA = env.action_space.n
        Q = [np.dot(w, X(s,done,a)) for a in range(nA)]

        if np.random.rand() < epsilon:
            return np.random.randint(nA)
        else:
            return np.argmax(Q)

    w = np.zeros((X.feature_vector_len()))
    alpha_scaled = alpha / X.num_tilings

    for _ in range(num_episode):
        s = env.reset()
        done = False
        a = epsilon_greedy_policy(s, done, w, epsilon=0.1)
        z = np.zeros_like(w)
        q_old = 0.0

        while True:
            s_next, r, done, _ = env.step(a)
            a_next = epsilon_greedy_policy(s_next, done, w, epsilon=0.1)

            x = X(s, False, a)
            q = np.dot(w, x)

            if done:
                q_next = 0.0
            else:
                x_next = X(s_next, done, a_next)
                q_next = np.dot(w, x_next)

            delta = r + gamma * q_next - q

            z = gamma * lam * z + (1 - alpha_scaled * gamma * lam * np.dot(z, x)) * x
            w += alpha_scaled * (delta + q - q_old) * z - alpha_scaled * (q - q_old) * x

            if done:
                break

            q_old = q_next
            s = s_next
            a = a_next

    return w
