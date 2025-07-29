import numpy as np
from algo import ValueFunctionWithApproximation

class ValueFunctionWithTile(ValueFunctionWithApproximation):
    def __init__(self,
                 state_low:np.array,
                 state_high:np.array,
                 num_tilings:int,
                 tile_width:np.array):
        """
        state_low: possible minimum value for each dimension in state
        state_high: possible maximum value for each dimension in state
        num_tilings: # tilings
        tile_width: tile width for each dimension
        """
        self.state_low = np.array(state_low, dtype=float)
        self.state_high = np.array(state_high, dtype=float)
        self.num_tilings = num_tilings
        self.tile_width = np.array(tile_width, dtype=float)

        # number of tiles per dimension
        self.n_tiles = np.ceil((self.state_high - self.state_low) / self.tile_width).astype(int) + 1

        self.tile_offsets = np.array([
            self.state_low - (i / self.num_tilings) * self.tile_width
            for i in range(self.num_tilings)
        ])

        num_tiles_total = int(np.prod(self.n_tiles))
        self.w = np.zeros((self.num_tilings, num_tiles_total))

    def __call__(self,s):
        s = np.array(s, dtype=float)
        indices = []
        for i in range(self.num_tilings):
            coord = np.floor((s - self.tile_offsets[i]) / self.tile_width).astype(int)
            coord = np.clip(coord, 0, self.n_tiles - 1)
            idx = np.ravel_multi_index(coord, self.n_tiles)
            indices.append((i, idx))
        value = sum(self.w[i, idx] for i, idx in indices)
        return value

    def update(self,alpha,G,s_tau):
        s_tau = np.array(s_tau, dtype=float)
        indices = []
        for i in range(self.num_tilings):
            coord = np.floor((s_tau - self.tile_offsets[i]) / self.tile_width).astype(int)
            coord = np.clip(coord, 0, self.n_tiles - 1)
            idx = np.ravel_multi_index(coord, self.n_tiles)
            indices.append((i, idx))

        v_hat = sum(self.w[i, idx] for i, idx in indices)
        delta = alpha * (G - v_hat) / self.num_tilings
        for i, idx in indices:
            self.w[i, idx] += delta
        return None
