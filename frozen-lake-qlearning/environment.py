"""
environment.py
==============
A custom 8x8 Frozen Lake grid-world environment implemented entirely from
first principles (no Gymnasium / OpenAI Gym / Stable Baselines / RLlib).

The environment models an agent that must travel from the Start (S) tile to
the Goal (G) tile while avoiding Holes (H). Frozen (F) tiles are safe to
stand on. Holes and the Goal are terminal.

Actions
-------
0 = Left, 1 = Down, 2 = Right, 3 = Up

State representation
--------------------
States are encoded as single integer indices in [0, n_rows * n_cols).
The index for grid cell (row, col) is:  state = row * n_cols + col.
Helper methods convert between the two representations.

Author: Michael Fosu
Course: DSCD 614 - Reinforcement Learning (University of Ghana)
"""

import numpy as np


class FrozenLakeEnv:
    """An 8x8 Frozen Lake environment with optional slippery (stochastic) ice."""

    # ----- Action encoding ------------------------------------------------
    LEFT, DOWN, RIGHT, UP = 0, 1, 2, 3
    ACTION_NAMES = {0: "Left", 1: "Down", 2: "Right", 3: "Up"}
    ARROWS = {0: "\u2190", 1: "\u2193", 2: "\u2192", 3: "\u2191"}  # ← ↓ → ↑

    # ----- Default standard 8x8 map --------------------------------------
    DEFAULT_MAP = [
        "SFFFFFFF",
        "FFFFFFFF",
        "FFFHFFFF",
        "FFFHFFFF",
        "FFFHFFFF",
        "FHHFFFHF",
        "FHFFHFHF",
        "FFFHFFFG",
    ]

    def __init__(
        self,
        desc=None,
        is_slippery=False,
        slip_prob=2.0 / 3.0,
        reward_goal=1.0,
        reward_hole=0.0,
        reward_step=0.0,
        seed=None,
    ):
        """
        Parameters
        ----------
        desc : list[str] or None
            The grid map. Defaults to the standard 8x8 map.
        is_slippery : bool
            If True, the ice is slippery: the intended action only succeeds
            with probability (1 - slip_prob); otherwise the agent slides to
            one of the two perpendicular directions (classic gym behaviour
            when slip_prob = 2/3, giving 1/3 chance for each of the three
            non-backward outcomes).
        slip_prob : float
            Total probability of slipping to a perpendicular direction.
        reward_goal, reward_hole, reward_step : float
            Reward returned on reaching the goal, falling in a hole, or taking
            an ordinary step. Defaults match the standard sparse formulation
            (+1 at the goal, 0 elsewhere). The hole/step penalties are exposed
            for optional reward shaping but are off by default.
        seed : int or None
            Seed for the internal RNG used by the slippery dynamics.
        """
        self.desc = np.array([list(row) for row in (desc or self.DEFAULT_MAP)])
        self.n_rows, self.n_cols = self.desc.shape
        self.n_states = self.n_rows * self.n_cols
        self.n_actions = 4

        self.is_slippery = is_slippery
        self.slip_prob = slip_prob
        self.reward_goal = reward_goal
        self.reward_hole = reward_hole
        self.reward_step = reward_step

        self.rng = np.random.default_rng(seed)

        # Locate the start tile.
        start_cells = np.argwhere(self.desc == "S")
        if len(start_cells) == 0:
            raise ValueError("Map must contain a start tile 'S'.")
        sr, sc = start_cells[0]
        self.start_state = self.to_state(sr, sc)

        self.state = self.start_state
        self.done = False

    # ----- Coordinate helpers --------------------------------------------
    def to_state(self, row, col):
        """Convert (row, col) grid coordinates to a single integer state index."""
        return int(row) * self.n_cols + int(col)

    def to_rowcol(self, state):
        """Convert a single integer state index to (row, col) coordinates."""
        return divmod(int(state), self.n_cols)

    def tile_at(self, state):
        """Return the map character ('S', 'F', 'H', 'G') for a given state."""
        r, c = self.to_rowcol(state)
        return self.desc[r, c]

    # ----- Core API -------------------------------------------------------
    def reset(self):
        """Reset the agent to the start state and return that state."""
        self.state = self.start_state
        self.done = False
        return self.state

    def _move(self, row, col, action):
        """Apply a deterministic move, clamping at the grid boundaries."""
        if action == self.LEFT:
            col = max(col - 1, 0)
        elif action == self.DOWN:
            row = min(row + 1, self.n_rows - 1)
        elif action == self.RIGHT:
            col = min(col + 1, self.n_cols - 1)
        elif action == self.UP:
            row = max(row - 1, 0)
        else:
            raise ValueError(f"Invalid action {action}; must be in 0..3.")
        return row, col

    def _apply_slip(self, action):
        """Return the realised action after (optionally) slipping on the ice."""
        if not self.is_slippery:
            return action
        # Perpendicular directions to the intended one.
        if action in (self.LEFT, self.RIGHT):
            perpendicular = [self.UP, self.DOWN]
        else:
            perpendicular = [self.LEFT, self.RIGHT]
        outcomes = [action] + perpendicular
        probs = [1.0 - self.slip_prob, self.slip_prob / 2.0, self.slip_prob / 2.0]
        return int(self.rng.choice(outcomes, p=probs))

    def step(self, action):
        """
        Take one step in the environment.

        Returns
        -------
        next_state : int
        reward : float
        done : bool
        info : dict
        """
        if self.done:
            raise RuntimeError(
                "step() called on a terminated episode. Call reset() first."
            )

        realised_action = self._apply_slip(action)
        row, col = self.to_rowcol(self.state)
        row, col = self._move(row, col, realised_action)
        self.state = self.to_state(row, col)

        tile = self.desc[row, col]
        if tile == "H":
            reward, self.done = self.reward_hole, True
        elif tile == "G":
            reward, self.done = self.reward_goal, True
        else:  # 'F' or 'S'
            reward, self.done = self.reward_step, False

        info = {"realised_action": realised_action, "tile": tile}
        return self.state, reward, self.done, info

    def render(self, mode="human"):
        """
        Render the grid as text, marking the agent's current cell with [ ].
        Returns the rendered string (and prints it when mode='human').
        """
        agent_r, agent_c = self.to_rowcol(self.state)
        lines = []
        for r in range(self.n_rows):
            row_str = ""
            for c in range(self.n_cols):
                ch = self.desc[r, c]
                row_str += f"[{ch}]" if (r == agent_r and c == agent_c) else f" {ch} "
            lines.append(row_str)
        text = "\n".join(lines)
        if mode == "human":
            print(text)
        return text

    def get_state(self):
        """Return the agent's current integer state."""
        return self.state

    def is_terminal(self, state=None):
        """Return True if the given state (or current state) is terminal."""
        if state is None:
            state = self.state
        return self.tile_at(state) in ("H", "G")


if __name__ == "__main__":
    # Tiny smoke test of the environment dynamics.
    env = FrozenLakeEnv(seed=0)
    print(f"States: {env.n_states}, Actions: {env.n_actions}, "
          f"Start: {env.start_state}\n")
    s = env.reset()
    env.render()
    print("\nWalking RIGHT then DOWN a few times:")
    for a in [env.RIGHT, env.RIGHT, env.DOWN, env.DOWN]:
        s, r, done, info = env.step(a)
        print(f"  action={env.ACTION_NAMES[a]:5s} -> state={s:2d} "
              f"reward={r} done={done} tile={info['tile']}")
        if done:
            break
