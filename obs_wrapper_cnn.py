import os
import sys
import site

try:
    sys.path.insert(0, site.getusersitepackages())
except Exception:
    pass

import numpy as np
import gymnasium as gym
from tetris_gymnasium.envs import Tetris


BOARD_H = 20
BOARD_W = 10
PAD = 4


class CNNObsWrapper(gym.ObservationWrapper):
    """
    Trả observation dạng ảnh (C, H, W) cho CNN.

    Channels:
    - channel 0: settled board (ô đã khóa)
    - channel 1: active tetromino mask
    """

    def __init__(self, env):
        super().__init__(env)

        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(2, BOARD_H, BOARD_W),
            dtype=np.float32,
        )

    def observation(self, obs):
        board = self._crop(obs["board"]).astype(np.float32)
        active = self._crop(obs["active_tetromino_mask"]).astype(np.float32)

        # settled board: chỉ lấy block đã khóa, bỏ active piece khỏi board
        settled = (board > 0).astype(np.float32)
        active = (active > 0).astype(np.float32)

        # nếu board đã bao gồm active piece thì loại active ra khỏi settled
        settled = np.clip(settled - active, 0.0, 1.0)

        stacked = np.stack([settled, active], axis=0)  # (2, H, W)
        return stacked

    def _crop(self, arr):
        try:
            return arr[PAD:PAD + BOARD_H, PAD:PAD + BOARD_W]
        except Exception:
            return arr


class RewardWrapper(gym.Wrapper):
    """
    Reward shaping scale nhỏ hơn để tránh 'die fast'.
    """

    def __init__(self, env):
        super().__init__(env)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)

        board = self._get_playfield_board()
        lines = int(info.get("lines_cleared", 0))

        holes = self._count_holes(board)
        heights = self._column_heights(board)
        aggregate_height = float(np.sum(heights))
        bumpiness = float(np.sum(np.abs(np.diff(heights)))) if len(heights) > 1 else 0.0
        max_height = float(np.max(heights)) if len(heights) > 0 else 0.0

        shaped = 0.0

        # sống sót
        shaped += 0.1

        # thưởng clear line
        if lines == 1:
            shaped += 5.0
        elif lines == 2:
            shaped += 15.0
        elif lines == 3:
            shaped += 40.0
        elif lines >= 4:
            shaped += 120.0

        # penalty board quality
        shaped -= holes * 1.0
        shaped -= aggregate_height * 0.05
        shaped -= bumpiness * 0.10

        # penalty khi gần nóc
        danger_zone = BOARD_H - 4
        if max_height > danger_zone:
            shaped -= (max_height - danger_zone) * 1.5

        if terminated:
            shaped -= 50.0

        info["lines_cleared"] = lines
        info["holes"] = holes
        info["aggregate_height"] = aggregate_height
        info["bumpiness"] = bumpiness
        info["max_height"] = max_height
        info["shaped_reward"] = shaped

        return obs, shaped, terminated, truncated, info

    def _get_playfield_board(self):
        raw_board = self.unwrapped.board
        try:
            board = raw_board[PAD:PAD + BOARD_H, PAD:PAD + BOARD_W]
        except Exception:
            board = raw_board
        return board

    def _count_holes(self, board):
        holes = 0
        for c in range(board.shape[1]):
            col = board[:, c]
            filled = np.where(col > 0)[0]
            if len(filled) > 0:
                first_filled = filled[0]
                holes += int(np.sum(col[first_filled:] == 0))
        return holes

    def _column_heights(self, board):
        h, w = board.shape
        heights = np.zeros(w, dtype=np.int32)

        for c in range(w):
            col = board[:, c]
            filled = np.where(col > 0)[0]
            if len(filled) > 0:
                heights[c] = h - filled[0]
            else:
                heights[c] = 0

        return heights


def make_env(render_mode=None):
    env = Tetris(render_mode=render_mode)
    env = RewardWrapper(env)
    env = CNNObsWrapper(env)
    return env
