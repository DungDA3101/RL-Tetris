import os
import sys
import time
import site
import argparse

try:
    sys.path.insert(0, site.getusersitepackages())
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)

from obs_wrapper_cnn import make_env
from cnn_extractor import TetrisCNN


# =========================
# Hyperparameters
# =========================
TOTAL_TIMESTEPS = 10_000_000

GAMMA        = 0.99
LR           = 2.5e-4      
BUFFER_SIZE  = 500_000     
LEARNING_STARTS   = 50_000 
BATCH_SIZE        = 256    
TRAIN_FREQ        = 4
GRADIENT_STEPS    = 2     
TARGET_UPDATE_INT = 10_000 

EPS_START        = 1.0
EPS_END          = 0.01    
EXPLORATION_FRAC = 0.15   

SAVE_FREQ       = 500_000
LOG_FREQ        = 50_000
EVAL_FREQ       = 200_000
N_EVAL_EPISODES = 20       

MODEL_NAME        = "tetris_dqn_cnn_10m"
FINAL_MODEL_PATH  = "tetris_final_cnn_10m"

LOG_DIR        = "./logs_cnn"
TB_LOG_DIR     = "./tb_logs_cnn"
CHECKPOINT_DIR = "./checkpoints_cnn"
BEST_MODEL_DIR = "./best_model_cnn"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# Learning rate scheduler
# =========================

def linear_schedule(initial_lr: float):

    def schedule(progress: float) -> float:
        # progress: 1.0 → 0.0 (SB3 convention)
        return initial_lr * (0.1 + 0.9 * progress)
    return schedule


# =========================
# Env factories
# =========================

def make_train_env():
    env = make_env(render_mode=None)
    env = Monitor(env, filename=os.path.join(LOG_DIR, "train_monitor.csv"))
    return env


def make_eval_env():
    env = make_env(render_mode=None)
    env = Monitor(env, filename=os.path.join(LOG_DIR, "eval_monitor.csv"))
    return env


# =========================
# Callback
# =========================

class TrainLogCallback(BaseCallback):
    def __init__(self, log_freq: int = 50_000, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq    = log_freq
        self.t0          = None
        self._ep_rewards: list[float] = []
        self._ep_lengths: list[int]   = []
        self._ep_lines:   list[int]   = []

    def _on_training_start(self) -> None:
        self.t0 = time.perf_counter()

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self._ep_rewards.append(info["episode"]["r"])
                self._ep_lengths.append(info["episode"]["l"])
            if "lines_cleared" in info:
                self._ep_lines.append(info["lines_cleared"])

        if self.num_timesteps % self.log_freq == 0:
            dt  = time.perf_counter() - self.t0
            eps = getattr(self.model, "exploration_rate", None)

            window = 50  # trung bình 50 episodes gần nhất
            mean_r      = sum(self._ep_rewards[-window:]) / max(len(self._ep_rewards[-window:]), 1)
            mean_len    = sum(self._ep_lengths[-window:]) / max(len(self._ep_lengths[-window:]), 1)
            mean_lines  = sum(self._ep_lines[-window:])   / max(len(self._ep_lines[-window:]),   1)
            total_eps   = len(self._ep_rewards)

            print(
                f"Steps: {self.num_timesteps:>10,} | "
                f"eps: {eps:.3f} | "
                f"ep_reward: {mean_r:8.2f} | "
                f"ep_len: {mean_len:7.1f} | "
                f"lines: {mean_lines:.2f} | "
                f"total_eps: {total_eps:,} | "
                f"time: {dt:.1f}s"
            )
            self.t0 = time.perf_counter()

        return True


# =========================
# Model builder
# =========================

def build_model(env) -> DQN:
    policy_kwargs = dict(
        features_extractor_class=TetrisCNN,
        features_extractor_kwargs=dict(features_dim=512),  # tăng lên 512 cho 10M
    )

    return DQN(
        policy="CnnPolicy",
        env=env,
        learning_rate=linear_schedule(LR),  # decay LR theo thời gian
        buffer_size=BUFFER_SIZE,
        learning_starts=LEARNING_STARTS,
        batch_size=BATCH_SIZE,
        gamma=GAMMA,
        train_freq=TRAIN_FREQ,
        gradient_steps=GRADIENT_STEPS,
        target_update_interval=TARGET_UPDATE_INT,
        exploration_initial_eps=EPS_START,
        exploration_final_eps=EPS_END,
        exploration_fraction=EXPLORATION_FRAC,
        optimize_memory_usage=True,
        replay_buffer_kwargs=dict(handle_timeout_termination=False),
        tensorboard_log=TB_LOG_DIR,
        policy_kwargs=policy_kwargs,
        verbose=1,
        device=DEVICE,
    )


# =========================
# Train
# =========================

def train(resume: bool = False) -> None:
    for d in [LOG_DIR, TB_LOG_DIR, CHECKPOINT_DIR, BEST_MODEL_DIR]:
        os.makedirs(d, exist_ok=True)

    train_env = make_train_env()
    eval_env  = make_eval_env()

    print("Obs space   :", train_env.observation_space)
    print("Action space:", train_env.action_space)
    print("Device      :", DEVICE)
    print("Total steps :", f"{TOTAL_TIMESTEPS:,}")
    print("=" * 70)

    resume_path = f"{MODEL_NAME}.zip"

    if resume and os.path.exists(resume_path):
        print(f"Resuming from: {resume_path}")
        model = DQN.load(
            resume_path,
            env=train_env,
            device=DEVICE,
            # load lại replay buffer nếu có để không mất data đã collect
            custom_objects={"learning_rate": linear_schedule(LR)},
        )
    else:
        print("Creating new CNN-DQN model...")
        model = build_model(train_env)

    callbacks = [
        CheckpointCallback(
            save_freq=SAVE_FREQ,
            save_path=CHECKPOINT_DIR,
            name_prefix="tetris_dqn_cnn",
            save_replay_buffer=True,   # với 10M steps, lưu buffer để resume dễ hơn
            save_vecnormalize=False,
        ),
        EvalCallback(
            eval_env,
            best_model_save_path=BEST_MODEL_DIR,
            log_path=LOG_DIR,
            eval_freq=EVAL_FREQ,
            n_eval_episodes=N_EVAL_EPISODES,
            deterministic=True,
            render=False,
            verbose=1,
        ),
        TrainLogCallback(log_freq=LOG_FREQ),
    ]

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callbacks,
        progress_bar=True,
        reset_num_timesteps=not resume,
        tb_log_name=MODEL_NAME,
    )

    model.save(MODEL_NAME)
    model.save(FINAL_MODEL_PATH)

    train_env.close()
    eval_env.close()

    print("=" * 70)
    print("Training done.")
    print(f"Latest model : {MODEL_NAME}.zip")
    print(f"Final model  : {FINAL_MODEL_PATH}.zip")
    print(f"Best model   : {BEST_MODEL_DIR}/")
    print(f"Checkpoints  : {CHECKPOINT_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Resume training from saved model")
    args = parser.parse_args()

    train(resume=args.resume)