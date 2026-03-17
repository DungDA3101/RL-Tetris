import os
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import sys
import site
import time
import cv2

try:
    sys.path.insert(0, site.getusersitepackages())
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stable_baselines3 import DQN
from obs_wrapper_cnn import make_env


MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else "best_model_cnn/best_model.zip"
N_EPISODES = 10
SLEEP_TIME = 0.03
DETERMINISTIC = True
DEVICE = "auto"


def choose_device():
    if DEVICE in ("cpu", "cuda"):
        return DEVICE
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def is_window_closed(env):
    try:
        window_name = env.unwrapped.window_name
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except Exception:
        return False


def safe_render(env):
    try:
        env.render()
    except Exception:
        pass


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    device = choose_device()
    env = make_env(render_mode="human")
    model = DQN.load(MODEL_PATH, env=env, device=device)

    print(f"Loaded model: {MODEL_PATH}")
    print(f"Device: {device}")
    print("Nhấn Q, ESC, hoặc đóng cửa sổ để thoát.\n")

    try:
        for ep in range(1, N_EPISODES + 1):
            obs, info = env.reset()
            terminated = False
            truncated = False
            total_reward = 0.0
            steps = 0

            safe_render(env)
            cv2.waitKey(1)

            while not (terminated or truncated):
                if is_window_closed(env):
                    print("\nWindow đã bị đóng.")
                    return

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    print("\nĐã thoát.")
                    return

                action, _ = model.predict(obs, deterministic=DETERMINISTIC)
                obs, reward, terminated, truncated, info = env.step(action)

                total_reward += float(reward)
                steps += 1

                safe_render(env)
                cv2.waitKey(1)

                if SLEEP_TIME > 0:
                    time.sleep(SLEEP_TIME)

            lines = info.get("lines_cleared", 0)
            print(
                f"Episode {ep:3d} | "
                f"Score: {total_reward:10.2f} | "
                f"Steps: {steps:6d} | "
                f"Lines: {lines}"
            )

            safe_render(env)
            cv2.waitKey(1)
            time.sleep(1.0)

    except KeyboardInterrupt:
        print("\nĐã dừng bởi người dùng.")

    finally:
        env.close()
        cv2.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    main()
