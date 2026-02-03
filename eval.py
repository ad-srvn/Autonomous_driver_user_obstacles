# eval.py
import os
import time

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from car_env import TopDownCarEnv


def main():
    log_dir = "runs_car"
    model_path = os.path.join(log_dir, "ppo_topdown_car_lidar.zip")
    vn_path = os.path.join(log_dir, "vecnormalize_lidar.pkl")

    # human rendering for evaluation
    env = TopDownCarEnv(
        render_mode="human",
        max_steps=2000,
        spawn_obstacles=True,
        obstacle_spawn_interval=1.5,
    )

    vec_env = DummyVecEnv([lambda: env])
    vec_env = VecNormalize.load(vn_path, vec_env)
    vec_env.training = False
    vec_env.norm_reward = False

    model = PPO.load(model_path, env=vec_env)

    obs = vec_env.reset()
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = vec_env.step(action)
        if done[0]:
            obs = vec_env.reset()
        time.sleep(1.0 / 60.0)


if __name__ == "__main__":
    main()
