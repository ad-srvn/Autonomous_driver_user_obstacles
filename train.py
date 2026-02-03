# train.py
import os

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from car_env import TopDownCarEnv


def make_env():
    # render_mode=None for fast training
    env = TopDownCarEnv(
        render_mode=None,
        max_steps=2000,
        spawn_obstacles=True,
        obstacle_spawn_interval=1.5,  # a bit easier at first
    )
    return Monitor(env)


def main():
    log_dir = "runs_car"
    os.makedirs(log_dir, exist_ok=True)

    vec_env = DummyVecEnv([make_env])

    # Normalization is important because obs scales differ (speed, cos/sin, distances, lidar)
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        tensorboard_log=log_dir,
    )

    total_timesteps = 700_000  # lidar-based avoidance usually starts showing by ~200k-600k
    model.learn(total_timesteps=total_timesteps)

    model.save(os.path.join(log_dir, "ppo_topdown_car_lidar"))
    vec_env.save(os.path.join(log_dir, "vecnormalize_lidar.pkl"))


if __name__ == "__main__":
    main()
