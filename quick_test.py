from car_env import TopDownCarEnv
import numpy as np
import time

env = TopDownCarEnv(render_mode="human")
obs, info = env.reset()

for _ in range(2000):
    # small oscillating steer so you see motion
    steer = np.array([0.4], dtype=np.float32)
    obs, reward, terminated, truncated, info = env.step(steer)

    if terminated or truncated:
        obs, info = env.reset()

    time.sleep(1/60)

env.close()
