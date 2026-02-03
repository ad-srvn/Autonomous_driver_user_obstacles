# 🧠 RL-Based Top-Down Autonomous Car (2D)

A **steer-only**, **top-down 2D autonomous driving simulator** built with  
**Gymnasium + Stable-Baselines3 + Pygame**.

The agent drives forward at a constant speed and learns to:
- avoid dynamic obstacles
- stay within road boundaries
- respect a lane-marker rule (penalty after 3 seconds)
- maximize forward progress along the road

---

## 🎮 Environment Features
- Continuous steering control (no throttle, brake, or reverse)
- Scrolling road (camera follows the car)
- LIDAR-style perception rays
- Dynamic obstacles that despawn after 10 seconds
- User-placed obstacles in human (render) mode
- Reward shaping for safe and efficient navigation

---

## 🧱 Project Structure
```
topdown_rl_car/
├── car_env.py        # Gymnasium environment (steer-only)
├── train.py          # PPO training script
├── eval.py           # Visual evaluation of trained agent
├── quick_test.py     # Environment sanity test (no RL)
├── README.md
└── .gitignore
```

---

## 🛠️ Installation

### Create and activate environment
```bash
conda create -n autonomy_sandbox python=3.10
conda activate autonomy_sandbox
```

### Install dependencies
```bash
pip install gymnasium stable-baselines3 pygame numpy tensorboard
```

### macOS OpenMP fix (required)
```bash
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

---

## 🧪 Test the Environment (no RL)
```bash
python quick_test.py
```

Expected:
- Car moves forward continuously
- Road scrolls
- Obstacles spawn and fade out
- LIDAR rays are visible

---

## 🏋️ Train the Agent
```bash
python train.py
```

Monitor training with TensorBoard:
```bash
tensorboard --logdir runs_car
```

Open in browser:
```
http://localhost:6006
```

---

## 🚗 Evaluate the Trained Agent
```bash
python eval.py
```

A Pygame window will open showing the trained policy driving and avoiding obstacles.

---

## 📌 Notes
- Any change to the observation or action space requires retraining
- Trained models and TensorBoard logs are intentionally excluded from GitHub
- The environment is compatible with PPO and other continuous-control algorithms

---

## 📄 License
MIT License
