# car_env.py  (FINAL: steer-only, no forward/reverse controls, no speed in obs)
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pygame
import gymnasium as gym
from gymnasium import spaces


# =========================
# World / simulation constants
# =========================
WIDTH, HEIGHT = 900, 700
FPS = 60
DT = 1.0 / FPS

ROAD_LEFT = 200
ROAD_RIGHT = 700
ROAD_WIDTH = ROAD_RIGHT - ROAD_LEFT
LANE_CENTER_X = (ROAD_LEFT + ROAD_RIGHT) / 2

# Keep car at this screen y; road scrolls around it
CAR_SCREEN_Y = int(HEIGHT * 0.75)

# Obstacles despawn after this many seconds
OBSTACLE_LIFETIME = 10.0

# =========================
# Car motion: STEER ONLY
# =========================
FORWARD_SPEED_PX_S = 260.0     # constant forward speed (px/s)
MAX_STEER_RATE = 2.5           # rad/s

# =========================
# Lane marker rule
# =========================
MARKER_HALF_WIDTH = 6.0
MARKER_GRACE_TIME = 3.0
LANE_VIOL_PEN_PER_STEP = 0.05

# =========================
# Lidar (perception)
# =========================
N_RAYS = 11
RAY_SPREAD_DEG = 120.0
RAY_MAX_DIST = 260.0

# =========================
# Reward tuning
# =========================
PROGRESS_SCALE = 0.02
STEP_PENALTY = 0.001
CRASH_PENALTY = 100.0

# Avoidance shaping
EDGE_HUG_THRESH = 50.0
EDGE_HUG_PEN_MAX = 0.01

FRONT_TOO_CLOSE = 0.20
FRONT_TOO_CLOSE_PEN_MAX = 0.01

DIR_HINT_COEF = 0.002

# =========================
# Visuals
# =========================
BG_COLOR = (18, 18, 22)
ROAD_COLOR = (35, 35, 40)
LINE_COLOR = (220, 220, 220)
CAR_COLOR = (30, 200, 120)
OBST_COLOR = (240, 80, 80)
TEXT_COLOR = (230, 230, 230)
LIDAR_COLOR = (120, 160, 255)


@dataclass
class Obstacle:
    x: float
    y: float
    spawn_time: float
    w: int = 38
    h: int = 38

    def world_rect(self) -> pygame.Rect:
        r = pygame.Rect(0, 0, self.w, self.h)
        r.center = (self.x, self.y)
        return r


class Car:
    def __init__(self, x: float, y_world: float):
        self.x = x
        self.y = y_world
        self.heading = -math.pi / 2  # facing "up" so forward reduces y
        self.length = 44
        self.width = 24

    def reset(self, x: float, y_world: float):
        self.x = x
        self.y = y_world
        self.heading = -math.pi / 2

    def step(self, steer: float, dt: float):
        steer = float(np.clip(steer, -1.0, 1.0))
        self.heading += steer * MAX_STEER_RATE * dt

        vx = math.cos(self.heading) * FORWARD_SPEED_PX_S
        vy = math.sin(self.heading) * FORWARD_SPEED_PX_S
        self.x += vx * dt
        self.y += vy * dt

    def get_corners_world(self):
        cx, cy = self.x, self.y
        L, W = self.length, self.width
        local = [(+L / 2, +W / 2), (+L / 2, -W / 2), (-L / 2, -W / 2), (-L / 2, +W / 2)]
        c = math.cos(self.heading)
        s = math.sin(self.heading)
        pts = []
        for lx, ly in local:
            px = cx + lx * c - ly * s
            py = cy + lx * s + ly * c
            pts.append((px, py))
        return pts

    def get_aabb_world(self) -> pygame.Rect:
        pts = self.get_corners_world()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return pygame.Rect(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    def draw(self, screen: pygame.Surface, camera_y: float):
        center = (self.x, self.y - camera_y)
        surf = pygame.Surface((self.length, self.width), pygame.SRCALPHA)
        surf.fill(CAR_COLOR)
        rotated = pygame.transform.rotate(surf, -math.degrees(self.heading))
        rect = rotated.get_rect(center=center)
        screen.blit(rotated, rect.topleft)

        tip_x = center[0] + math.cos(self.heading) * (self.length * 0.6)
        tip_y = center[1] + math.sin(self.heading) * (self.length * 0.6)
        pygame.draw.line(screen, (10, 10, 10), center, (tip_x, tip_y), 3)


class TopDownCarEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": FPS}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        max_steps: int = 2000,
        spawn_obstacles: bool = True,
        obstacle_spawn_interval: float = 1.5,
        obstacle_spawn_ahead_range: Tuple[float, float] = (450.0, 850.0),
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps

        self.spawn_obstacles = spawn_obstacles
        self.obstacle_spawn_interval = obstacle_spawn_interval
        self.obstacle_spawn_ahead_range = obstacle_spawn_ahead_range

        self.rng = np.random.default_rng(seed)

        # Action: steer only
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([+1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Observation:
        # base(7): x_norm, cos(h), sin(h), dist_left_norm, dist_right_norm, in_marker, over_t_norm
        # + lidar(N_RAYS) ∈ [0,1]
        obs_dim = 7 + N_RAYS
        self.observation_space = spaces.Box(
            low=-np.ones((obs_dim,), dtype=np.float32),
            high=np.ones((obs_dim,), dtype=np.float32),
            dtype=np.float32,
        )

        self.car = Car(LANE_CENTER_X, 0.0)
        self.obstacles: List[Obstacle] = []

        self.step_count = 0
        self.sim_time = 0.0
        self.camera_y = 0.0

        self.over_marker_time = 0.0
        self._last_collision = False

        self._pygame_inited = False
        self.screen = None
        self.clock = None
        self.font = None

        self._next_spawn_t = 0.0

    # -------- helpers --------
    def _update_camera(self):
        self.camera_y = self.car.y - CAR_SCREEN_Y

    def _screen_to_world(self, sx: float, sy: float):
        return sx, sy + self.camera_y

    def _world_to_screen(self, wx: float, wy: float):
        return wx, wy - self.camera_y

    def _cleanup_obstacles(self):
        self.obstacles = [o for o in self.obstacles if (self.sim_time - o.spawn_time) <= OBSTACLE_LIFETIME]

    def _spawn_obstacle_ahead(self):
        ahead = float(self.rng.uniform(*self.obstacle_spawn_ahead_range))
        y = self.car.y - ahead

        margin = 28
        if self.rng.random() < 0.65:
            x = float(self.rng.normal(LANE_CENTER_X, 70.0))
            x = float(np.clip(x, ROAD_LEFT + margin, ROAD_RIGHT - margin))
        else:
            x = float(self.rng.uniform(ROAD_LEFT + margin, ROAD_RIGHT - margin))

        if abs(x - LANE_CENTER_X) < (MARKER_HALF_WIDTH + 12) and self.rng.random() < 0.7:
            x += 25.0 if x < LANE_CENTER_X else -25.0
            x = float(np.clip(x, ROAD_LEFT + margin, ROAD_RIGHT - margin))

        self.obstacles.append(Obstacle(x=x, y=y, spawn_time=self.sim_time))

    def _check_collision(self) -> bool:
        car_aabb = self.car.get_aabb_world()
        if car_aabb.left < ROAD_LEFT or car_aabb.right > ROAD_RIGHT:
            return True
        for obs in self.obstacles:
            if car_aabb.colliderect(obs.world_rect()):
                return True
        return False

    def _in_lane_marker_band(self) -> bool:
        car_aabb = self.car.get_aabb_world()
        left_band = LANE_CENTER_X - MARKER_HALF_WIDTH
        right_band = LANE_CENTER_X + MARKER_HALF_WIDTH
        return (car_aabb.left <= right_band) and (car_aabb.right >= left_band)

    # -------- lidar --------
    def _ray_segment_intersect(self, p, r, q, s) -> Optional[float]:
        px, py = p
        rx, ry = r
        qx, qy = q
        sx, sy = s

        denom = rx * sy - ry * sx
        if abs(denom) < 1e-9:
            return None

        q_p_x = qx - px
        q_p_y = qy - py

        t = (q_p_x * sy - q_p_y * sx) / denom
        u = (q_p_x * ry - q_p_y * rx) / denom

        if t >= 0.0 and 0.0 <= u <= 1.0:
            return float(t)
        return None

    def _rect_edges(self, rect: pygame.Rect):
        x1, y1 = rect.left, rect.top
        x2, y2 = rect.right, rect.bottom
        return [
            ((x1, y1), (x2 - x1, 0.0)),
            ((x2, y1), (0.0, y2 - y1)),
            ((x2, y2), (x1 - x2, 0.0)),
            ((x1, y2), (0.0, y1 - y2)),
        ]

    def _lidar(self) -> np.ndarray:
        origin = (self.car.x, self.car.y)
        obstacle_rects = [o.world_rect() for o in self.obstacles]

        y_min = self.car.y - 2000.0
        y_max = self.car.y + 2000.0
        road_segments = [
            ((ROAD_LEFT, y_min), (0.0, y_max - y_min)),
            ((ROAD_RIGHT, y_min), (0.0, y_max - y_min)),
        ]

        spread = math.radians(RAY_SPREAD_DEG)
        angles = np.linspace(-spread / 2, spread / 2, N_RAYS)

        out = np.ones((N_RAYS,), dtype=np.float32)

        for i, a in enumerate(angles):
            ang = self.car.heading + float(a)
            dx = math.cos(ang)
            dy = math.sin(ang)
            r = (dx, dy)

            best_t = None

            for (q, s) in road_segments:
                t = self._ray_segment_intersect(origin, r, q, s)
                if t is not None and t <= RAY_MAX_DIST:
                    best_t = t if best_t is None else min(best_t, t)

            for rect in obstacle_rects:
                for (q, s) in self._rect_edges(rect):
                    t = self._ray_segment_intersect(origin, r, q, s)
                    if t is not None and t <= RAY_MAX_DIST:
                        best_t = t if best_t is None else min(best_t, t)

            out[i] = 1.0 if best_t is None else float(best_t / RAY_MAX_DIST)

        return out

    # -------- obs --------
    def _get_obs(self) -> np.ndarray:
        x_centered = (self.car.x - LANE_CENTER_X) / (ROAD_WIDTH / 2)
        x_norm = float(np.clip(x_centered, -1.0, 1.0))

        ch = math.cos(self.car.heading)
        sh = math.sin(self.car.heading)

        dist_left = self.car.x - ROAD_LEFT
        dist_right = ROAD_RIGHT - self.car.x
        dist_left_norm = float(np.clip(dist_left / (ROAD_WIDTH / 2), 0.0, 1.0))
        dist_right_norm = float(np.clip(dist_right / (ROAD_WIDTH / 2), 0.0, 1.0))

        in_marker = 1.0 if self._in_lane_marker_band() else 0.0
        over_t_norm = float(np.clip(self.over_marker_time / MARKER_GRACE_TIME, 0.0, 1.0))

        base = np.array(
            [x_norm, ch, sh, dist_left_norm, dist_right_norm, in_marker, over_t_norm],
            dtype=np.float32,
        )
        lidar = self._lidar()
        return np.concatenate([base, lidar], axis=0).astype(np.float32)

    # -------- Gym API --------
    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.step_count = 0
        self.sim_time = 0.0
        self.over_marker_time = 0.0

        self.car.reset(LANE_CENTER_X, 0.0)
        self.obstacles.clear()
        self._update_camera()

        self._last_collision = False
        self._next_spawn_t = self.obstacle_spawn_interval

        if self.spawn_obstacles:
            for _ in range(2):
                self._spawn_obstacle_ahead()

        obs = self._get_obs()
        info = {"crash": False, "over_marker_time": self.over_marker_time}
        if self.render_mode == "human":
            self.render()
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        steer = float(action[0])

        prev_y = self.car.y

        # physics update
        self.car.step(steer, DT)
        self.step_count += 1
        self.sim_time += DT
        self._update_camera()

        # obstacles
        self._cleanup_obstacles()
        if self.spawn_obstacles and self.sim_time >= self._next_spawn_t:
            self._spawn_obstacle_ahead()
            self._next_spawn_t += self.obstacle_spawn_interval

        # lane marker timer
        in_marker = self._in_lane_marker_band()
        if in_marker:
            self.over_marker_time += DT
        else:
            self.over_marker_time = 0.0

        # collision
        crashed = self._check_collision()
        self._last_collision = crashed

        # observation
        obs = self._get_obs()

        # reward: progress in -y
        progress = (prev_y - self.car.y)
        reward = PROGRESS_SCALE * progress
        reward -= STEP_PENALTY

        # lane violation penalty after grace
        if self.over_marker_time > MARKER_GRACE_TIME:
            reward -= LANE_VIOL_PEN_PER_STEP

        # lidar shaping: close penalty + directional steering hint
        lidar = obs[7:]
        mid = len(lidar) // 2
        front = float(lidar[mid])
        front_left = float(lidar[mid - 2]) if (mid - 2) >= 0 else front
        front_right = float(lidar[mid + 2]) if (mid + 2) < len(lidar) else front

        if front < FRONT_TOO_CLOSE:
            reward -= FRONT_TOO_CLOSE_PEN_MAX * (FRONT_TOO_CLOSE - front) / FRONT_TOO_CLOSE

        openness_bias = (front_right - front_left)  # + => right more open
        reward += DIR_HINT_COEF * openness_bias * steer

        # edge hugging penalty
        dist_left = self.car.x - ROAD_LEFT
        dist_right = ROAD_RIGHT - self.car.x
        min_dist = min(dist_left, dist_right)
        if min_dist < EDGE_HUG_THRESH:
            reward -= EDGE_HUG_PEN_MAX * (EDGE_HUG_THRESH - min_dist) / EDGE_HUG_THRESH

        terminated = False
        truncated = False

        if crashed:
            reward -= CRASH_PENALTY
            terminated = True

        if self.step_count >= self.max_steps:
            truncated = True

        info = {
            "crash": crashed,
            "progress": float(progress),
            "in_marker": bool(in_marker),
            "over_marker_time": float(self.over_marker_time),
            "sim_time": float(self.sim_time),
            "front_lidar": float(front),
            "front_left_lidar": float(front_left),
            "front_right_lidar": float(front_right),
            "min_edge_dist": float(min_dist),
        }

        if self.render_mode == "human":
            self.render()

        return obs, float(reward), terminated, truncated, info

    # -------- rendering --------
    def _ensure_pygame(self):
        if self._pygame_inited:
            return
        pygame.init()
        pygame.display.set_caption("TopDownCarEnv (Steer-Only, Final)")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Menlo", 16)
        self._pygame_inited = True

    def _draw_road(self):
        road_rect = pygame.Rect(ROAD_LEFT, 0, ROAD_WIDTH, HEIGHT)
        pygame.draw.rect(self.screen, ROAD_COLOR, road_rect, border_radius=8)
        pygame.draw.rect(self.screen, LINE_COLOR, road_rect, width=4, border_radius=8)

        dash_len = 18
        gap = 14
        period = dash_len + gap

        view_top_world = self.camera_y
        start_world = math.floor(view_top_world / period) * period

        x = int(LANE_CENTER_X)
        world_y = start_world
        while True:
            y1 = world_y - self.camera_y
            y2 = (world_y + dash_len) - self.camera_y
            if y1 > HEIGHT:
                break
            if y2 >= 0:
                pygame.draw.line(self.screen, (210, 210, 210), (x, y1), (x, y2), 3)
            world_y += period

    def _draw_obstacles(self):
        for obs in self.obstacles:
            age = self.sim_time - obs.spawn_time
            alpha = max(0, min(255, int(255 * (1 - age / OBSTACLE_LIFETIME))))

            sx, sy = self._world_to_screen(obs.x, obs.y)
            if -120 <= sy <= HEIGHT + 120:
                surf = pygame.Surface((obs.w, obs.h), pygame.SRCALPHA)
                surf.fill((*OBST_COLOR, alpha))
                r = surf.get_rect(center=(sx, sy))
                self.screen.blit(surf, r.topleft)

    def _draw_lidar(self):
        origin = (self.car.x, self.car.y)
        spread = math.radians(RAY_SPREAD_DEG)
        angles = np.linspace(-spread / 2, spread / 2, N_RAYS)
        lidar = self._lidar()

        for i, a in enumerate(angles):
            ang = self.car.heading + float(a)
            dx = math.cos(ang)
            dy = math.sin(ang)
            dist = float(lidar[i] * RAY_MAX_DIST)
            end = (origin[0] + dx * dist, origin[1] + dy * dist)

            ox, oy = self._world_to_screen(origin[0], origin[1])
            ex, ey = self._world_to_screen(end[0], end[1])
            pygame.draw.line(self.screen, LIDAR_COLOR, (ox, oy), (ex, ey), 1)

    def _draw_hud(self):
        lidar = self._get_obs()[7:]
        mid = len(lidar) // 2
        fl = float(lidar[mid - 2]) if (mid - 2) >= 0 else float(lidar[mid])
        fr = float(lidar[mid + 2]) if (mid + 2) < len(lidar) else float(lidar[mid])

        lines = [
            "Steer-only env: constant forward speed (no throttle/brake/reverse)",
            f"v={FORWARD_SPEED_PX_S:6.1f}px/s   crash={self._last_collision}   obstacles={len(self.obstacles)}",
            f"over_marker_time={self.over_marker_time:5.2f}s (penalty after {MARKER_GRACE_TIME:.1f}s)",
            f"lidar front={float(lidar[mid]):.3f}  L={fl:.3f}  R={fr:.3f}   (0 close, 1 far)",
            "Mouse (human mode): L-click add obstacle, R-click remove nearest",
        ]
        y = 10
        for t in lines:
            surf = self.font.render(t, True, TEXT_COLOR)
            self.screen.blit(surf, (10, y))
            y += 18

    def render(self):
        if self.render_mode is None:
            return None

        self._ensure_pygame()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                raise SystemExit

            if event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = pygame.mouse.get_pos()
                if event.button == 1 and (ROAD_LEFT <= mx <= ROAD_RIGHT):
                    wx, wy = self._screen_to_world(mx, my)
                    self.obstacles.append(Obstacle(x=float(wx), y=float(wy), spawn_time=self.sim_time))
                elif event.button == 3:
                    wx, wy = self._screen_to_world(mx, my)
                    best_i, best_d = None, 1e9
                    for i, ob in enumerate(self.obstacles):
                        d = math.hypot(ob.x - wx, ob.y - wy)
                        if d < best_d:
                            best_d, best_i = d, i
                    if best_i is not None and best_d <= 60:
                        self.obstacles.pop(best_i)

        self.screen.fill(BG_COLOR)
        self._draw_road()
        self._draw_obstacles()
        self._draw_lidar()
        self.car.draw(self.screen, self.camera_y)
        self._draw_hud()

        pygame.display.flip()
        self.clock.tick(FPS)

        if self.render_mode == "rgb_array":
            arr = pygame.surfarray.array3d(self.screen)
            return np.transpose(arr, (1, 0, 2))
        return None

    def close(self):
        if self._pygame_inited:
            pygame.quit()
            self._pygame_inited = False
            self.screen = None
            self.clock = None
            self.font = None
