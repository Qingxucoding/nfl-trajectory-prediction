from __future__ import annotations

import numpy as np


FPS = 10.0


def velocity_components(speed: np.ndarray, direction_degrees: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    speed_array = np.asarray(speed, dtype=np.float64)
    theta = np.deg2rad(np.asarray(direction_degrees, dtype=np.float64))
    return speed_array * np.sin(theta), speed_array * np.cos(theta)


def constant_velocity_coordinates(
    origin_x: np.ndarray,
    origin_y: np.ndarray,
    speed: np.ndarray,
    direction_degrees: np.ndarray,
    future_frame_id: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    vx, vy = velocity_components(speed, direction_degrees)
    seconds = np.asarray(future_frame_id, dtype=np.float64) / FPS
    x = np.asarray(origin_x, dtype=np.float64) + vx * seconds
    y = np.asarray(origin_y, dtype=np.float64) + vy * seconds
    return x, y
