"""
Stop rules v2 for adaptive time steps (user request 2026-10-26): decide after the early exit (K steps) whether to continue to
all T steps, from the exit-K detections (box centres in the ego frame of model.LidarCenterNet.get_bbox_local_metric:
x forward, y lateral, metres) and the ego speed.

    mode 'near'      : any detection (confidence > det_conf) closer than near_m, in any direction        (rule R1)
    mode 'corridor'  : any detection ahead in the driving corridor, -behind_m < x < reach, |y| < half_width_m, with
                       reach = max(min_ahead_m, headway_s * speed)  (time headway: speed-dependent distance)  (rule R2)
Hysteresis: after a frame that needs all T steps, the next hold_frames frames also use all T steps.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class RuleV2Config:
    mode: str = 'corridor'
    det_conf: float = 0.3
    near_m: float = 15.0          # 'near'
    half_width_m: float = 3.0     # 'corridor'
    headway_s: float = 2.0
    min_ahead_m: float = 8.0
    behind_m: float = 1.0
    hold_frames: int = 10


def needs_full(centres, conf, speed_mps, cfg):
    """ centres (N, 2) x forward / y lateral (m), conf (N,), speed (m/s) -> True if all T steps are needed. """
    centres = np.asarray(centres, np.float32).reshape(-1, 2)
    valid = np.asarray(conf, np.float32).reshape(-1) > cfg.det_conf
    c = centres[valid]
    if len(c) == 0:
        return False
    if cfg.mode == 'near':
        return bool(np.any(np.linalg.norm(c, axis=-1) < cfg.near_m))
    reach = max(cfg.min_ahead_m, cfg.headway_s * float(speed_mps))
    ahead = (c[:, 0] > -cfg.behind_m) & (c[:, 0] < reach) & (np.abs(c[:, 1]) < cfg.half_width_m)
    return bool(np.any(ahead))
