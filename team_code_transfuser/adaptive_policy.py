"""
Stop rules for adaptive time steps (two-exit spiking TransFuser, see train_two_exit.py): after the early exit (the first K = 2
of T = 4 time steps) decide per frame whether the outputs are good enough or the network continues to all T steps.

Rules (all on outputs that exist after the early exit, so they cost nothing extra):
    A  stability:  the waypoints of exit 1 (first step) and exit K differ by more than tau_a metres (mean over the waypoints).
                   In closed loop the previous frame's final waypoints can be used instead of exit 1 (no extra pass).
    B  safety:     a detected object (confidence > det_conf) has the brake flag of the CenterNet head, or is closer than
                   near_m metres, or the target point needs a turn of more than turn_deg degrees, or the ego is faster than
                   speed_mps while an object is detected.
    hysteresis:    (closed loop) after a continue, keep all T steps for hold_frames more frames.
Continue to T steps if any enabled rule fires; otherwise use the exit-K outputs.
"""

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class StopRuleConfig:
    tau_a: float = None          # metres; None = rule A off
    det_conf: float = 0.3        # detections above this confidence count
    use_brake: bool = True       # rule B: any detection with the brake flag
    near_m: float = None         # rule B: any detection closer than this (metres); None = off
    turn_deg: float = None       # rule B: |target point angle| above this (degrees); None = off
    speed_mps: float = None      # rule B: faster than this while an object is detected; None = off
    hold_frames: int = 0         # hysteresis (closed loop only)


@dataclass
class FrameInfo:
    """ What the rules see for one frame after the early exit. """
    wp_exit1: np.ndarray = None  # (P, 2) waypoints of exit 1 (or the previous frame's, ego-motion compensated)
    wp_exitk: np.ndarray = None  # (P, 2) waypoints of the early exit
    det_dist: np.ndarray = field(default_factory=lambda: np.zeros(0))   # distances of the detections (metres)
    det_conf: np.ndarray = field(default_factory=lambda: np.zeros(0))
    det_brake: np.ndarray = field(default_factory=lambda: np.zeros(0))  # brake flags (0 / 1)
    target_angle_deg: float = 0.0
    speed_mps: float = 0.0


def rule_flags(info, cfg):
    """ dict rule name -> True if the rule asks for all T steps. """
    flags = {}
    if cfg.tau_a is not None and info.wp_exit1 is not None:
        flags['A'] = float(np.linalg.norm(info.wp_exitk - info.wp_exit1, axis=-1).mean()) > cfg.tau_a
    valid = info.det_conf > cfg.det_conf
    if cfg.use_brake:
        flags['B_brake'] = bool(np.any(info.det_brake[valid] > 0))
    if cfg.near_m is not None:
        flags['B_near'] = bool(np.any(info.det_dist[valid] < cfg.near_m))
    if cfg.turn_deg is not None:
        flags['B_turn'] = abs(info.target_angle_deg) > cfg.turn_deg
    if cfg.speed_mps is not None:
        flags['B_speed'] = info.speed_mps > cfg.speed_mps and bool(np.any(valid))
    return flags


def needs_full_steps(info, cfg):
    return any(rule_flags(info, cfg).values())


class AdaptiveController:
    """ Closed-loop use: per-frame decision with hysteresis. """

    def __init__(self, cfg):
        self.cfg, self.hold = cfg, 0
        self.frames, self.full = 0, 0

    def decide(self, info):
        full = needs_full_steps(info, self.cfg) or self.hold > 0
        self.hold = self.cfg.hold_frames if needs_full_steps(info, self.cfg) else max(0, self.hold - 1)
        self.frames += 1
        self.full += int(full)
        return full

    def mean_time_steps(self, K=2, T=4):
        return K + (T - K) * self.full / max(1, self.frames)


def target_angle_deg(target_point, forward_axis=0):
    """ Angle of the target point to the driving direction (degrees). """
    fwd, lat = target_point[forward_axis], target_point[1 - forward_axis]
    return math.degrees(math.atan2(abs(lat), max(fwd, 1e-6)))
