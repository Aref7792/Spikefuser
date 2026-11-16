"""
"Path tube + decision margin" stop rule (user request 2026-10-30): frozen base + separate K-step exit head (model_server_exithead.py).
After K steps, all T steps run iff
    clearance(K-step path, K-step detections) < c0 + t_r * v        (path tube: a detected object near where the car is going)
 or |v*_K - b(v)| / sigma(v*_K) < kappa                              (decision margin: close to the controller's brake / drive switch)
 or a hold is active (hold_frames after a frame that fired; 0 = none, as in the offline evaluation)
clearance = min over the 4 K-step waypoints (+ lidar_pos x, vehicle frame as control_pid) and the detected box centres
(get_bbox_local_metric, vehicle frame, x forward, y right); b(v) = max(brake_speed, v / brake_ratio); v*_K = 2 |wp_0 - wp_1|.
Offline (logs/queue/risk_calib_analyze_v3.py frames): c0 4 m, t_r 0.5 s, kappa 6 -> 24 % of the frames at T steps (R1: 41 %),
no clearance event missed, 33 % of the slowdown disagreements missed (R1: 47 %).
adaptive.json: as model_server_exithead.py plus
    "tube_rule": {"c0": 4.0, "t_r": 0.5, "kappa": 6.0, "sigma": {"x": [...], "y": [...]}}
Usage: CUDA_VISIBLE_DEVICES=5 ADAPTIVE_STATS=stats.jsonl python model_server_tube.py --port 6000
"""

import argparse
import os

import numpy as np

import model_server_exithead as mse


class TubeNet(mse.ExitHeadNet):
    def __init__(self, net, settings):
        super().__init__(net, settings)
        self.tube = settings.get('tube_rule')

    def tube_terms(self, wpk, boxes_k, speed):
        c, r = self.net.config, self.tube
        wp = np.asarray(wpk, np.float64).copy(); wp[:, 0] += c.lidar_pos[0]
        vk = 2.0 * np.linalg.norm(wp[0] - wp[1])
        z = abs(vk - max(c.brake_speed, speed / c.brake_ratio)) / float(np.interp(vk, r['sigma']['x'], r['sigma']['y']))
        centres = np.array([np.asarray(corners)[4][:2] for corners, _, _ in boxes_k], np.float64).reshape(-1, 2)
        clear = float(np.linalg.norm(wp[:, None, :] - centres[None], axis=-1).min()) if len(centres) else np.inf
        return clear, z

    def _decide(self, wp1, wpk, boxes_k, fused_k, target_point, ego_vel):
        if self.mode != 'rule' or self.tube is None:
            return super()._decide(wp1, wpk, boxes_k, fused_k, target_point, ego_vel)
        speed = float(ego_vel.reshape(-1)[0])
        clear, z = self.tube_terms(wpk, boxes_k, speed)
        in_tube = clear < self.tube['c0'] + self.tube['t_r'] * speed
        near_switch = z < self.tube['kappa']
        fired = in_tube or near_switch
        self.rule_counts['tube'] = self.rule_counts.get('tube', 0) + int(in_tube)
        self.rule_counts['margin'] = self.rule_counts.get('margin', 0) + int(near_switch)
        full = fired or self.hold > 0
        self.hold = max(self.hold - 1, self.cfg.hold_frames if fired else 0, 0)
        return full


mse.ExitHeadNet = TubeNet   # serve() builds the networks through this name

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=6000)
    mse.serve(parser.parse_args().port, os.environ.get('ADAPTIVE_STATS'))
