"""
Risk-calibrated adaptive time steps v2 in the closed loop (user request 2026-10-29): frozen base + separate K-step exit head
(model_server_exithead.py) with the rule of logs/queue/risk_calib_analyze_v2.py ("risk model + feedback", calibrated by conformal
control of the route-level miss rate of CRITICAL frames, logs/risk_calib/calib_v2.json):
  score s = w0 + w . (x - mu) / sd   on   x = [|m|/sigma(v*_K), v*_K, v, |aim angle_K|, 1/max(d_min, 1), dv*_K/dt]
    m = v*_K - max(brake_speed, v / brake_ratio), v*_K = 2 |wp_0 - wp_1| of the K-step waypoints (lidar_pos offset as control_pid),
    d_min = nearest K-step detection (confidence > bb_confidence_threshold), dv*_K/dt over the last 0.5 s (the 2 Hz offline data:
    5 network frames at 10 Hz; 0 until 5 frames of the route exist)
  all T steps  <=>  s > tau  or a hold is active
  holds: after a frame that fired, hold_frames (10 = 1 s) more frames; FEEDBACK: on a frame that ran all T steps, if the T-step
    desired speed is more than theta (0.3 m/s) below the K-step one, all T steps for the next feedback_s (1 s = 10 frames)
adaptive.json: as model_server_exithead.py plus
    "risk_rule_v2": {"tau": float, "sigma": {"x": [...], "y": [...]}, "params": {"w": [...], "mu": [...], "sd": [...]},
                     "theta": 0.3, "feedback_frames": 10, "trend_frames": 5, "trend_dt": 0.5}
Statistics per route -> $ADAPTIVE_STATS (frames, frames with all T steps, mean time steps, how often score / feedback fired).
Usage: CUDA_VISIBLE_DEVICES=5 ADAPTIVE_STATS=stats.jsonl python model_server_risk_v2.py --port 6000
"""

import argparse
import collections
import os

import numpy as np
import torch

import model_server_exithead as mse
import train_two_exit_v3 as tx3


class RiskNetV2(mse.ExitHeadNet):
    def __init__(self, net, settings):
        super().__init__(net, settings)
        self.risk = settings.get('risk_rule_v2')
        self._reset_route_state()

    def _reset_route_state(self):
        r = self.__dict__.get('risk') or {}   # reset() runs inside the base __init__, before self.risk exists
        self.vk_hist = collections.deque(maxlen=int(r.get('trend_frames', 5)) + 1)
        self.hold = 0

    def reset(self):
        super().reset()
        self._reset_route_state()

    def _vstar(self, wp):
        wp = np.asarray(wp, np.float64).copy(); wp[:, 0] += self.net.config.lidar_pos[0]
        return wp, 2.0 * np.linalg.norm(wp[0] - wp[1])

    def risk_score(self, wpk, boxes_k, speed):
        c, r = self.net.config, self.risk
        wp, vk = self._vstar(wpk)
        m = vk - max(c.brake_speed, speed / c.brake_ratio)
        z = abs(m) / float(np.interp(vk, r['sigma']['x'], r['sigma']['y']))
        brake = (vk < c.brake_speed) or (speed / max(vk, 1e-6) > c.brake_ratio)
        aim = (wp[1] + wp[0]) / 2.0
        angle = 0.0 if (speed < 0.01 or brake) else np.degrees(np.arctan2(aim[1], aim[0])) / 90.0
        d = [np.linalg.norm(np.asarray(corners)[4][:2]) for corners, _, _ in boxes_k]
        inv_d = 1.0 / max(min(d), 1.0) if d else 0.0
        self.vk_hist.append(vk)
        n = int(r.get('trend_frames', 5))
        trend = (vk - self.vk_hist[0]) / float(r.get('trend_dt', 0.5)) if len(self.vk_hist) > n else 0.0
        x = (np.array([z, vk, speed, abs(angle), inv_d, trend]) - np.array(r['params']['mu'])) / np.array(r['params']['sd'])
        w = np.array(r['params']['w'])
        return float(w[0] + x @ w[1:])

    def _decide(self, wp1, wpk, boxes_k, fused_k, target_point, ego_vel):
        if self.mode != 'rule' or self.risk is None:
            return super()._decide(wp1, wpk, boxes_k, fused_k, target_point, ego_vel)
        fired = self.risk_score(wpk, boxes_k, float(ego_vel.reshape(-1)[0])) > self.risk['tau']
        self.rule_counts['score'] = self.rule_counts.get('score', 0) + int(fired)
        full = fired or self.hold > 0
        # a firing frame never shortens a running (feedback) hold; with hold_frames 0 only the calibrated feedback hold remains
        self.hold = max(self.hold - 1, self.cfg.hold_frames if fired else 0, 0)
        return full

    @torch.no_grad()
    def forward_ego(self, rgb, lidar_bev, target_point, target_point_image, ego_vel, *args, **kwargs):
        """ model_server_exithead.ExitHeadNet.forward_ego plus the feedback hold (uses the T-step output only on frames that ran it). """
        net = self.net
        tx3._CAPTURE.clear()
        if net.use_target_point_image:
            lidar_bev = torch.cat((lidar_bev, target_point_image), dim=1)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=False):
            features, _, fused_full = net._model(rgb, lidar_bev, ego_vel)
            wp_full = net.forward_gru(fused_full, target_point)[0]
            fused = tx3._CAPTURE['image'] + tx3._CAPTURE['lidar']
            fused = fused.view(self.T, fused.shape[0] // self.T, -1)
            fused_k = fused[:self.K].mean(0)
            wp_k = self.exit_head(fused_k, target_point)
            wp_1 = net.forward_gru(fused[:1].mean(0), target_point)[0]
            tx3._set_exit(net, self.K)
            try:
                preds_k = net.head([features[0]])
            finally:
                tx3._set_exit(net, None)
            preds_full = net.head([features[0]])
        boxes_k = self._boxes(preds_k)
        full = self._decide(wp_1[0].float().cpu().numpy(), wp_k[0].float().cpu().numpy(), boxes_k,
                            fused_k[0].float().cpu().numpy(), target_point, ego_vel)
        if full and self.mode == 'rule' and self.risk is not None:   # feedback: the 2-vs-T error is observed on this frame
            _, vk = self._vstar(wp_k[0].float().cpu().numpy()); _, vT = self._vstar(wp_full[0].float().cpu().numpy())
            if vk - vT > float(self.risk.get('theta', 0.3)):
                self.hold = max(self.hold, int(self.risk.get('feedback_frames', 10)))
                self.rule_counts['feedback'] = self.rule_counts.get('feedback', 0) + 1
        net.i += 1
        self.frames += 1
        self.full += int(full)
        if full:
            return wp_full, self._boxes(preds_full)
        return wp_k, boxes_k


mse.ExitHeadNet = RiskNetV2   # serve() builds the networks through this name

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=6000)
    mse.serve(parser.parse_args().port, os.environ.get('ADAPTIVE_STATS'))
