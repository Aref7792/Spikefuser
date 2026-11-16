"""
model_server_exithead.py (frozen base + separate exit head) with the stop rules v2 of adaptive_policy_v2.py
(user request 2026-10-26). adaptive.json: as model_server_exithead.py plus
    "rule_v2": {RuleV2Config fields}          (mode "rule"; without rule_v2 the v1 rules of adaptive_policy.py are used)
Per route statistics -> $ADAPTIVE_STATS (frames, frames with all T steps, mean time steps, how often the rule fired).
Usage: CUDA_VISIBLE_DEVICES=5 ADAPTIVE_STATS=stats.jsonl python model_server_exithead_v2.py --port 6000
"""

import argparse
import os

import numpy as np

import adaptive_policy_v2 as ap2
import model_server_exithead as mse


class ExitHeadNetV2(mse.ExitHeadNet):
    def __init__(self, net, settings):
        super().__init__(net, settings)
        self.rule_v2 = ap2.RuleV2Config(**settings['rule_v2']) if 'rule_v2' in settings else None
        if self.rule_v2 is not None:
            self.cfg.hold_frames = self.rule_v2.hold_frames

    def _decide(self, wp1, wpk, boxes_k, fused_k, target_point, ego_vel):
        if self.mode != 'rule' or self.rule_v2 is None:
            return super()._decide(wp1, wpk, boxes_k, fused_k, target_point, ego_vel)
        centres = np.array([np.asarray(b[0])[4][:2] for b in boxes_k], np.float32).reshape(-1, 2)
        conf = np.array([float(b[2]) for b in boxes_k], np.float32)
        fired = ap2.needs_full(centres, conf, float(ego_vel.reshape(-1)[0]), self.rule_v2)
        self.rule_counts[self.rule_v2.mode] = self.rule_counts.get(self.rule_v2.mode, 0) + int(fired)
        full = fired or self.hold > 0
        self.hold = self.cfg.hold_frames if fired else max(0, self.hold - 1)
        return full


mse.ExitHeadNet = ExitHeadNetV2   # serve() builds the networks through this name

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=6000)
    mse.serve(parser.parse_args().port, os.environ.get('ADAPTIVE_STATS'))
