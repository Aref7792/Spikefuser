"""
Per-frame logging for the adaptive closed-loop servers (user request 2026-10-29: calibrate stop rules on the car's OWN driving).
Wraps the adaptive network class of any adaptive server (model_server_exithead_v2 / model_server_risk_v2 / model_server_anytime),
chosen by $FRAMELOG_BASE (module name, default model_server_exithead_v2), and writes one json line per network frame to
$ADAPTIVE_FRAMES (default: $ADAPTIVE_STATS with .adaptive_stats.jsonl -> .frames.jsonl):
    route (server-side counter), frame, v (ego speed), wpk / wpT (K-step and T-step waypoints, both computed in simulation),
    boxes ([x, y, confidence] of the K-step detections), full (the decision actually driven)
The driving itself is unchanged.
Usage: FRAMELOG_BASE=model_server_anytime CUDA_VISIBLE_DEVICES=5 ADAPTIVE_STATS=s.jsonl python model_server_framelog.py --port 6000
"""

import argparse
import importlib
import json
import os

import numpy as np

importlib.import_module(os.environ.get('FRAMELOG_BASE', 'model_server_exithead_v2'))   # patches mse.ExitHeadNet
import model_server_exithead as mse

_cls = mse.ExitHeadNet
_orig_forward, _orig_decide = _cls.forward_ego, _cls._decide
_STATS = os.environ.get('ADAPTIVE_STATS') or ''
_PATH = os.environ.get('ADAPTIVE_FRAMES') or (_STATS.replace('.adaptive_stats.jsonl', '.frames.jsonl') if _STATS else None)
_FILE = open(_PATH, 'a', buffering=1) if _PATH else None


def _decide(self, wp1, wpk, boxes_k, fused_k, target_point, ego_vel):
    full = _orig_decide(self, wp1, wpk, boxes_k, fused_k, target_point, ego_vel)
    self.__dict__['_framelog'] = dict(v=round(float(ego_vel.reshape(-1)[0]), 4), wpk=np.round(np.asarray(wpk, np.float64), 4).tolist(),
                                      boxes=[[round(float(np.asarray(c)[4][0]), 3), round(float(np.asarray(c)[4][1]), 3), round(float(conf), 3)]
                                             for c, _, conf in boxes_k], full=bool(full))
    return full


def forward_ego(self, *args, **kwargs):
    net = self.net
    if net.i == 0:
        self.__dict__['_route'] = self.__dict__.get('_route', 0) + 1
    frame, captured, orig_gru = net.i, [], net.forward_gru

    def gru(*a, **k):
        out = orig_gru(*a, **k)
        captured.append(out[0])
        return out

    net.forward_gru = gru                     # the first forward_gru call of forward_ego is the T-step output
    try:
        result = _orig_forward(self, *args, **kwargs)
    finally:
        del net.forward_gru
    rec = self.__dict__.pop('_framelog', None)
    if _FILE is not None and rec is not None and captured:
        rec.update(route=self.__dict__['_route'], frame=frame, wpT=np.round(captured[0][0].float().cpu().numpy().astype(np.float64), 4).tolist())
        _FILE.write(json.dumps(rec) + '\n')
    return result


_cls._decide, _cls.forward_ego = _decide, forward_ego

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=6000)
    mse.serve(parser.parse_args().port, os.environ.get('ADAPTIVE_STATS'))
