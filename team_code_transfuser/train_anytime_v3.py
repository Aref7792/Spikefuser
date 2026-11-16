"""
Anytime training v3 (user request 2026-10-26 ~22:35): train_anytime_v2.py (separate waypoint head per exit) with the gradient
of the early exits into the SHARED backbone scaled by --exit_grad_scale (default 0.3), as train_two_exit_v4.py.

v2 after 6 epochs: excellent exits (2-step waypoints only 2 % worse than 4-step, 98.6 % brake agreement), but the 4-step
waypoints 26 % worse than the bit-shift base: the backbone served the early exits (their loss weights sum to 1.5 vs 1.0 for
the 4-step output) and steps 3-4 added almost nothing. Here the exit heads (waypoint heads, and the shared detection / BEV
readouts at the exit) still get the full gradient, but what the exits send back into the backbone (the pooled per-step
features for the waypoint exits, the backbone's feature map for the perception exit) is scaled by g, so the backbone mainly
serves the 4-step output.
Usage: as train_anytime.py, plus --exit_grad_scale.
"""

import sys

import numpy as np
import torch
import torch.nn.functional as F

import train_anytime as at1
import train_anytime_v2  # noqa: F401  (adds LidarCenterNet.exit_heads at construction)
import train_two_exit_v3 as tx3
import train_two_exit_v4 as v4

_G = {'g': 0.3}


def exit_waypoints_v3(inner, k, target_point):
    cap = tx3._CAPTURE
    T = inner._model.num_time_steps
    fused = v4._scale_grad(cap['image'] + cap['lidar'], _G['g'])
    fused = fused.view(T, fused.shape[0] // T, -1)[:k].mean(0)
    return inner.exit_heads[k - 1](fused, target_point)


def exit_perception_v3(inner, data, device, k):
    """ train_anytime.exit_perception with the backbone feature map's gradient scaled by g. """
    cap = tx3._CAPTURE
    original = cap['features0']
    cap['features0'] = v4._scale_grad(original, _G['g'])
    try:
        return _original_exit_perception(inner, data, device, k)
    finally:
        cap['features0'] = original


_original_exit_perception = at1.exit_perception
at1.exit_waypoints = exit_waypoints_v3
at1.exit_perception = exit_perception_v3

if __name__ == '__main__':
    args = list(sys.argv[1:])
    if '--exit_grad_scale' in args:
        i = args.index('--exit_grad_scale'); _G['g'] = float(args[i + 1]); del args[i:i + 2]
    sys.argv = [sys.argv[0]] + args
    assert 0.0 <= _G['g'] <= 1.0
    print(f'Anytime training v3: separate waypoint head per exit, exit gradient into the backbone x {_G["g"]:g}', flush=True)
    at1.main()
