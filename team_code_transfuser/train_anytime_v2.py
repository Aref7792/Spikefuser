"""
Anytime training v2 (user request 2026-10-26 ~15:10): train_anytime.py with a SEPARATE waypoint head per early exit.

In v1 all exits shared the network's waypoint GRU, which then had to decode four different inputs (features averaged over
1, 2, 3 and 4 steps) and adapted mostly to the early exits (their weights 0.25 + 0.5 + 0.75 > 1.0): after 3 epochs the
4-step waypoints were 24 % worse than the bit-shift base and even worse than the 2- and 3-step exits. Here every exit k < T
has its own head exit_heads[k - 1] (exit_head.ExitHead: a copy of join -> GRUCell -> output, initialised like the main GRU),
added to LidarCenterNet at construction, so the optimizer trains it and the checkpoints contain it (keys exit_heads.*). The
backbone and the perception readouts are still shared; the T-step output keeps the network's own GRU.
Everything else (losses, KD, weights, time-step dropout for detection / BEV) is train_anytime.py.

Loading a v2 checkpoint into a plain LidarCenterNet: drop the keys starting with exit_heads. (strict=True fails otherwise);
the heads are loaded into exit_head.ExitHead modules (one per k).
Usage: as train_anytime.py.
"""

import torch

import model as model_module
import train_anytime as at1
import train_two_exit_v3 as tx3
from exit_head import ExitHead

_original_init = model_module.LidarCenterNet.__init__


def _init_with_exit_heads(self, *args, **kwargs):
    _original_init(self, *args, **kwargs)
    T = self._model.num_time_steps
    self.exit_heads = torch.nn.ModuleList([ExitHead(self) for _ in range(1, T)]).to(self.device)


def exit_waypoints_v2(inner, k, target_point):
    cap = tx3._CAPTURE
    T = inner._model.num_time_steps
    fused = cap['image'] + cap['lidar']
    fused = fused.view(T, fused.shape[0] // T, -1)[:k].mean(0)
    return inner.exit_heads[k - 1](fused, target_point)


model_module.LidarCenterNet.__init__ = _init_with_exit_heads
at1.exit_waypoints = exit_waypoints_v2   # compute_losses_anytime looks the name up at call time

if __name__ == '__main__':
    print('Anytime training v2: a separate waypoint head per early exit (exit_heads.*)', flush=True)
    at1.main()
