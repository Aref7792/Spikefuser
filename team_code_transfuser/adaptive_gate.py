"""
Learned gate for adaptive time steps (two-exit spiking TransFuser, train_two_exit_v3.py).

After the early exit (first K = 2 of T = 4 time steps) a small MLP predicts how much the T-step outputs would differ from
the exit-K outputs; the network continues to all T steps if the prediction is above a threshold. Everything the gate sees
exists after step K: the fused exit-K features (input of the waypoint GRU), the waypoints of exit 1 and exit K, statistics
of the exit-K detections, the speed and the target point.

    read_exits(model, batch, K=2): one T-step pass (eval mode) -> waypoints of exit 1 / K / T, fused exit-K features and the
                                   exit-K detections; the exits are read out of the same pass (hooks on the pooling layers,
                                   TimeMean of the readouts limited to the first k steps, see train_two_exit_v3.py)
    gate_features(exits, speed, target_point): (B, D) feature matrix
    Gate: MLP with the normalization of its inputs; Gate.score(features) -> predicted change (higher = continue)
"""

import math

import numpy as np
import torch
from torch import nn

import train_two_exit_v3 as tx3

DET_CONF = 0.3       # detections above this confidence count (config.bb_confidence_threshold)
DIST_CLIP = 50.0     # metres (no detection = DIST_CLIP)


@torch.no_grad()
def read_exits(model, rgb, lidar, target_point, target_point_image, ego_vel, K=2):
    """ One T-step pass of a LidarCenterNet in eval mode; returns a dict with numpy arrays. """
    tx3.install_hooks(model)
    tx3._CAPTURE.clear()
    lidar_bev = torch.cat((lidar, target_point_image), dim=1)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        features, _, fused_full = model._model(rgb, lidar_bev, ego_vel)
        wp_full = model.forward_gru(fused_full, target_point)[0].float()
        T = model._model.num_time_steps
        fused = (tx3._CAPTURE['image'] + tx3._CAPTURE['lidar']).float()
        fused = fused.view(T, fused.shape[0] // T, -1)
        wp = {}
        for k in (1, K):
            wp[k] = model.forward_gru(fused[:k].mean(0), target_point)[0].float()
        tx3._set_exit(model, K)
        try:
            preds = model.head([tx3._CAPTURE['features0']])
        finally:
            tx3._set_exit(model, None)
    results = model.head.get_bboxes(*[p.float() if torch.is_tensor(p) else [q.float() for q in p] for p in preds])
    dets = []
    for i in range(rgb.shape[0]):
        boxes = results[i][0].detach().cpu().numpy()
        boxes = boxes[boxes[:, -1] > 0.05]
        d = [(np.linalg.norm(model.get_bbox_local_metric(b)[0][4][:2]), b[-1], b[6]) for b in boxes]
        dets.append(np.array(d, dtype=np.float32).reshape(-1, 3))
    return dict(wp1=wp[1].cpu().numpy(), wpk=wp[K].cpu().numpy(), wpT=wp_full.cpu().numpy(),
                fused_k=fused[:K].mean(0).cpu().numpy(), dets=dets)


def det_stats(dets):
    """ (B, 4): number of detections, distance of the nearest, any brake flag, highest confidence (confidence > DET_CONF). """
    out = np.zeros((len(dets), 4), np.float32)
    for i, d in enumerate(dets):
        d = d[d[:, 1] > DET_CONF] if len(d) else d
        out[i] = (len(d), min(d[:, 0].min(), DIST_CLIP) if len(d) else DIST_CLIP, float(np.any(d[:, 2] > 0)) if len(d) else 0.0,
                  d[:, 1].max() if len(d) else 0.0)
    return out


def gate_features(exits, speed, target_point, forward_axis=0):
    """ (B, D): fused exit-K features, exit-K waypoints, exit-1 vs exit-K change, detection statistics, speed, target point. """
    B = exits['wpk'].shape[0]
    change = exits['wpk'] - exits['wp1']
    tp = np.asarray(target_point, np.float32).reshape(B, 2)
    angle = np.degrees(np.arctan2(np.abs(tp[:, 1 - forward_axis]), np.maximum(tp[:, forward_axis], 1e-6)))
    return np.concatenate([exits['fused_k'], exits['wpk'].reshape(B, -1), change.reshape(B, -1),
                           np.linalg.norm(change, axis=-1).mean(1, keepdims=True), det_stats(exits['dets']),
                           np.asarray(speed, np.float32).reshape(B, 1), tp, angle[:, None]], axis=1).astype(np.float32)


class Gate(nn.Module):
    def __init__(self, dim, hidden=64):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('std', torch.ones(dim))
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std).squeeze(-1)

    @torch.no_grad()
    def score(self, features):
        self.eval()
        x = torch.as_tensor(features, dtype=torch.float32, device=self.mean.device)
        return self(x).cpu().numpy()
