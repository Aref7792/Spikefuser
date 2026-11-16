"""
Separate waypoint head for the early exit of a FROZEN spiking TransFuser (adaptive time steps; user request 2026-10-26).

The base network (e.g. bit-shift model_41) is not changed at all, so its T-step path is exactly the base model. Only this
head is trained: a copy of the base's waypoint decoder (join MLP -> GRUCell -> output, the same autoregressive loop as
model.LidarCenterNet._forward_gru), initialised from the base's weights, that reads the fused features averaged over the
first K time steps (the input the base's own GRU gets after K steps, see train_two_exit_v3.py / model_server_adaptive_v3.py).

    head = ExitHead(net)                         # copies net.join / net.decoder / net.output
    wp = head(fused_k, target_point)             # (B, pred_len, 2), float32, same coordinates as net.forward_gru
    torch.save(head.state_dict(), path); head.load_state_dict(torch.load(path))
"""

import copy

import torch
from torch import nn


class ExitHead(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.join = copy.deepcopy(net.join)
        self.decoder = copy.deepcopy(net.decoder)
        self.output = copy.deepcopy(net.output)
        self.pred_len = net.pred_len
        self.gru_concat_target_point = net.gru_concat_target_point
        self.lidar_x = float(net.config.lidar_pos[0])

    def forward(self, z, target_point):
        with torch.autocast(device_type=z.device.type, enabled=False):   # as forward_gru: float32
            z = self.join(z.float())
            x = torch.zeros(size=(z.shape[0], 2), dtype=z.dtype, device=z.device)
            target_point = target_point.float().clone()
            target_point[:, 1] *= -1
            out = []
            for _ in range(self.pred_len):
                x_in = torch.cat([x, target_point], dim=1) if self.gru_concat_target_point else x
                z = self.decoder(x_in, z)
                x = self.output(z)[:, :2] + x
                out.append(x[:, :2])
            wp = torch.stack(out, dim=1)
            wp[:, :, 0] = wp[:, :, 0] - self.lidar_x
        return wp
