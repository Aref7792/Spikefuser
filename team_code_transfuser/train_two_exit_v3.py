"""
Single-pass two-exit training with ALL outputs at the early exit (adaptive time steps; v2 trained only the waypoints of
the exit, train_two_exit_v2.py).

The early exit (first K of T time steps) is read out of the same T-step forward pass, so it sees exactly the features it
gets at inference (eval mode: the network is causal in time, BatchNorm uses the stored statistics of the T-step network):
  - waypoints: the per-step pooled camera / LiDAR features (forward hooks on the two global_pool layers) averaged over the
    first K steps -> the waypoint GRU (as v2)
  - perception: the readouts (CenterNet heads, BEV decoder, semantic / depth decoders) end with conv -> BN -> spiking
    neuron -> TimeMean -> conv; the time average is the only place where the steps meet. They are run once more on the
    captured per-step backbone outputs with TimeMean averaging the first K steps only (no recomputation of the spiking
    backbone; their batch norms keep their running statistics during this second call).
  - the exit losses are computed as in model.LidarCenterNet.forward and added to the losses of all T steps:
        loss_x = L_x(T steps) + exit_weight * L_x(first K steps)      for every loss x

    --exit_time_steps K (2), --exit_weight w (1.0)
TensorBoard: exit{K}_<loss> per epoch (rank 0's batches) in addition to the usual (combined) losses.
Usage: same arguments as train_encoder_ablation.py plus --exit_time_steps / --exit_weight.
"""

import argparse
import collections
import sys

import numpy as np
import torch
import torch.nn.functional as F

import train
import train_encoder_ablation
import transfuser_fullsnn

_EXIT = {'K': 2, 'weight': 1.0}
_SUMS = {'exit': collections.defaultdict(float), 'n': 0}
_CAPTURE = {}
_HOOKED = set()
_original_compute_losses = train.compute_losses
_original_engine_train = train.Engine.train
_original_time_mean = transfuser_fullsnn.TimeMean.forward


def _time_mean(self, x):
    """ TimeMean with an optional early exit: averages the first `exit_steps` steps only. """
    K = getattr(self, 'exit_steps', None)
    if K is None:
        return _original_time_mean(self, x)
    T = self.num_time_steps
    return x.view(T, x.shape[0] // T, *x.shape[1:])[:K].mean(0)


transfuser_fullsnn.TimeMean.forward = _time_mean


def _flat_hook(key):
    def hook(module, inputs, output):
        _CAPTURE[key] = torch.flatten(output, 1)
    return hook


def _backbone_hook(module, inputs, output):
    features, image_features_grid, _ = output
    _CAPTURE['features0'], _CAPTURE['grid'] = features[0], image_features_grid


def install_hooks(inner):
    if id(inner) in _HOOKED:
        return
    backbone = inner._model
    backbone.image_encoder.features.global_pool.register_forward_hook(_flat_hook('image'))
    backbone.lidar_encoder._model.global_pool.register_forward_hook(_flat_hook('lidar'))
    backbone.register_forward_hook(_backbone_hook)
    _HOOKED.add(id(inner))


def _set_exit(inner, K):
    for m in inner.modules():
        if isinstance(m, transfuser_fullsnn.TimeMean):
            m.exit_steps = K


def exit_outputs_and_losses(inner, data, device, K):
    """ Losses of the early exit from the backbone outputs captured in the last forward pass (as LidarCenterNet.forward). """
    config = inner.config
    T = inner._model.num_time_steps
    target_point = data['target_point'].to(device, dtype=torch.float32)
    ego_waypoint = data['ego_waypoint'].to(device, dtype=torch.float32)
    bev = data['bev'].to(device, dtype=torch.long)
    label = data['label'].to(device, dtype=torch.float32)
    losses = {}
    fused = _CAPTURE['image'] + _CAPTURE['lidar']   # (T*B, C), as the fused features of the backbone
    fused = fused.view(T, fused.shape[0] // T, -1)[:K].mean(0)
    pred_wp = inner.forward_gru(fused, target_point)[0]
    losses['loss_wp'] = torch.mean(torch.abs(pred_wp - ego_waypoint))
    momenta = {}
    for m in inner.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            momenta[m] = m.momentum; m.momentum = 0.0
    _set_exit(inner, K)
    try:
        features0, grid = _CAPTURE['features0'], _CAPTURE['grid']
        pred_bev = inner.pred_bev(features0)
        pred_bev = F.interpolate(pred_bev, (config.bev_resolution_height, config.bev_resolution_width), mode='bilinear', align_corners=True)
        weight = torch.from_numpy(np.array([1., 1., 3.])).to(dtype=torch.float32, device=pred_bev.device)
        losses['loss_bev'] = F.cross_entropy(pred_bev, bev, weight=weight).mean()
        preds = inner.head([features0])
        gt_labels = torch.zeros_like(label[:, :, 0])
        gt_bboxes_ignore = label.sum(dim=-1) == 0.
        losses.update(inner.head.loss(preds[0], preds[1], preds[2], preds[3], preds[4], preds[5], preds[6],
                                      [label], gt_labels=[gt_labels], gt_bboxes_ignore=[gt_bboxes_ignore], img_metas=None))
        if config.multitask:
            depth = data['depth'].to(device, dtype=torch.float32)
            semantic = data['semantic'].squeeze(1).to(device, dtype=torch.long)
            losses['loss_semantic'] = config.ls_seg * F.cross_entropy(inner.seg_decoder(grid), semantic).mean()
            losses['loss_depth'] = config.ls_depth * F.l1_loss(inner.depth_decoder(grid), depth).mean()
    finally:
        _set_exit(inner, None)
        for m, momentum in momenta.items():
            m.momentum = momentum
    return losses


def compute_losses_two_exit(model, data, device, config, args, vis_save_path):
    inner = model.module if hasattr(model, 'module') else model
    install_hooks(inner)
    _CAPTURE.clear()
    losses = _original_compute_losses(model, data, device, config, args, vis_save_path)
    if not model.training:
        return losses
    exit_losses = exit_outputs_and_losses(inner, data, device, _EXIT['K'])
    for key, value in exit_losses.items():
        _SUMS['exit'][key] += float(value.detach())
    _SUMS['n'] += 1
    return {key: losses[key] + _EXIT['weight'] * exit_losses[key] if key in exit_losses else losses[key] for key in losses}


def engine_train_two_exit(self):
    _SUMS['exit'].clear(); _SUMS['n'] = 0
    _original_engine_train(self)
    if self.writer is not None and _SUMS['n'] > 0:
        total = 0.0
        for key, value in _SUMS['exit'].items():
            self.writer.add_scalar(f'exit{_EXIT["K"]}_{key}', value / _SUMS['n'], self.cur_epoch)
            total += self.detailed_weights.get(key, 0.0) * value / _SUMS['n']
        self.writer.add_scalar(f'exit{_EXIT["K"]}_loss_total', total, self.cur_epoch)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--exit_time_steps', type=int, default=2)
    parser.add_argument('--exit_weight', type=float, default=1.0)
    own, rest = parser.parse_known_args(sys.argv[1:])
    assert own.exit_time_steps >= 1
    _EXIT['K'], _EXIT['weight'] = own.exit_time_steps, own.exit_weight
    sys.argv = [sys.argv[0]] + rest
    train.compute_losses = compute_losses_two_exit
    train.Engine.train = engine_train_two_exit
    print(f'Single-pass two-exit training, all outputs: loss_x += {own.exit_weight:g} * L_x(first {own.exit_time_steps} steps of the same pass)')
    train_encoder_ablation.main()


if __name__ == '__main__':
    main()
