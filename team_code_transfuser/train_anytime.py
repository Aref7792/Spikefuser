"""
Anytime training of the spiking TransFuser (idea 6, user request 2026-10-26): trained FROM SCRATCH so that the outputs after
every number of time steps k = 1 .. T are useful, instead of adding an early exit to a finished model (v3 / v4 / exit head).

One T-step pass per batch (the network is causal in time); the exits are read out of the same pass as in
train_two_exit_v3.py (pooled per-step features averaged over the first k steps -> waypoint GRU; readouts with TimeMean over
the first k steps, batch norm momentum 0):

    L = L_gt(T steps)                                                         usual losses, usual names
      + sum_{k<T} w_k * [ L1_wp(exit k, gt) + KD_wp(exit k, exit T) ]        loss_anytime_wp: waypoints of EVERY exit
      + w_j * [ L_gt_det+bev(exit j) + KD_det+bev(exit j, exit T) ]          loss_anytime_det: ONE random exit j per batch
                                                                               (time-step dropout)
    KD = in-place self-distillation from the network's own T-step outputs (detached): waypoints + desired speed
    (x --kd_wp), detection / BEV terms as train_two_exit_v4.kd_terms (x --kd_perception); ramped up linearly over the first
    --kd_warmup epochs (the T-step outputs are poor at the start). Weights w_k = k / T (exit 1 of 4: 0.25, 2: 0.5, 3: 0.75)
    x --exit_weight. Depth / semantic only at T steps (auxiliary; the agent drives with the waypoints only).
TensorBoard: anytime/exit{k}_wp (L1 vs gt), anytime/exit{k}_drift_cm and brake_agree (vs the T-step output) per epoch.

    --exit_weight (1.0)  --kd_wp (2.0)  --kd_perception (1.0)  --speed_weight (1.0)  --kd_warmup (5)  --kd_temperature (2.0)
Usage: same arguments as train_encoder_ablation.py (from scratch: no --load_file) plus the ones above.
"""

import argparse
import collections
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

import train
import train_encoder_ablation
import train_two_exit_v3 as tx3   # TimeMean with an early exit (patched at import), capture hooks, _set_exit
import train_two_exit_v4 as v4    # main-pass output hooks, _pack, kd_terms, weighted_kd, _scale_grad, _desired_speed

_ARGS = {}
_SUMS = {'sum': collections.defaultdict(float), 'n': 0}
_EPOCH = {'e': 0}
_original_compute_losses = train.compute_losses
_original_engine_train = train.Engine.train
_original_engine_init = train.Engine.__init__
NEW_KEYS = ('loss_anytime_wp', 'loss_anytime_det')


def exit_waypoints(inner, k, target_point):
    cap = tx3._CAPTURE
    T = inner._model.num_time_steps
    fused = cap['image'] + cap['lidar']
    fused = fused.view(T, fused.shape[0] // T, -1)[:k].mean(0)
    return inner.forward_gru(fused, target_point)[0]


def exit_perception(inner, data, device, k):
    """ Detection + BEV outputs and ground-truth losses of exit k (as train_two_exit_v4.exit_outputs_and_losses, without
    depth / semantic). """
    cap = tx3._CAPTURE
    bev = data['bev'].to(device, dtype=torch.long)
    label = data['label'].to(device, dtype=torch.float32)
    losses = {}
    momenta = {}
    for m in inner.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            momenta[m] = m.momentum; m.momentum = 0.0
    tx3._set_exit(inner, k)
    try:
        features0 = cap['features0']
        bev_raw = inner.pred_bev(features0)
        pred_bev = v4._bev_full(inner, bev_raw)
        weight = torch.from_numpy(np.array([1., 1., 3.])).to(dtype=torch.float32, device=pred_bev.device)
        losses['loss_bev'] = F.cross_entropy(pred_bev, bev, weight=weight).mean()
        preds = inner.head([features0])
        gt_labels = torch.zeros_like(label[:, :, 0])
        gt_bboxes_ignore = label.sum(dim=-1) == 0.
        losses.update(inner.head.loss(preds[0], preds[1], preds[2], preds[3], preds[4], preds[5], preds[6],
                                      [label], gt_labels=[gt_labels], gt_bboxes_ignore=[gt_bboxes_ignore], img_metas=None))
    finally:
        tx3._set_exit(inner, None)
        for m, momentum in momenta.items():
            m.momentum = momentum
    out = dict(bev=pred_bev, heat=preds[0][0], wh=preds[1][0], offset=preds[2][0], yaw_class=preds[3][0], yaw_res=preds[4][0])
    return out, losses


def compute_losses_anytime(model, data, device, config, args, vis_save_path):
    inner = model.module if hasattr(model, 'module') else model
    if not model.training:
        return _original_compute_losses(model, data, device, config, args, vis_save_path)
    tx3.install_hooks(inner)
    v4.install_v4_hooks(inner)
    tx3._CAPTURE.clear(); v4._STATE['outputs_main'] = {}
    v4._STATE['phase'] = 'main'
    try:
        losses = _original_compute_losses(model, data, device, config, args, vis_save_path)
    finally:
        v4._STATE['phase'] = None
    o = v4._STATE['outputs_main']
    T = inner._model.num_time_steps
    teacher = {k: v.detach().float() for k, v in v4._pack(inner, o['wp'], o['bev_raw'], o['head']).items()}   # exit T, detached
    target_point = data['target_point'].to(device, dtype=torch.float32)
    ego_waypoint = data['ego_waypoint'].to(device, dtype=torch.float32)
    ramp = min(1.0, (_EPOCH['e'] + 1) / max(1, _ARGS['kd_warmup']))
    w = dict(zip(config.detailed_losses, config.detailed_losses_weights))
    loss_wp, sums = 0.0, _SUMS['sum']
    for k in range(1, T):
        wk = _ARGS['exit_weight'] * k / T
        wp = exit_waypoints(inner, k, target_point)
        gt_term = torch.mean(torch.abs(wp - ego_waypoint))
        kd = torch.mean(torch.abs(wp.float() - teacher['wp'])) + _ARGS['speed_weight'] * torch.mean(
            torch.abs(v4._desired_speed(wp.float()) - v4._desired_speed(teacher['wp'])))
        loss_wp = loss_wp + wk * (w['loss_wp'] * gt_term + ramp * _ARGS['kd_wp'] * kd)
        with torch.no_grad():
            sums[f'exit{k}_wp'] += float(gt_term)
            sums[f'exit{k}_drift_cm'] += 100.0 * float(torch.linalg.norm(wp.float() - teacher['wp'], dim=-1).mean())
            speed = data['speed'].to(device, dtype=torch.float32).reshape(-1)
            brake = lambda p: (v4._desired_speed(p) < config.brake_speed) | (speed / v4._desired_speed(p).clamp_min(1e-6) > config.brake_ratio)
            sums[f'exit{k}_brake_agree'] += float((brake(wp.float()) == brake(teacher['wp'])).float().mean())
    j = random.randint(1, T - 1)   # time-step dropout: one random exit gets the perception losses
    out_j, gt_j = exit_perception(inner, data, device, j)
    terms = v4.kd_terms(dict(out_j, wp=teacher['wp']), teacher, _ARGS['tau'])   # wp terms are 0 here (waypoints done above)
    perception_kd = (w['loss_bev'] * terms['bev'] + w['loss_center_heatmap'] * terms['heat'] + w['loss_wh'] * terms['wh']
                     + w['loss_offset'] * terms['offset'] + w['loss_yaw_class'] * terms['yaw_class'] + w['loss_yaw_res'] * terms['yaw_res'])
    gt_det = sum(w[k] * v for k, v in gt_j.items() if k in w)
    losses = dict(losses)
    losses['loss_anytime_wp'] = loss_wp
    losses['loss_anytime_det'] = _ARGS['exit_weight'] * j / T * (gt_det + ramp * _ARGS['kd_perception'] * perception_kd)
    with torch.no_grad():
        sums[f'exit{j}_det_total'] += float(gt_det); sums[f'exit{j}_det_n'] += 1.0
    _SUMS['n'] += 1
    return losses


def engine_init_anytime(self, *args, **kwargs):
    _original_engine_init(self, *args, **kwargs)
    self.detailed_losses = list(self.detailed_losses) + [k for k in NEW_KEYS if k not in self.detailed_losses]
    for k in NEW_KEYS:
        self.detailed_weights[k] = 1.0   # the weights are inside the terms


def engine_train_anytime(self):
    _EPOCH['e'] = self.cur_epoch   # epochs already done (cur_epoch is incremented inside train)
    _SUMS['sum'].clear(); _SUMS['n'] = 0
    _original_engine_train(self)
    if self.writer is not None and _SUMS['n'] > 0:
        s, n = _SUMS['sum'], _SUMS['n']
        for key, value in s.items():
            if key.endswith('_det_total'):
                cnt = s[key.replace('_total', '_n')]
                self.writer.add_scalar(f'anytime/{key}', value / max(1.0, cnt), self.cur_epoch)
            elif not key.endswith('_det_n'):
                self.writer.add_scalar(f'anytime/{key}', value / n, self.cur_epoch)
        print(f'anytime epoch {self.cur_epoch}: ' + ', '.join(f'{k} {s[k] / n:.4f}' for k in sorted(s) if '_det' not in k), flush=True)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--exit_weight', type=float, default=1.0)
    parser.add_argument('--kd_wp', type=float, default=2.0)
    parser.add_argument('--kd_perception', type=float, default=1.0)
    parser.add_argument('--speed_weight', type=float, default=1.0)
    parser.add_argument('--kd_warmup', type=int, default=5)
    parser.add_argument('--kd_temperature', type=float, default=2.0)
    own, rest = parser.parse_known_args(sys.argv[1:])
    _ARGS.update(exit_weight=own.exit_weight, kd_wp=own.kd_wp, kd_perception=own.kd_perception, speed_weight=own.speed_weight,
                 kd_warmup=own.kd_warmup, tau=own.kd_temperature)
    v4._ARGS.update(speed_weight=own.speed_weight)   # used by v4 helpers
    sys.argv = [sys.argv[0]] + rest
    train.compute_losses = compute_losses_anytime
    train.Engine.__init__ = engine_init_anytime
    train.Engine.train = engine_train_anytime
    print(f'Anytime training: exits k=1..T-1 (waypoints every batch, detection / BEV for one random exit), weights k/T x '
          f'{own.exit_weight:g}, in-place KD waypoints x {own.kd_wp:g} / perception x {own.kd_perception:g} (warm-up '
          f'{own.kd_warmup} epochs), speed {own.speed_weight:g}', flush=True)
    train_encoder_ablation.main()


if __name__ == '__main__':
    main()
