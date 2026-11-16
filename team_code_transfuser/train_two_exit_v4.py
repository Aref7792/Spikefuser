"""
Two-exit training v4: anchored self-distillation (adaptive time steps; v3 = train_two_exit_v3.py).

v3 fine-tuned the whole network on L(T steps) + 1.0 * L(first K steps). The K-step exit learned, but the T-step network
drifted from the model it started from (same open-loop loss, worse closed loop). v4 keeps a FROZEN copy of the starting
model (the teacher, eval mode, no gradients) and trains the student (initialised from the same checkpoint) with

    L = L_gt(exit T)                                                     usual losses (logged under their usual names)
      + a * KD(exit T, teacher)                     loss_anchor          ANCHOR: the T-step outputs stay those of the teacher
      + w * [ L_gt(exit K) + KD_K(exit K, teacher) ]  loss_exit, loss_exit_kd   the K-step exit learns from the labels and
                                                                         from the teacher's T-step outputs
    and the gradient of the w-term into the shared backbone scaled by g (the exit heads get the full gradient).

KD(student, teacher), all outputs of the one pass (float32):
    waypoints L1 + speed L1 (desired speed of the agent's controller = 2 * |wp_0 - wp_1|, which decides throttle / brake),
    BEV and semantic: KL(teacher || student) per pixel at temperature tau, depth L1,
    detection: heatmap BCE against the teacher's probabilities minus the teacher's entropy (0 when equal), normalised by the
    teacher's soft object count; wh / offset / yaw residual L1 and yaw class KL weighted by the teacher heatmap.
    Weighted like the ground-truth losses (config.detailed_losses_weights, ls_seg / ls_depth). For the exit: waypoint and
    speed terms x --exit_kd_wp, perception terms x --exit_kd_perception.
NOTE (2026-10-22): for the transFuser backbone the agent drives with the waypoints only (submission_agent.py: control_pid,
brake when the desired speed < config.brake_speed or speed / desired > config.brake_ratio); the detections are not used for
control. Hence the weight on the waypoint / speed terms.

The exits are read out of the same T-step pass as in v3 (hooks of train_two_exit_v3: pooled per-step features -> waypoint
GRU; perception readouts with TimeMean over the first K steps, batch norm momentum 0).

Metrics (TensorBoard v4/*, rank 0's batches, against the teacher): waypoint drift of exit T and exit K (cm), agreement of the
controller's brake decision (exit T / exit K vs teacher), desired-speed error of exit K, all ground-truth exit-K losses and
the KD terms.
Noise floor (smoke test 2026-10-22, bit-shift model_41, 4 frames): the network is deterministic at a fixed precision (teacher
twice: 0), but a precision change alone (bf16 vs fp32, TF32 on / off) flips spikes and moves the waypoints by 3.4-3.9 cm
(anchor terms ~0.27 in total, mostly wh / heatmap). The student (train mode, with gradients) starts at this floor against
the teacher (no gradients): exit-T drift ~3 cm, loss_anchor ~0.3-0.4. Real drift = growth above it.

    --teacher_file  checkpoint of the teacher (required; normally the same as --load_file)
    --exit_time_steps K (2)  --exit_weight w (0.5)  --anchor_weight a (1.0)  --exit_grad_scale g (0.3)
    --exit_kd_wp (2.0)  --exit_kd_perception (1.0)  --speed_weight (1.0)  --kd_temperature tau (2.0)
Usage: same arguments as train_encoder_ablation.py plus the ones above (lr / epochs as usual, e.g. --resume_lr 5e-6 and
--schedule_reduce_epoch_01 for the last epoch at lr x 0.1).
"""

import argparse
import collections
import copy
import sys

import numpy as np
import torch
import torch.nn.functional as F

import train
import train_encoder_ablation
import train_two_exit_v3 as tx3   # TimeMean with an early exit (patched at import), capture hooks, _set_exit
import transfuser_fullsnn

_ARGS = {}
_STATE = {'phase': None, 'teacher': None, 'outputs_main': {}}
_SUMS = {'sum': collections.defaultdict(float), 'n': 0}
_V4_HOOKED = set()
_original_compute_losses = train.compute_losses
_original_engine_train = train.Engine.train
_original_engine_init = train.Engine.__init__
NEW_KEYS = ('loss_anchor', 'loss_exit', 'loss_exit_kd')
GT_KEYS = ('loss_wp', 'loss_bev', 'loss_depth', 'loss_semantic', 'loss_center_heatmap', 'loss_wh', 'loss_offset',
           'loss_yaw_class', 'loss_yaw_res')


# ---------------------------------------------------------------- outputs of the student's main (T-step) pass
def _main_hook(name):
    def hook(module, inputs, output):
        if _STATE['phase'] == 'main':
            _STATE['outputs_main'][name] = output
    return hook


def install_v4_hooks(inner):
    if id(inner) in _V4_HOOKED:
        return
    inner.pred_bev.register_forward_hook(_main_hook('bev_raw'))
    inner.head.register_forward_hook(_main_hook('head'))
    if inner.config.multitask:
        inner.seg_decoder.register_forward_hook(_main_hook('sem'))
        inner.depth_decoder.register_forward_hook(_main_hook('depth'))
    original_forward_gru = inner.forward_gru

    def forward_gru(z, target_point):
        out = original_forward_gru(z, target_point)
        if _STATE['phase'] == 'main':
            _STATE['outputs_main']['wp'] = out[0]
        return out
    inner.forward_gru = forward_gru   # instance attribute: LidarCenterNet.forward calls self.forward_gru
    _V4_HOOKED.add(id(inner))


def _bev_full(inner, bev_raw):
    c = inner.config
    return F.interpolate(bev_raw, (c.bev_resolution_height, c.bev_resolution_width), mode='bilinear', align_corners=True)


def _pack(inner, wp, bev_raw, head_out, sem=None, depth=None):
    """ dict of outputs; head_out = the 7 lists of LidarCenterNetHead.forward (one level). """
    out = dict(wp=wp, bev=_bev_full(inner, bev_raw), heat=head_out[0][0], wh=head_out[1][0], offset=head_out[2][0],
               yaw_class=head_out[3][0], yaw_res=head_out[4][0])
    if sem is not None:
        out['sem'], out['depth'] = sem, depth
    return out


# ---------------------------------------------------------------- teacher
def build_teacher(inner, path):
    """ Frozen copy of the student's architecture with the weights of `path` (before any hook is installed on the student). """
    teacher = copy.deepcopy(inner)
    for m in teacher.modules():
        m._forward_hooks.clear()
    state = torch.load(path, map_location='cpu')
    state = {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}
    print('teacher', path, teacher.load_state_dict(state, strict=True), flush=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


@torch.no_grad()
def teacher_outputs(teacher, data, device):
    teacher.eval()
    rgb = data['rgb'].to(device, dtype=torch.float32)
    lidar = data['lidar'].to(device, dtype=torch.float32)
    tpi = data['target_point_image'].to(device, dtype=torch.float32)
    target_point = data['target_point'].to(device, dtype=torch.float32)
    ego_vel = data['speed'].to(device, dtype=torch.float32).reshape(-1, 1)
    lidar_bev = torch.cat((lidar, tpi), dim=1) if teacher.use_target_point_image else lidar
    features, grid, fused = teacher._model(rgb, lidar_bev, ego_vel)
    wp = teacher.forward_gru(fused, target_point)[0]
    sem = teacher.seg_decoder(grid) if teacher.config.multitask else None
    depth = teacher.depth_decoder(grid) if teacher.config.multitask else None
    out = _pack(teacher, wp, teacher.pred_bev(features[0]), teacher.head([features[0]]), sem, depth)
    return {k: v.float() for k, v in out.items()}


# ---------------------------------------------------------------- distillation terms
def _desired_speed(wp):
    return 2.0 * torch.linalg.norm(wp[:, 0] - wp[:, 1], dim=-1)   # submission_agent / model.control_pid


def _kl_pixels(student_logits, teacher_logits, tau):
    log_ps = F.log_softmax(student_logits.float() / tau, dim=1)
    pt = F.softmax(teacher_logits / tau, dim=1)
    return (pt * (torch.log(pt.clamp_min(1e-8)) - log_ps)).sum(1).mean() * tau * tau


def kd_terms(s, t, tau):
    """ Distillation terms (unweighted) of the student outputs s against the teacher outputs t. """
    terms = {}
    terms['wp'] = torch.mean(torch.abs(s['wp'].float() - t['wp']))
    terms['speed'] = torch.mean(torch.abs(_desired_speed(s['wp'].float()) - _desired_speed(t['wp'])))
    terms['bev'] = _kl_pixels(s['bev'], t['bev'], tau)
    if 'sem' in s and 'sem' in t:
        terms['sem'] = _kl_pixels(s['sem'], t['sem'], tau)
        terms['depth'] = torch.mean(torch.abs(s['depth'].float() - t['depth']))
    p = s['heat'].float().clamp(1e-4, 1 - 1e-4)
    q = t['heat'].clamp(1e-4, 1 - 1e-4)
    bce = -(q * torch.log(p) + (1 - q) * torch.log(1 - p))
    entropy = -(q * torch.log(q) + (1 - q) * torch.log(1 - q))
    terms['heat'] = (bce - entropy).sum() / t['heat'].sum().clamp_min(1.0)
    mask = t['heat'].max(dim=1, keepdim=True)[0]   # where the teacher sees objects
    norm = mask.sum().clamp_min(1e-6)
    for key in ('wh', 'offset', 'yaw_res'):
        terms[key] = (mask * torch.abs(s[key].float() - t[key])).sum() / (norm * s[key].shape[1])
    log_ps = F.log_softmax(s['yaw_class'].float(), dim=1)
    pt = F.softmax(t['yaw_class'], dim=1)
    terms['yaw_class'] = (mask * (pt * (torch.log(pt.clamp_min(1e-8)) - log_ps)).sum(1, keepdim=True)).sum() / norm
    return terms


def weighted_kd(terms, config, wp_factor=1.0, perception_factor=1.0):
    """ KD terms weighted like the ground-truth losses (detailed_losses_weights; ls_seg / ls_depth for semantic / depth). """
    w = dict(zip(config.detailed_losses, config.detailed_losses_weights))
    total = wp_factor * (w['loss_wp'] * terms['wp'] + _ARGS['speed_weight'] * terms['speed'])
    perception = w['loss_bev'] * terms['bev']
    if 'sem' in terms:
        perception = perception + w['loss_semantic'] * config.ls_seg * terms['sem'] + w['loss_depth'] * config.ls_depth * terms['depth']
    perception = perception + w['loss_center_heatmap'] * terms['heat'] + w['loss_wh'] * terms['wh'] + w['loss_offset'] * terms['offset'] \
        + w['loss_yaw_class'] * terms['yaw_class'] + w['loss_yaw_res'] * terms['yaw_res']
    return total + perception_factor * perception


def _scale_grad(x, g):
    """ Same value, gradient x g (g = 1: unchanged, g = 0: detached). """
    return x if g == 1.0 else x.detach() + g * (x - x.detach())


# ---------------------------------------------------------------- the early exit
def exit_outputs_and_losses(inner, data, device, K, g):
    """ Exit-K outputs and ground-truth losses from the backbone outputs captured in the main pass (as v3), with the
    gradient into the backbone scaled by g. """
    config = inner.config
    T = inner._model.num_time_steps
    cap = tx3._CAPTURE
    target_point = data['target_point'].to(device, dtype=torch.float32)
    ego_waypoint = data['ego_waypoint'].to(device, dtype=torch.float32)
    bev = data['bev'].to(device, dtype=torch.long)
    label = data['label'].to(device, dtype=torch.float32)
    losses = {}
    fused = _scale_grad(cap['image'] + cap['lidar'], g)
    fused = fused.view(T, fused.shape[0] // T, -1)[:K].mean(0)
    pred_wp = inner.forward_gru(fused, target_point)[0]
    losses['loss_wp'] = torch.mean(torch.abs(pred_wp - ego_waypoint))
    momenta = {}
    for m in inner.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            momenta[m] = m.momentum; m.momentum = 0.0
    tx3._set_exit(inner, K)
    try:
        features0, grid = _scale_grad(cap['features0'], g), _scale_grad(cap['grid'], g)
        bev_raw = inner.pred_bev(features0)
        pred_bev = _bev_full(inner, bev_raw)
        weight = torch.from_numpy(np.array([1., 1., 3.])).to(dtype=torch.float32, device=pred_bev.device)
        losses['loss_bev'] = F.cross_entropy(pred_bev, bev, weight=weight).mean()
        preds = inner.head([features0])
        gt_labels = torch.zeros_like(label[:, :, 0])
        gt_bboxes_ignore = label.sum(dim=-1) == 0.
        losses.update(inner.head.loss(preds[0], preds[1], preds[2], preds[3], preds[4], preds[5], preds[6],
                                      [label], gt_labels=[gt_labels], gt_bboxes_ignore=[gt_bboxes_ignore], img_metas=None))
        sem = depth_pred = None
        if config.multitask:
            depth = data['depth'].to(device, dtype=torch.float32)
            semantic = data['semantic'].squeeze(1).to(device, dtype=torch.long)
            sem, depth_pred = inner.seg_decoder(grid), inner.depth_decoder(grid)
            losses['loss_semantic'] = config.ls_seg * F.cross_entropy(sem, semantic).mean()
            losses['loss_depth'] = config.ls_depth * F.l1_loss(depth_pred, depth).mean()
    finally:
        tx3._set_exit(inner, None)
        for m, momentum in momenta.items():
            m.momentum = momentum
    return _pack(inner, pred_wp, bev_raw, preds, sem, depth_pred), losses


@torch.no_grad()
def _metrics(out_T, out_K, t, speed, config):
    """ Driving-relevant agreement with the teacher (the agent's controller decides throttle / brake from the waypoints). """
    def brake(wp):
        desired = _desired_speed(wp.float())
        return (desired < config.brake_speed) | (speed / desired.clamp_min(1e-6) > config.brake_ratio)
    bt = brake(t['wp'])
    m = {'brake_agree_exitT': float((brake(out_T['wp']) == bt).float().mean()),
         'brake_agree_exitK': float((brake(out_K['wp']) == bt).float().mean()),
         'teacher_brake_frac': float(bt.float().mean())}
    for name, o in (('exitT', out_T), ('exitK', out_K)):
        m[f'wp_drift_cm_{name}'] = 100.0 * float(torch.linalg.norm(o['wp'].float() - t['wp'], dim=-1).mean())
        m[f'speed_err_{name}'] = float(torch.abs(_desired_speed(o['wp'].float()) - _desired_speed(t['wp'])).mean())
    return m


# ---------------------------------------------------------------- training step
def compute_losses_v4(model, data, device, config, args, vis_save_path):
    inner = model.module if hasattr(model, 'module') else model
    if not model.training:
        return _original_compute_losses(model, data, device, config, args, vis_save_path)
    if _STATE['teacher'] is None:
        _STATE['teacher'] = build_teacher(inner, _ARGS['teacher_file'])   # before the hooks: the copy has none
    tx3.install_hooks(inner)
    install_v4_hooks(inner)
    teacher_out = teacher_outputs(_STATE['teacher'], data, device)

    tx3._CAPTURE.clear(); _STATE['outputs_main'] = {}
    _STATE['phase'] = 'main'
    try:
        losses = _original_compute_losses(model, data, device, config, args, vis_save_path)
    finally:
        _STATE['phase'] = None
    o = _STATE['outputs_main']
    out_T = _pack(inner, o['wp'], o['bev_raw'], o['head'], o.get('sem'), o.get('depth'))
    out_K, exit_losses = exit_outputs_and_losses(inner, data, device, _ARGS['K'], _ARGS['grad_scale'])

    kd_T = kd_terms(out_T, teacher_out, _ARGS['tau'])
    kd_K = kd_terms(out_K, teacher_out, _ARGS['tau'])
    w = dict(zip(config.detailed_losses, config.detailed_losses_weights))
    loss_exit_gt = sum(w[k] * v for k, v in exit_losses.items() if k in w)
    losses = {k: v for k, v in losses.items()}
    losses['loss_anchor'] = _ARGS['anchor_weight'] * weighted_kd(kd_T, config)
    losses['loss_exit'] = _ARGS['exit_weight'] * loss_exit_gt
    losses['loss_exit_kd'] = _ARGS['exit_weight'] * weighted_kd(kd_K, config, _ARGS['kd_wp'], _ARGS['kd_perception'])

    speed = data['speed'].to(device, dtype=torch.float32).reshape(-1)
    sums = _SUMS['sum']
    for k, v in exit_losses.items():
        sums[f'exit{_ARGS["K"]}_{k}'] += float(v.detach())
    for k, v in kd_T.items():
        sums[f'anchor_{k}'] += float(v.detach())
    for k, v in kd_K.items():
        sums[f'kd{_ARGS["K"]}_{k}'] += float(v.detach())
    for k, v in _metrics(out_T, out_K, teacher_out, speed, config).items():
        sums[k] += v
    sums['gt_exitT_total'] += float(sum(w[k] * losses[k].detach() for k in GT_KEYS if k in losses and k in w))
    sums[f'gt_exit{_ARGS["K"]}_total'] += float(loss_exit_gt.detach())
    _SUMS['n'] += 1
    return losses


def engine_init_v4(self, *args, **kwargs):
    _original_engine_init(self, *args, **kwargs)
    self.detailed_losses = list(self.detailed_losses) + [k for k in NEW_KEYS if k not in self.detailed_losses]
    for k in NEW_KEYS:
        self.detailed_weights[k] = 1.0   # the factors a and w are inside the terms


def engine_train_v4(self):
    _SUMS['sum'].clear(); _SUMS['n'] = 0
    _original_engine_train(self)
    if self.writer is not None and _SUMS['n'] > 0:
        for key, value in _SUMS['sum'].items():
            self.writer.add_scalar(f'v4/{key}', value / _SUMS['n'], self.cur_epoch)
        print(f'v4 epoch {self.cur_epoch}: ' + ', '.join(f'{k} {_SUMS["sum"][k] / _SUMS["n"]:.4f}' for k in
              ('gt_exitT_total', f'gt_exit{_ARGS["K"]}_total', 'wp_drift_cm_exitT', 'wp_drift_cm_exitK', 'brake_agree_exitT',
               'brake_agree_exitK', 'speed_err_exitK')), flush=True)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--teacher_file', type=str, required=True)
    parser.add_argument('--exit_time_steps', type=int, default=2)
    parser.add_argument('--exit_weight', type=float, default=0.5)
    parser.add_argument('--anchor_weight', type=float, default=1.0)
    parser.add_argument('--exit_grad_scale', type=float, default=0.3)
    parser.add_argument('--exit_kd_wp', type=float, default=2.0)
    parser.add_argument('--exit_kd_perception', type=float, default=1.0)
    parser.add_argument('--speed_weight', type=float, default=1.0)
    parser.add_argument('--kd_temperature', type=float, default=2.0)
    own, rest = parser.parse_known_args(sys.argv[1:])
    assert own.exit_time_steps >= 1 and 0.0 <= own.exit_grad_scale <= 1.0
    _ARGS.update(teacher_file=own.teacher_file, K=own.exit_time_steps, exit_weight=own.exit_weight, anchor_weight=own.anchor_weight,
                 grad_scale=own.exit_grad_scale, kd_wp=own.exit_kd_wp, kd_perception=own.exit_kd_perception,
                 speed_weight=own.speed_weight, tau=own.kd_temperature)
    sys.argv = [sys.argv[0]] + rest
    train.compute_losses = compute_losses_v4
    train.Engine.__init__ = engine_init_v4
    train.Engine.train = engine_train_v4
    print(f'Two-exit v4 (anchored self-distillation): teacher {own.teacher_file}, K={own.exit_time_steps}, exit weight '
          f'{own.exit_weight:g}, anchor {own.anchor_weight:g}, exit gradient into the backbone x {own.exit_grad_scale:g}, '
          f'exit KD waypoints x {own.exit_kd_wp:g} / perception x {own.exit_kd_perception:g}, speed {own.speed_weight:g}, '
          f'tau {own.kd_temperature:g}', flush=True)
    train_encoder_ablation.main()


if __name__ == '__main__':
    main()
