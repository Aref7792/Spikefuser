"""
Closed-loop model server for the two-exit spiking TransFuser (train_two_exit_v3.py) with adaptive time steps.

model_server.py, but forward_ego of every network reads both exits out of ONE T-step pass (eval mode; the network is causal
in time, so the first K steps are exactly a K-step run, as in train_two_exit_v3.py): waypoints of exit 1 / K / T (pooled
features averaged over the first k steps -> GRU), detections of exit K and T (readout TimeMean limited to the first K steps).
A policy chooses per frame which outputs drive the car; the time steps the adaptive model would need (K, or T if it
continues) are counted. This is an accuracy simulation of a true early exit (the outputs are identical); the time is not.

adaptive.json in the configuration folder (without it: plain model_server.py behaviour):
    {"mode": "rule" | "gate" | "fixed_T" | "fixed_K", "K": 2, "hold_frames": 10,
     "rule": {StopRuleConfig fields of adaptive_policy.py},                         (mode rule)
     "gate_file": ".pt of adaptive_gate_train.py", "gate": "change", "threshold": t, "safety": true,   (mode gate)
     "forward_axis": 0}
Statistics per route (frames, frames with all T steps, mean time steps, rules fired) -> $ADAPTIVE_STATS (json lines).
Usage: CUDA_VISIBLE_DEVICES=3 ADAPTIVE_STATS=stats.jsonl python model_server_adaptive_v3.py --port 6000
"""

import argparse
import json
import os
import time
from multiprocessing.connection import Listener

import numpy as np
import torch

import adaptive_gate as ag
import adaptive_policy as ap
import model_server as ms
import train_two_exit_v3 as tx3


class TwoExitNet(object):
    """ Wraps a LidarCenterNet: adaptive forward_ego, everything else is the network's. """

    def __init__(self, net, settings):
        self.net, self.settings = net, settings
        self.mode = settings.get('mode', 'rule')
        self.K = int(settings.get('K', 2))
        self.T = net._model.num_time_steps
        self.forward_axis = int(settings.get('forward_axis', 0))
        self.cfg = ap.StopRuleConfig(**settings.get('rule', {}))
        self.cfg.hold_frames = int(settings.get('hold_frames', 10))
        self.gate = None
        if self.mode == 'gate':
            saved = torch.load(settings['gate_file'], map_location='cpu')
            self.gate = ag.Gate(saved['dim']).to(net.device)
            self.gate.load_state_dict(saved['gates'][settings.get('gate', 'change')])
            self.threshold = float(settings['threshold'])
        tx3.install_hooks(net)
        self.reset()

    def reset(self):
        self.frames, self.full, self.hold, self.rule_counts = 0, 0, 0, {}

    def __getattr__(self, name):
        return getattr(self.net, name)

    def _boxes(self, preds):
        net = self.net
        results = net.head.get_bboxes(*[p.float() if torch.is_tensor(p) else [q.float() for q in p] for p in preds])
        bboxes, _ = results[0]
        bboxes = bboxes[bboxes[:, -1] > net.config.bb_confidence_threshold]
        return [net.get_bbox_local_metric(b) for b in bboxes.detach().cpu().numpy()]

    def _decide(self, wp1, wpk, boxes_k, fused_k, target_point, ego_vel):
        """ True = continue to all T steps. """
        if self.mode in ('fixed_T', 'fixed_K'):
            return self.mode == 'fixed_T'
        det = np.array([(np.linalg.norm(np.asarray(b[0])[4][:2]), float(b[2]), float(b[1])) for b in boxes_k], np.float32).reshape(-1, 3)
        speed = float(ego_vel.reshape(-1)[0])
        tp = target_point[0].float().cpu().numpy()
        if self.mode == 'rule':
            info = ap.FrameInfo(wp_exit1=wp1, wp_exitk=wpk, det_dist=det[:, 0], det_conf=det[:, 1], det_brake=det[:, 2],
                                target_angle_deg=ap.target_angle_deg(tp, self.forward_axis), speed_mps=speed)
            flags = ap.rule_flags(info, self.cfg)
            fired = any(flags.values())
        else:   # learned gate (+ safety override)
            dets = [det[:, [0, 1, 2]]]
            exits = dict(wp1=wp1[None], wpk=wpk[None], fused_k=fused_k[None], dets=dets)
            x = ag.gate_features(exits, np.array([speed]), tp[None], self.forward_axis)
            score = float(self.gate.score(x)[0])
            flags = {'gate': score > self.threshold}
            if self.settings.get('safety', True):
                valid = det[:, 1] > ag.DET_CONF
                flags['safety'] = bool(np.any(det[valid, 0] < 6.0) or np.any((det[valid, 2] > 0) & (det[valid, 0] < 15.0)))
            fired = any(flags.values())
        for rule, f in flags.items():
            self.rule_counts[rule] = self.rule_counts.get(rule, 0) + int(f)
        full = fired or self.hold > 0
        self.hold = self.cfg.hold_frames if fired else max(0, self.hold - 1)
        return full

    @torch.no_grad()
    def forward_ego(self, rgb, lidar_bev, target_point, target_point_image, ego_vel, *args, **kwargs):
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
            wp_k = net.forward_gru(fused_k, target_point)[0]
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
        net.i += 1
        self.frames += 1
        self.full += int(full)
        if full:
            return wp_full, self._boxes(preds_full)
        return wp_k, boxes_k

    def stats(self):
        mean_T = self.K + (self.T - self.K) * self.full / max(1, self.frames)
        return dict(mode=self.mode, frames=self.frames, full=self.full, mean_T=round(mean_T, 4), rules=self.rule_counts)


def serve(port, stats_path):
    device = 'cuda'
    listener = Listener(('localhost', port), authkey=ms.AUTHKEY)
    print(f'model server (two-exit, adaptive time steps) listening on localhost:{port}', flush=True)
    cache, route = {}, 0

    def dump(nets, conf_dir):
        if stats_path and nets and isinstance(nets[0], TwoExitNet) and nets[0].frames > 0:
            with open(stats_path, 'a') as f:
                f.write(json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), conf=conf_dir, route=route, **nets[0].stats())) + '\n')

    while True:
        conn = listener.accept()
        nets, conf_dir = None, None
        try:
            while True:
                message = conn.recv()
                if message[0] == 'setup':
                    dump(nets, conf_dir)
                    conf_dir = message[1]
                    if conf_dir not in cache:
                        nets = ms.build_nets(conf_dir, device)
                        settings_file = os.path.join(conf_dir, 'adaptive.json')
                        if os.path.exists(settings_file):
                            settings = json.load(open(settings_file))
                            nets = [TwoExitNet(net, settings) for net in nets]
                            print(f'two-exit adaptive: mode {nets[0].mode}, K={nets[0].K} of T={nets[0].T}, settings {settings}', flush=True)
                        cache[conf_dir] = nets
                    nets = cache[conf_dir]
                    for net in nets:   # a new route: fresh controller state, as a newly built agent
                        net.turn_controller.__init__(K_P=net.config.turn_KP, K_I=net.config.turn_KI, K_D=net.config.turn_KD, n=net.config.turn_n)
                        net.speed_controller.__init__(K_P=net.config.speed_KP, K_I=net.config.speed_KI, K_D=net.config.speed_KD, n=net.config.speed_n)
                        if isinstance(net, TwoExitNet):
                            net.reset(); net.net.i = 0
                        else:
                            net.i = 0
                    route += 1
                    conn.send(len(nets))
                elif message[0] == 'call':
                    _, i, method, args, kwargs = message
                    with torch.inference_mode():
                        result = getattr(nets[i], method)(*ms.decode(args, device), **ms.decode(kwargs, device))
                    conn.send(ms.encode(result))
                elif message[0] == 'close':
                    break
        except EOFError:
            pass
        finally:
            dump(nets, conf_dir)
            if nets:
                for net in nets:
                    if isinstance(net, TwoExitNet):
                        net.reset()
            conn.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=6000)
    serve(parser.parse_args().port, os.environ.get('ADAPTIVE_STATS'))
