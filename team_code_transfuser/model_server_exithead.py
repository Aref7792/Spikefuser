"""
Closed-loop model server for a FROZEN base network with a separate early-exit waypoint head (exit_head.py, trained by
logs/queue/train_exit_head.py; user request 2026-10-26).

model_server_adaptive_v3.py, except that the K-step waypoints come from the separate head instead of the base's own GRU:
the T-step path (waypoints and detections) is exactly the base model. adaptive.json in the configuration folder:
    {"mode": "rule" | "fixed_T" | "fixed_K", "K": 2, "hold_frames": 10, "rule": {...}, "forward_axis": 0,
     "exit_head": "/path/to/<run>_ep<E>_K<K>_head.pt"}                                         (required)
Statistics per route -> $ADAPTIVE_STATS as model_server_adaptive_v3.py.
Usage: CUDA_VISIBLE_DEVICES=5 ADAPTIVE_STATS=stats.jsonl python model_server_exithead.py --port 6000
"""

import argparse
import json
import os
import time
from multiprocessing.connection import Listener

import torch

import model_server as ms
import model_server_adaptive_v3 as v3
import train_two_exit_v3 as tx3
from exit_head import ExitHead


class ExitHeadNet(v3.TwoExitNet):
    def __init__(self, net, settings):
        super().__init__(net, settings)
        self.exit_head = ExitHead(net).to(net.device).eval()
        self.exit_head.load_state_dict(torch.load(settings['exit_head'], map_location=net.device))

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
            wp_k = self.exit_head(fused_k, target_point)                        # the separate head (only change)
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


def serve(port, stats_path):   # = model_server_adaptive_v3.serve with ExitHeadNet
    device = 'cuda'
    listener = Listener(('localhost', port), authkey=ms.AUTHKEY)
    print(f'model server (frozen base + separate exit head, adaptive time steps) listening on localhost:{port}', flush=True)
    cache, route = {}, 0

    def dump(nets, conf_dir):
        if stats_path and nets and isinstance(nets[0], ExitHeadNet) and nets[0].frames > 0:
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
                        settings = json.load(open(os.path.join(conf_dir, 'adaptive.json')))
                        nets = [ExitHeadNet(net, settings) for net in nets]
                        print(f'exit head: mode {nets[0].mode}, K={nets[0].K} of T={nets[0].T}, settings {settings}', flush=True)
                        cache[conf_dir] = nets
                    nets = cache[conf_dir]
                    for net in nets:
                        net.turn_controller.__init__(K_P=net.config.turn_KP, K_I=net.config.turn_KI, K_D=net.config.turn_KD, n=net.config.turn_n)
                        net.speed_controller.__init__(K_P=net.config.speed_KP, K_I=net.config.speed_KI, K_D=net.config.speed_KD, n=net.config.speed_n)
                        net.reset(); net.net.i = 0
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
                    net.reset()
            conn.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=6000)
    serve(parser.parse_args().port, os.environ.get('ADAPTIVE_STATS'))
