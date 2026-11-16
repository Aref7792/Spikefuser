"""
Model server for the CARLA closed-loop evaluation (Python 3.10 / tfuse environment, GPU).

CARLA 0.9.10.1's Python client only exists for Python 3.7, the models need the Python 3.10 environment. The leaderboard and
the agent (submission_agent_bridge.BridgeAgent, Python 3.7) run with CARLA; only the networks run here. The agent connects
over a local socket (multiprocessing.connection) and sends:
    ('setup', conf_dir)                      -> builds the networks of conf_dir (every *.pth, the ensemble of submission_agent.py)
                                                with the settings of args.txt and ablation.json; returns the number of networks
    ('call', i, method, args, kwargs)        -> network i: forward_ego / control_pid; returns the result
    ('close',)                               -> ends the connection (the server waits for the next agent)
Tensors are sent as numpy arrays (('__tensor__', array)) and moved to / from the GPU here.

Usage: CUDA_VISIBLE_DEVICES=4 python model_server.py --port 6000
"""

import argparse
import json
import os
from multiprocessing.connection import Listener

import numpy as np
import torch

from config import GlobalConfig
from model import LidarCenterNet

AUTHKEY = b'transfuser-bridge'


def encode(x):
    if isinstance(x, torch.Tensor):
        return ('__tensor__', x.detach().cpu().numpy())
    if isinstance(x, (list, tuple)):
        return type(x)(encode(v) for v in x)
    if isinstance(x, dict):
        return {k: encode(v) for k, v in x.items()}
    return x


def decode(x, device):
    if isinstance(x, tuple) and len(x) == 2 and isinstance(x[0], str) and x[0] == '__tensor__':
        return torch.from_numpy(np.ascontiguousarray(x[1])).to(device)
    if isinstance(x, (list, tuple)):
        return type(x)(decode(v, device) for v in x)
    if isinstance(x, dict):
        return {k: decode(v, device) for k, v in x.items()}
    return x


def build_config(conf_dir):
    """ GlobalConfig as submission_agent.HybridAgent.setup, plus the options of ablation.json (transfuser_fullsnn), as eval_run.py. """
    args = json.load(open(os.path.join(conf_dir, 'args.txt')))
    config = GlobalConfig(setting='eval')
    if 'sync_batch_norm' in args:
        config.sync_batch_norm = bool(args['sync_batch_norm'])
    if 'use_point_pillars' in args:
        config.use_point_pillars = args['use_point_pillars']
    if 'n_layer' in args:
        config.n_layer = args['n_layer']
    if 'use_target_point_image' in args:
        config.use_target_point_image = bool(args['use_target_point_image'])
    if 'transfuser_module' in args:
        config.transfuser_module = args['transfuser_module']
    if 'snn_topdown_upsample' in args:
        config.snn_topdown_upsample = args['snn_topdown_upsample']
    ablation_file = os.path.join(conf_dir, 'ablation.json')
    if os.path.exists(ablation_file):
        names = {'input_encoding': 'snn_input_encoding', 'snn_dropout': None}   # dropout: inactive in eval mode
        for k, v in json.load(open(ablation_file)).items():
            if names.get(k, k) is not None:
                setattr(config, names.get(k, k), v)
        for k in ['fuzzy_learnable', 'fuzzy_spikes', 'snn_decoders', 'snn_image_encoder', 'snn_lidar_encoder']:   # stored as 0 / 1
            if hasattr(config, k):
                setattr(config, k, bool(getattr(config, k)))
        if isinstance(getattr(config, 'fuzzy_lidar_centers', None), str):
            config.fuzzy_lidar_centers = tuple(float(v) for v in config.fuzzy_lidar_centers.split(','))
    use_velocity = bool(args['use_velocity']) if 'use_velocity' in args else True
    return (config, args.get('backbone', 'transFuser'), args.get('image_architecture', 'resnet34'),
            args.get('lidar_architecture', 'resnet18'), use_velocity)


def build_nets(conf_dir, device):
    """ The networks of submission_agent.HybridAgent.setup (every *.pth of conf_dir, in os.listdir order). """
    config, backbone, image_architecture, lidar_architecture, use_velocity = build_config(conf_dir)
    nets = []
    for file in os.listdir(conf_dir):
        if file.endswith('.pth'):
            net = LidarCenterNet(config, device, backbone, image_architecture, lidar_architecture, use_velocity)
            if config.sync_batch_norm:
                net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(net)
            state_dict = torch.load(os.path.join(conf_dir, file), map_location=device)
            state_dict = {k[7:]: v for k, v in state_dict.items()}   # removes 'module.' of the DDP training
            print(f'{file}: {net.load_state_dict(state_dict, strict=False)}', flush=True)
            net.to(device)
            net.eval()
            nets.append(net)
    print(f'built {len(nets)} network(s) from {conf_dir} (module {getattr(config, "transfuser_module", "transfuser")})', flush=True)
    return nets


def serve(port):
    device = 'cuda'
    listener = Listener(('localhost', port), authkey=AUTHKEY)
    print(f'model server listening on localhost:{port}', flush=True)
    cache = {}   # conf_dir -> networks (rebuilt PID controllers for every new route, see 'setup')
    while True:
        conn = listener.accept()
        nets = None
        try:
            while True:
                message = conn.recv()
                if message[0] == 'setup':
                    conf_dir = message[1]
                    if conf_dir not in cache:
                        cache[conf_dir] = build_nets(conf_dir, device)
                    nets = cache[conf_dir]
                    for net in nets:   # a new route: fresh controller state, as a newly built agent
                        net.turn_controller.__init__(K_P=net.config.turn_KP, K_I=net.config.turn_KI, K_D=net.config.turn_KD, n=net.config.turn_n)
                        net.speed_controller.__init__(K_P=net.config.speed_KP, K_I=net.config.speed_KI, K_D=net.config.speed_KD, n=net.config.speed_n)
                        net.i = 0
                    conn.send(len(nets))
                elif message[0] == 'call':
                    _, i, method, args, kwargs = message
                    with torch.inference_mode():
                        result = getattr(nets[i], method)(*decode(args, device), **decode(kwargs, device))
                    conn.send(encode(result))
                elif message[0] == 'close':
                    break
        except EOFError:
            pass
        finally:
            conn.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=6000)
    serve(parser.parse_args().port)
