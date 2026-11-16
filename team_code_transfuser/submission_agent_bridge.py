"""
submission_agent.HybridAgent for the CARLA 0.9.10.1 leaderboard in Python 3.7, with the networks in a model server
(model_server.py, Python 3.10 / tfuse, GPU). Everything except the networks is submission_agent.py unchanged (sensors, route
planner, GPS filter, LiDAR safety check with carla geometry, creep / stuck logic, PID through the server's networks).

Here (no GPU, CPU torch): tensors that submission_agent.py moves to 'cuda' stay on the CPU; every network is a NetProxy that
sends forward_ego / control_pid to the server. The server address: MODEL_SERVER_PORT (default 6000) on localhost.
TEAM_CONFIG / --agent-config: the folder with args.txt, ablation.json (optional) and the checkpoint(s) *.pth, as submission_agent.py.
"""

import os
import sys
import types
from multiprocessing.connection import Client

import numpy as np
import torch

# submission_agent imports model.LidarCenterNet (the networks need Python 3.10): here a factory of NetProxy
_model_stub = types.ModuleType('model')
sys.modules.setdefault('model', _model_stub)

AUTHKEY = b'transfuser-bridge'

# tensors stay on the CPU in this process ('cuda' -> 'cpu'); the server moves them to its GPU
_tensor_to = torch.Tensor.to


def _cpu_to(self, *args, **kwargs):
    args = tuple('cpu' if (isinstance(a, str) and a.startswith('cuda')) or (isinstance(a, torch.device) and a.type == 'cuda') else a for a in args)
    if 'device' in kwargs and str(kwargs['device']).startswith('cuda'):
        kwargs['device'] = 'cpu'
    return _tensor_to(self, *args, **kwargs)


torch.Tensor.to = _cpu_to


def encode(x):
    if isinstance(x, torch.Tensor):
        return ('__tensor__', x.detach().cpu().numpy())
    if isinstance(x, (list, tuple)):
        return type(x)(encode(v) for v in x)
    if isinstance(x, dict):
        return {k: encode(v) for k, v in x.items()}
    return x


def decode(x):
    if isinstance(x, tuple) and len(x) == 2 and isinstance(x[0], str) and x[0] == '__tensor__':
        return torch.from_numpy(np.ascontiguousarray(x[1]))
    if isinstance(x, (list, tuple)):
        return type(x)(decode(v) for v in x)
    if isinstance(x, dict):
        return {k: decode(v) for k, v in x.items()}
    return x


class NetProxy(object):
    """ Network i of the model server. Only the methods submission_agent.py calls on its networks. """
    connection = None
    count = 0

    def __init__(self, *args, **kwargs):
        self.index = NetProxy.count
        NetProxy.count += 1

    def _call(self, method, *args, **kwargs):
        NetProxy.connection.send(('call', self.index, method, encode(args), encode(kwargs)))
        return decode(NetProxy.connection.recv())

    def forward_ego(self, *args, **kwargs):
        return self._call('forward_ego', *args, **kwargs)

    def control_pid(self, *args, **kwargs):
        return self._call('control_pid', *args, **kwargs)

    # loading is done by the server
    def load_state_dict(self, *args, **kwargs):
        return None

    def cuda(self, *args, **kwargs):
        return self

    def eval(self):
        return self


_model_stub.LidarCenterNet = NetProxy

import submission_agent   # noqa: E402  (after the stubs)


def get_entry_point():
    return 'BridgeAgent'


class BridgeAgent(submission_agent.HybridAgent):
    def setup(self, path_to_conf_file, route_index=None):
        if NetProxy.connection is not None:
            try:
                NetProxy.connection.send(('close',)); NetProxy.connection.close()
            except Exception:
                pass
        NetProxy.connection = Client(('localhost', int(os.environ.get('MODEL_SERVER_PORT', '6000'))), authkey=AUTHKEY)
        NetProxy.count = 0
        torch_load = torch.load
        torch.load = lambda *args, **kwargs: {}   # the checkpoints are loaded by the server
        try:
            super().setup(path_to_conf_file, route_index)
        finally:
            torch.load = torch_load
        NetProxy.connection.send(('setup', os.path.abspath(path_to_conf_file)))
        server_count = NetProxy.connection.recv()
        assert server_count == len(self.nets), f'model server built {server_count} networks, the agent expects {len(self.nets)}'

    def destroy(self):
        if NetProxy.connection is not None:
            try:
                NetProxy.connection.send(('close',)); NetProxy.connection.close()
            except Exception:
                pass
            NetProxy.connection = None
        super().destroy()
