"""
[SpikeFuser release copy: paths from $SPIKEFUSER_LOGS (default ./logs) and $SPIKEFUSER_DATA (default ./data).]

Feature cache for the separate early-exit head (team_code_transfuser/exit_head.py): the FROZEN base network (eval mode, fp32
as the closed loop) runs one T-step pass per batch over the whole training set (no augmentation) and stores per frame
  fused_k  : fused features averaged over the first K steps (input of the exit head)
  wp_T     : the base's own T-step waypoints (distillation target)
  wp_gt, target_point, speed, route (route folder id, for a route-wise validation split)
    cache_exit_features.py RUN EPOCH K SHARD NSHARDS   -> logs/exit_head/<RUN>_ep<EPOCH>_K<K>_s<SHARD>of<NSHARDS>.pt
"""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'team_code_transfuser'))
from torch.utils.data import DataLoader, Subset
from config import GlobalConfig
from data import CARLA_Data
import model as model_module
import train_two_exit_v3 as tx3

L = os.environ.get('SPIKEFUSER_LOGS', 'logs').rstrip('/') + '/'; OUT = L + 'exit_head/'; os.makedirs(OUT, exist_ok=True); dev = torch.device('cuda:0')
run, ep, K, shard, nshards = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
args = json.load(open(L + run + '/args.txt')); abl = json.load(open(L + run + '/ablation.json'))
c = GlobalConfig(root_dir=os.environ.get('SPIKEFUSER_DATA', 'data'), setting='all'); c.n_layer = args.get('n_layer', 4); c.use_target_point_image = True
c.backbone = 'transFuser'; c.transfuser_module = args['transfuser_module']; c.augment = False
c.snn_topdown_upsample = args.get('snn_topdown_upsample', 'nearest')
names = {'input_encoding': 'snn_input_encoding', 'snn_dropout': None}
for k, v in abl.items():
    if names.get(k, k) is not None:
        setattr(c, names.get(k, k), v)
for k in ['fuzzy_learnable', 'fuzzy_spikes', 'snn_decoders', 'snn_image_encoder', 'snn_lidar_encoder']:
    if hasattr(c, k):
        setattr(c, k, bool(getattr(c, k)))
ds = CARLA_Data(root=c.train_data, config=c)
idx = np.arange(shard, len(ds), nshards)
route_names = sorted({ds.images[i][0].decode().split('/rgb/')[0] for i in range(len(ds))})
route_id = {r: j for j, r in enumerate(route_names)}
m = model_module.LidarCenterNet(c, dev, 'transFuser', args['image_architecture'], args['lidar_architecture'], False)
print(m.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in torch.load(f'{L}{run}/model_{ep}.pth', map_location='cpu').items()}, strict=True), flush=True)
m.eval(); tx3.install_hooks(m); T = m._model.num_time_steps
loader = DataLoader(Subset(ds, idx), batch_size=48, shuffle=False, num_workers=24, pin_memory=True)
rec = {k: [] for k in ('fused_k', 'wp_T', 'wp_gt', 'target_point', 'speed')}
with torch.no_grad():
    for bi, b in enumerate(loader):
        tx3._CAPTURE.clear()
        rgb = b['rgb'].to(dev).float(); lidar = torch.cat((b['lidar'].to(dev).float(), b['target_point_image'].to(dev).float()), 1)
        tp = b['target_point'].to(dev).float()
        features, grid, fused = m._model(rgb, lidar, b['speed'].to(dev).float().reshape(-1, 1))
        wp_T = m.forward_gru(fused, tp)[0]
        f = (tx3._CAPTURE['image'] + tx3._CAPTURE['lidar']).float()
        rec['fused_k'].append(f.view(T, f.shape[0] // T, -1)[:K].mean(0).half().cpu())
        rec['wp_T'].append(wp_T.cpu()); rec['wp_gt'].append(b['ego_waypoint'].float()); rec['target_point'].append(b['target_point'].float())
        rec['speed'].append(b['speed'].float().reshape(-1))
        if bi % 200 == 0:
            print(f'batch {bi + 1}/{len(loader)}', flush=True)
data = {k: torch.cat(v) for k, v in rec.items()}
data['route'] = torch.tensor([route_id[ds.images[i][0].decode().split('/rgb/')[0]] for i in idx])
data['index'] = torch.tensor(idx)
out = f'{OUT}{run}_ep{ep}_K{K}_s{shard}of{nshards}.pt'
torch.save(data, out)
print('saved', out, {k: tuple(v.shape) for k, v in data.items()})
