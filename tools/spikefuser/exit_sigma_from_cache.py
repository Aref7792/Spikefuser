"""
[SpikeFuser release copy: paths from $SPIKEFUSER_LOGS (default ./logs) and $SPIKEFUSER_DATA (default ./data).]
 (generic copy of exit_sigma_from_cache.py without the integer-exponent assertion, for any run, e.g. the Shiftmax model)
Speed-error scale sigma(v*_K) of a trained exit head for the path-tube rule, from the exit-head feature cache (user request
2026-11-07, option c: refit the exit head and sigma for the integer fine-tuned model).
As risk_calib_analyze.py sigma_fn: robust (1.4826 x MAD) spread of v*_T - v*_K in 10 quantile bins of v*_K, interpolated on 50 points;
here on all held-out frames of the exit head (route % 20 == 0) instead of one half of them. Writes the eval-config adaptive.json
(tube rule with the default thresholds c0 4, t_r 0.5, kappa 6).
Usage: exit_sigma_from_cache.py RUN EPOCH K OUT_ADAPTIVE_JSON """
import os, sys, glob, json
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'team_code_transfuser'))
from config import GlobalConfig
import model as model_module
from exit_head import ExitHead

L = os.environ.get('SPIKEFUSER_LOGS', 'logs').rstrip('/') + '/'; dev = torch.device('cuda:0')
run, ep, K, out_json = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
tag = f'{run}_ep{ep}_K{K}'; HEAD = f'{L}exit_head/{tag}_head.pt'
parts = [torch.load(f) for f in sorted(glob.glob(f'{L}exit_head/{tag}_s*of*.pt'))]
D = {k: torch.cat([p[k] for p in parts]) for k in ('fused_k', 'wp_T', 'target_point', 'speed', 'route')}
val = (D['route'] % 20) == 0
args = json.load(open(L + run + '/args.txt')); abl = json.load(open(L + run + '/ablation.json'))
c = GlobalConfig(root_dir=os.environ.get('SPIKEFUSER_DATA', 'data'), setting='all'); c.n_layer = args.get('n_layer', 4); c.use_target_point_image = True
c.backbone = 'transFuser'; c.transfuser_module = args['transfuser_module']; c.snn_topdown_upsample = args.get('snn_topdown_upsample', 'nearest')
names = {'input_encoding': 'snn_input_encoding', 'snn_dropout': None}
for k, v in abl.items():
    if names.get(k, k) is not None:
        setattr(c, names.get(k, k), v)
for k in ['fuzzy_learnable', 'fuzzy_spikes', 'snn_decoders', 'snn_image_encoder', 'snn_lidar_encoder']:
    if hasattr(c, k):
        setattr(c, k, bool(getattr(c, k)))
net = model_module.LidarCenterNet(c, dev, 'transFuser', args['image_architecture'], args['lidar_architecture'], False)
head = ExitHead(net).to(dev).eval(); head.load_state_dict(torch.load(HEAD, map_location=dev)); del net
with torch.no_grad():
    wpk = torch.cat([head(D['fused_k'][val][i:i + 4096].to(dev).float(), D['target_point'][val][i:i + 4096].to(dev).float()).cpu()
                     for i in range(0, int(val.sum()), 4096)]).numpy()
wpT = D['wp_T'][val].numpy()
vk = 2 * np.linalg.norm(wpk[:, 0] - wpk[:, 1], axis=-1); vT = 2 * np.linalg.norm(wpT[:, 0] - wpT[:, 1], axis=-1)
e = vT - vk; edges = np.quantile(vk, np.linspace(0, 1, 11)); edges[-1] += 1e-6
centres, s = [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    sel = (vk >= lo) & (vk < hi)
    if sel.sum() > 20:
        centres.append(vk[sel].mean()); s.append(1.4826 * np.median(np.abs(e[sel] - np.median(e[sel]))) + 1e-3)
x = np.linspace(vk.min(), vk.max(), 50)
cfg = {'mode': 'rule', 'K': K, 'hold_frames': 0, 'exit_head': HEAD,
       'tube_rule': {'c0': 4.0, 't_r': 0.5, 'kappa': 6.0, 'sigma': {'x': x.tolist(), 'y': np.interp(x, centres, s).tolist()}}}
json.dump(cfg, open(out_json, 'w'), indent=1)
print(f'{int(val.sum())} held-out frames; sigma at v* = 0 / 1 / 2 / 4 m/s: ' +
      ' / '.join(f'{np.interp(v, centres, s):.3f}' for v in (0, 1, 2, 4)) + f'; wrote {out_json}')
