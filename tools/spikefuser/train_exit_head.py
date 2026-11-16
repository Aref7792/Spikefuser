"""
[SpikeFuser release copy: paths from $SPIKEFUSER_LOGS (default ./logs) and $SPIKEFUSER_DATA (default ./data).]

Trains the separate early-exit waypoint head (team_code_transfuser/exit_head.py) of a FROZEN base network on the feature cache
of cache_exit_features.py (user request 2026-10-26). The base is not changed: its T-step path stays exactly the base model.

    loss = L1(wp, wp_gt) + KD * L1(wp, wp_T) + SPEED * |v*(wp) - v*(wp_T)|        v* = 2 |wp_0 - wp_1| (model.control_pid)
(wp_T = the base's own T-step waypoints, as the distillation of train_two_exit_v4.py). Head initialised from the base's GRU.
Validation: every 20th route folder held out. Reported on it for the untrained exit (the base's GRU on the K-step features),
the trained head and the T-step base: waypoint L1 vs the expert, drift vs the T-step base (cm), agreement of the controller's
brake decision with the T-step base, missed stops (expert brakes, model goes) while moving > 2 m/s.
    train_exit_head.py RUN EPOCH K [KD=1.0] [SPEED=1.0]   -> logs/exit_head/<RUN>_ep<EPOCH>_K<K>_head.pt / .txt
"""
import os, glob, json, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'team_code_transfuser'))
from config import GlobalConfig
import model as model_module
from exit_head import ExitHead

L = os.environ.get('SPIKEFUSER_LOGS', 'logs').rstrip('/') + '/'; OUT = L + 'exit_head/'; dev = torch.device('cuda:0')
run, ep, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
KD = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0; SPEED = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
tag = f'{run}_ep{ep}_K{K}'
parts = [torch.load(f) for f in sorted(glob.glob(f'{OUT}{tag}_s*of*.pt'))]
assert parts, 'no cache shards'
D = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
val = (D['route'] % 20) == 0; tr = ~val
print(f'{len(D["route"])} frames, train {int(tr.sum())}, validation {int(val.sum())} ({int(D["route"][val].unique().numel())} routes)', flush=True)

args = json.load(open(L + run + '/args.txt')); abl = json.load(open(L + run + '/ablation.json'))
c = GlobalConfig(root_dir=os.environ.get('SPIKEFUSER_DATA', 'data'), setting='all'); c.n_layer = args.get('n_layer', 4); c.use_target_point_image = True
c.backbone = 'transFuser'; c.transfuser_module = args['transfuser_module']; c.snn_topdown_upsample = args.get('snn_topdown_upsample', 'nearest')
for k, v in abl.items():
    if k not in ('snn_dropout', 'input_encoding'):
        setattr(c, k, v)
for k in ['snn_decoders', 'snn_image_encoder', 'snn_lidar_encoder']:
    if hasattr(c, k):
        setattr(c, k, bool(getattr(c, k)))
net = model_module.LidarCenterNet(c, dev, 'transFuser', args['image_architecture'], args['lidar_architecture'], False)
net.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in torch.load(f'{L}{run}/model_{ep}.pth', map_location='cpu').items()}, strict=True)
head = ExitHead(net).to(dev); base_head = ExitHead(net).to(dev).eval()   # base_head = the untrained exit (the base's GRU)
del net; torch.cuda.empty_cache()

X = {k: v.to(dev) for k, v in D.items() if k in ('fused_k', 'wp_T', 'wp_gt', 'target_point', 'speed')}
X['fused_k'] = X['fused_k'].float()
v_star = lambda wp: 2.0 * torch.linalg.norm(wp[:, 0] - wp[:, 1], dim=-1)


def loss_fn(wp, i):
    return (torch.abs(wp - X['wp_gt'][i]).mean() + KD * torch.abs(wp - X['wp_T'][i]).mean()
            + SPEED * torch.abs(v_star(wp) - v_star(X['wp_T'][i])).mean())


def brake(wp, speed):
    d = v_star(wp)
    return (d < c.brake_speed) | (speed / d.clamp_min(1e-6) > c.brake_ratio)


@torch.no_grad()
def predict(h, i):
    return torch.cat([h(X['fused_k'][j], X['target_point'][j]) for j in torch.split(i, 8192)])


@torch.no_grad()
def report(name, wp, i):
    gt, wT, sp = X['wp_gt'][i], X['wp_T'][i], X['speed'][i]
    b, bT, bgt = brake(wp, sp), brake(wT, sp), brake(gt, sp)
    mov = bgt & (sp > 2.0)
    return (f'{name:28s} wp L1 {torch.abs(wp - gt).mean():.4f} | drift vs T-step {100 * torch.linalg.norm(wp - wT, dim=-1).mean():6.2f} cm | '
            f'brake agree with T-step {(b == bT).float().mean():.2%} | missed stops while moving {((~b) & mov).float().sum() / mov.float().sum().clamp_min(1):.1%}')


iv = torch.where(val.to(dev))[0]; it = torch.where(tr.to(dev))[0]
opt = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=1e-4)
best, best_state, bad = 1e9, None, 0
for epoch in range(60):
    head.train()
    perm = it[torch.randperm(len(it), device=dev)]
    for j in torch.split(perm, 1024):
        opt.zero_grad(set_to_none=True)
        loss_fn(head(X['fused_k'][j], X['target_point'][j]), j).backward()
        opt.step()
    head.eval()
    v = float(loss_fn(predict(head, iv), iv))
    print(f'epoch {epoch}: validation loss {v:.5f}', flush=True)
    if v < best - 1e-5:
        best, best_state, bad = v, {k: t.clone() for k, t in head.state_dict().items()}, 0
    else:
        bad += 1
        if bad >= 6:
            break
head.load_state_dict(best_state); head.eval()
lines = [f'{tag}: separate exit head (K={K}) on the frozen base, KD {KD:g}, SPEED {SPEED:g}; best validation loss {best:.5f} after {epoch + 1} epochs',
         f'validation: {int(val.sum())} frames of {int(D["route"][val].unique().numel())} held-out routes, eval mode, fp32 features',
         report(f'untrained exit (base GRU, K={K})', predict(base_head, iv), iv),
         report(f'trained exit head (K={K})', predict(head, iv), iv),
         report('T-step base (reference)', X['wp_T'][iv], iv)]
txt = '\n'.join(lines); print(txt)
open(f'{OUT}{tag}_head.txt', 'w').write(txt + '\n')
torch.save(head.state_dict(), f'{OUT}{tag}_head.pt')
print('saved', f'{OUT}{tag}_head.pt')
