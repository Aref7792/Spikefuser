# Spike and Stop Early: Neuromorphic-Friendly End-to-End Driving with Risk-Aware Adaptive Ticks

**SpikeFuser** is a spiking camera–LiDAR fusion transformer for end-to-end driving in CARLA. It converts
[TransFuser](https://github.com/autonomousvision/transfuser) into a spike-driven network and adds two things:

- **Base-2 attention without softmax.** Ternary spiking queries and keys give integer scores, and the attention weights are powers of two of
  these scores: no exponentials, no divisions, no layer normalization. The *exact* variant shifts the integer scores right by
  `k` bits (`2^k ≈ sqrt(d)`) before a power-of-two (Shiftmax) normalization, so every weight is an exact power of two and `A·V` is shift-and-add.
- **Adaptive ticks without retraining.** An exit head reads the frozen network after 2 of 4 ticks. A geometric *path-tube + decision-margin*
  rule decides per frame whether to run the remaining ticks.

<p align="center"><img src="figures/spikefuser_teaser.png" width="460"></p>

> This repository accompanies a paper under review. Please do not distribute.

## Results (Longest6, CARLA 0.9.10.1)

Mean ± std over three CARLA traffic seeds. Energy is the estimated compute energy per frame of the driving path
(45 nm, E<sub>MAC</sub> = 4.6 pJ, E<sub>AC</sub> = 0.9 pJ).

| Method | Spiking | DS ↑ | RC ↑ | IS ↑ | Ticks | Energy (mJ) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| TransFuser, released checkpoint, our pipeline | ✗ | 42.0 ± 4.4 | 81.2 ± 4.2 | 0.55 ± 0.07 | – | 157.8 |
| **SpikeFuser** (T = 4) | ✓ | 44.8 ± 5.1 | 80.5 ± 5.6 | 0.56 ± 0.06 | 4.00 | **28.4** |
| **SpikeFuser + adaptive ticks** | ✓ | 44.1 ± 2.7 | 83.3 ± 4.9 | 0.55 ± 0.03 | 2.76 | **20.6** |

The values reported for TransFuser in its paper (single model 42.5 DS / 91.0 RC; ensemble of three 47.3 DS at 473 mJ) were obtained in a
different evaluation environment. The released checkpoint, run through our pipeline, is listed above for a controlled comparison.

## Repository structure

This is a fork of the TransFuser code (2022 branch). Data collection, the CARLA leaderboard and the scenario runner are unchanged.
The spiking network and the evaluation tooling are added in `team_code_transfuser/` and `tools/spikefuser/`:

| Path | Content |
|---|---|
| `team_code_transfuser/transfuser_fullsnn.py` | Spiking TransFuser: I-LIF encoders and decoders, ternary/binary spiking fusion transformers, TokenBN |
| `team_code_transfuser/transfuser_fullsnn_bitshift.py` | Base-2 attention, fractional exponents `2^(S − max S)`, `S = QKᵀ/√d` (**SpikeFuser**, Table 1) |
| `team_code_transfuser/transfuser_fullsnn_shiftmax_scaled.py` | Exact base-2 attention: `⌊QKᵀ/2^k⌋` + Shiftmax normalization with normalizer-aware gradient (Eq. 4) |
| `team_code_transfuser/transfuser_fullsnn_shiftmax.py` | Shiftmax on unscaled integer scores (diverges in training; ablation) |
| `team_code_transfuser/train_encoder_ablation.py` | Training entry point (`train.py` + the spiking options, written to `ablation.json`) |
| `team_code_transfuser/train_gradlog.py` | Same, plus a per-step gradient-norm log and an automatic divergence stop |
| `team_code_transfuser/exit_head.py` | Early-exit waypoint head on the frozen network |
| `team_code_transfuser/model_server*.py` | Networks for the closed loop (Python 3.10, GPU): `model_server.py` (fixed T), `model_server_tube.py` (adaptive ticks) |
| `team_code_transfuser/submission_agent_bridge.py` | Leaderboard agent (Python 3.7) that forwards the network calls to the model server |
| `tools/spikefuser/cache_exit_features.py`, `train_exit_head.py` | Feature cache of the frozen network and exit-head training |
| `tools/spikefuser/exit_sigma_from_cache.py` | Speed-error scale σ(v*) of the exit head; writes the `adaptive.json` of the stop rule |
| `tools/spikefuser/run_closed_loop.sh` | One closed-loop evaluation: CARLA server + model server + leaderboard on one GPU |
| `team_code_transfuser/transfuser_fullsnn_bitshift_t2.py` | Ablation: network trained with T = 2 ticks |
| `team_code_transfuser/train_two_exit_v4.py`, `train_anytime_v3.py` | Ablations: fine-tuning with a distilled 2-tick exit; every-exit training from scratch |
| `team_code_transfuser/train_bitshift_int_finetune.py` | Ablation: fine-tuning with rounded (integer) exponents |
| `team_code_transfuser/model_server_framelog.py` | Per-frame logs of the adaptive model (both plans, detections), used for the gate analysis |

## Setup

**CARLA and the leaderboard.** Install CARLA 0.9.10.1 and the Python 3.7 environment as in TransFuser (see `README_TransFuser.md`):

```bash
chmod +x setup_carla.sh && ./setup_carla.sh          # CARLA 0.9.10.1 into ./carla
conda env create -f environment.yml -n carla37       # Python 3.7: CARLA client, leaderboard, agent
```

**Training and model server.** The networks run in a separate Python 3.10 environment. CARLA 0.9.10.1 has no Python 3.10 client, so the
agent talks to the networks over a local socket:

```bash
conda create -n spikefuser python=3.10 && conda activate spikefuser
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements_spikefuser.txt           # includes snntorch 0.7.0, timm 0.6.7, mmcv-full 1.7.2, mmdet 2.28.2
```

**Data.** Use the TransFuser dataset (`./download_data.sh`, about 210 GB; see `README_TransFuser.md`). The paper uses the `all` setting:
all eight towns, no validation split.

## Training

SpikeFuser (base-2 attention with fractional exponents), 41 epochs on 2 GPUs (effective batch 48):

```bash
cd team_code_transfuser
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=16 torchrun --nnodes=1 --nproc_per_node=2 --rdzv_backend=c10d --rdzv_endpoint=localhost:29500 \
  train_encoder_ablation.py --id spikefuser --logdir ../logs --root_dir ../data --setting all \
  --transfuser_module transfuser_fullsnn_bitshift \
  --snn_image_integer_max 4 --snn_image_integer_beta 0.25 --snn_lidar_integer_max 4 --snn_lidar_integer_beta 0.25 \
  --snn_decoder_integer_max 4 --snn_decoder_integer_beta 0.25 --snn_dropout 0 --snn_topdown_upsample bilinear \
  --image_architecture regnetx_032 --lidar_architecture regnetx_032 --batch_size 24 --parallel_training 1 \
  --mixed_precision bf16 --grad_clip 1.0 --epochs 41
```

For **exact bit-shift attention** (Eq. 4), use `--transfuser_module transfuser_fullsnn_shiftmax_scaled`, keep the other arguments, and
start the script as `train_gradlog.py` to log the gradient norm per step: `GRAD_LOG=../logs/<id>/grad_steps.txt GRAD_DIVERGE=1e4`.
On 4+ GPUs on some machines, set `NCCL_NVLS_ENABLE=0`.

To resume a run, add `--load_file ../logs/<id>/model_<N>.pth --start_epoch <N>` (the optimizer state is loaded from `optimizer_<N>.pth`).

## Adaptive ticks: exit head and stop rule

The exit head is trained on cached features of the **frozen** network. The full T-tick path stays exactly the trained model.

```bash
export SPIKEFUSER_LOGS=$PWD/logs SPIKEFUSER_DATA=$PWD/data
for s in 0 1 2 3; do python tools/spikefuser/cache_exit_features.py spikefuser 41 2 $s 4; done     # K = 2 ticks, 4 shards
python tools/spikefuser/train_exit_head.py spikefuser 41 2                                       # -> logs/exit_head/spikefuser_ep41_K2_head.pt
python tools/spikefuser/exit_sigma_from_cache.py spikefuser 41 2 eval_configs/spikefuser_tube/adaptive.json
```

`adaptive.json` contains the rule: path tube `c0 = 4 m`, `t_r = 0.5 s`, decision margin `κ = 6`, and σ(v*) fitted on held-out routes.

## Closed-loop evaluation

An evaluation config is a folder with `args.txt`, `ablation.json` and one checkpoint (`model_41.pth`). For adaptive ticks it also contains `adaptive.json`:

```bash
mkdir -p eval_configs/spikefuser && cp logs/spikefuser/{args.txt,ablation.json,model_41.pth} eval_configs/spikefuser/
mkdir -p eval_configs/spikefuser_tube && cp eval_configs/spikefuser/* eval_configs/spikefuser_tube/   # + adaptive.json from above

export CARLA37_ENV=$(conda info --base)/envs/carla37 PY310=$(conda info --base)/envs/spikefuser/bin/python
# fixed T = 4, traffic seed 0, GPU 0, ports 2000 (CARLA), 2010 (traffic manager), 2020 (model server)
TM_SEED=0 tools/spikefuser/run_closed_loop.sh eval_configs/spikefuser leaderboard/data/longest6/longest6.xml results/spikefuser_seed0.json 0 2000
# adaptive ticks
TM_SEED=0 SERVER=model_server_tube.py tools/spikefuser/run_closed_loop.sh eval_configs/spikefuser_tube \
  leaderboard/data/longest6/longest6.xml results/spikefuser_tube_seed0.json 0 2100
```

`RESUME=1` continues an interrupted run from its JSON. The paper uses traffic seeds 0, 1 and 2 and runs one CARLA instance per GPU.
The routes can be split over several GPUs with subsets of `longest6.xml`.

## Acknowledgements

This code builds on [TransFuser](https://github.com/autonomousvision/transfuser) (MIT license, see `LICENSE`), the CARLA leaderboard and
scenario runner, and [snnTorch](https://github.com/jeshraghian/snntorch). Please also cite TransFuser:

```bibtex
@article{Chitta2023PAMI,
  author  = {Chitta, Kashyap and Prakash, Aditya and Jaeger, Bernhard and Yu, Zehao and Renz, Katrin and Geiger, Andreas},
  title   = {TransFuser: Imitation with Transformer-Based Sensor Fusion for Autonomous Driving},
  journal = {Pattern Analysis and Machine Intelligence (PAMI)},
  year    = {2023},
}
```

The citation for this work will be added after the review.
