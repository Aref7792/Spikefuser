"""
Encoder ablations of the full spiking TransFuser (transfuser_fullsnn.py): train.py with the camera and / or the LiDAR
encoder non-spiking. Everything else is train.py.

    --snn_image_encoder 0/1   spiking camera encoder (default 1)
    --snn_lidar_encoder 0/1   spiking LiDAR encoder (default 1)
    --snn_decoders 0/1        spiking top down path / decoders / heads (default 1); 0 = non-spiking decoders on the time average
    --snn_lidar_integer_max D integer LIF neurons (I-LIF, 0..D spikes per time step) in the spiking LiDAR encoder (default 0 = binary)
    --snn_lidar_integer_beta  leak of the integer LIF neurons (default 0.25, as SpikeYOLO)
    --snn_image_integer_max D integer LIF neurons (I-LIF) in the spiking camera encoder (default 0 = binary)
    --snn_image_integer_beta  leak of the camera integer LIF neurons (default 0.25)
    --ms_resnet_checkpoint    official MS-ResNet checkpoint for --image_architecture ms_resnet18 / ms_resnet34 (default:
                              $MS_RESNET_CHECKPOINTS/resnet18|34.pth); the camera is then the
                              ImageNet-pretrained spiking MS-ResNet and the threshold calibration is switched off
    --snn_decoder_integer_max D  integer LIF neurons (I-LIF) in the spiking top down path, decoders and heads (default 0 = binary)
    --snn_decoder_integer_beta   their leak (default 0.25)
    --input_encoding direct | fuzzy | fuzzy_if   fuzzy_if: learnable triangular memberships -> IF neurons -> spikes (camera: RGB
                              intensities, --fuzzy_camera_sets; LiDAR: values of the two histogram channels, --fuzzy_lidar_centers
                              0.2,0.6,1.0, empty cells silent); --fuzzy_learnable 0/1, --fuzzy_lr_scale (10: lr x 10, no weight decay)
    --input_encoding (cont.)  fuzzy:   fuzzy: triangular membership encoding of the inputs (camera intensities per RGB channel,
                              LiDAR heights; data_fuzzy.CARLA_Data_Fuzzy), see transfuser_fullsnn.py
    --fuzzy_camera_sets M     fuzzy sets per RGB channel (default 8)
    --fuzzy_lidar_sets M      fuzzy height sets of the LiDAR (default 8), --fuzzy_lidar_z_min / --fuzzy_lidar_z_max (-2.5 / 0.5 m)
    --fuzzy_lidar_layout height | two_bins   two_bins: keep the below / above -2.3 m bins, --fuzzy_lidar_sets_per_bin (3) sets in each
    --fuzzy_encoder rate | if   how memberships become spikes: deterministic rate code, or IF neurons driven by the memberships
                              (--fuzzy_if_threshold 1.0, --fuzzy_if_v_init 0.5); with 'if' use --fuzzy_lidar_mode memberships
    --fuzzy_lidar_mode counts | memberships | normalized   LiDAR fuzzy histogram as integer point counts (default) or clipped / 5 (first version)
    --fuzzy_spikes 0/1        1: memberships as rate-coded spikes over the time steps (default), 0: repeated as currents
    --snn_fusion_integer_max D   integer spikes (I-LIF) in all neurons of the spiking fusion transformers (signed for Q / K / input),
                              --snn_fusion_integer_beta (0.25); default 0 = binary / ternary
    --snn_dropout P           dropout of the spiking fusion transformers (embd_pdrop, attn_pdrop, resid_pdrop; the only dropout
                              layers of the model); default: the values of config.py (0.1)
    --image_pretrained_weights timm | torchvision_v2   ImageNet weights of the camera encoder (torchvision_v2: RegNetX-3.2GF
                              IMAGENET1K_V2, 81.2% top-1, for regnetx_032; default timm)

The flags are removed from the command line, set on GlobalConfig (transfuser_fullsnn.py reads config.snn_image_encoder /
config.snn_lidar_encoder / config.snn_decoders / config.snn_*_integer_* / config.image_pretrained_weights) and written to ablation.json in the run folder. All other arguments are the ones of train.py.
"""

import argparse
import json
import os
import sys

import torch.multiprocessing as mp

import config
import train


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--snn_image_encoder', type=int, default=1)
    parser.add_argument('--snn_lidar_encoder', type=int, default=1)
    parser.add_argument('--snn_decoders', type=int, default=1)
    parser.add_argument('--snn_lidar_integer_max', type=int, default=0)
    parser.add_argument('--snn_lidar_integer_beta', type=float, default=0.25)
    parser.add_argument('--snn_image_integer_max', type=int, default=0)
    parser.add_argument('--snn_image_integer_beta', type=float, default=0.25)
    parser.add_argument('--image_pretrained_weights', type=str, default='timm', choices=['timm', 'torchvision_v2'])
    parser.add_argument('--ms_resnet_checkpoint', type=str, default=None)
    parser.add_argument('--snn_dropout', type=float, default=None)
    parser.add_argument('--input_encoding', type=str, default='direct', choices=['direct', 'fuzzy', 'fuzzy_if'])
    parser.add_argument('--fuzzy_lidar_centers', type=str, default='0.2,0.6,1.0')
    parser.add_argument('--fuzzy_learnable', type=int, default=1)
    parser.add_argument('--fuzzy_lr_scale', type=float, default=10.0)
    parser.add_argument('--fuzzy_camera_sets', type=int, default=8)
    parser.add_argument('--fuzzy_lidar_sets', type=int, default=8)
    parser.add_argument('--fuzzy_lidar_z_min', type=float, default=-2.5)
    parser.add_argument('--fuzzy_lidar_z_max', type=float, default=0.5)
    parser.add_argument('--fuzzy_spikes', type=int, default=1)
    parser.add_argument('--fuzzy_lidar_mode', type=str, default='counts', choices=['counts', 'memberships', 'normalized'])
    parser.add_argument('--fuzzy_encoder', type=str, default='rate', choices=['rate', 'if'])
    parser.add_argument('--fuzzy_if_threshold', type=float, default=1.0)
    parser.add_argument('--fuzzy_if_v_init', type=float, default=0.5)
    parser.add_argument('--fuzzy_lidar_layout', type=str, default='height', choices=['height', 'two_bins'])
    parser.add_argument('--fuzzy_lidar_sets_per_bin', type=int, default=3)
    parser.add_argument('--snn_decoder_integer_max', type=int, default=0)
    parser.add_argument('--snn_fusion_integer_max', type=int, default=0)
    parser.add_argument('--snn_fusion_integer_beta', type=float, default=0.25)
    parser.add_argument('--snn_decoder_integer_beta', type=float, default=0.25)
    ablation, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    config.GlobalConfig.snn_image_encoder = bool(ablation.snn_image_encoder)
    config.GlobalConfig.snn_lidar_encoder = bool(ablation.snn_lidar_encoder)
    config.GlobalConfig.snn_decoders = bool(ablation.snn_decoders)
    config.GlobalConfig.snn_lidar_integer_max = ablation.snn_lidar_integer_max
    config.GlobalConfig.snn_lidar_integer_beta = ablation.snn_lidar_integer_beta
    config.GlobalConfig.snn_image_integer_max = ablation.snn_image_integer_max
    config.GlobalConfig.snn_image_integer_beta = ablation.snn_image_integer_beta
    config.GlobalConfig.image_pretrained_weights = ablation.image_pretrained_weights
    config.GlobalConfig.ms_resnet_checkpoint = ablation.ms_resnet_checkpoint
    config.GlobalConfig.snn_decoder_integer_max = ablation.snn_decoder_integer_max
    config.GlobalConfig.snn_decoder_integer_beta = ablation.snn_decoder_integer_beta
    config.GlobalConfig.snn_fusion_integer_max = ablation.snn_fusion_integer_max
    config.GlobalConfig.snn_fusion_integer_beta = ablation.snn_fusion_integer_beta
    config.GlobalConfig.snn_input_encoding = ablation.input_encoding
    config.GlobalConfig.fuzzy_camera_sets = ablation.fuzzy_camera_sets
    config.GlobalConfig.fuzzy_lidar_sets = ablation.fuzzy_lidar_sets
    config.GlobalConfig.fuzzy_lidar_z_min = ablation.fuzzy_lidar_z_min
    config.GlobalConfig.fuzzy_lidar_z_max = ablation.fuzzy_lidar_z_max
    config.GlobalConfig.fuzzy_spikes = bool(ablation.fuzzy_spikes)
    config.GlobalConfig.fuzzy_lidar_mode = ablation.fuzzy_lidar_mode
    config.GlobalConfig.fuzzy_lidar_layout = ablation.fuzzy_lidar_layout
    config.GlobalConfig.fuzzy_encoder = ablation.fuzzy_encoder
    config.GlobalConfig.fuzzy_lidar_centers = tuple(float(v) for v in ablation.fuzzy_lidar_centers.split(','))
    config.GlobalConfig.fuzzy_learnable = bool(ablation.fuzzy_learnable)
    config.GlobalConfig.fuzzy_lr_scale = ablation.fuzzy_lr_scale   # learning rate factor of the fuzzy encoder (no weight decay)
    config.GlobalConfig.fuzzy_if_threshold = ablation.fuzzy_if_threshold
    config.GlobalConfig.fuzzy_if_v_init = ablation.fuzzy_if_v_init
    config.GlobalConfig.fuzzy_lidar_sets_per_bin = ablation.fuzzy_lidar_sets_per_bin
    if ablation.input_encoding == 'fuzzy':
        # train.py builds CARLA_Data (training, validation, calibration): use the fuzzy LiDAR height histogram instead
        import data_fuzzy
        train.CARLA_Data = data_fuzzy.CARLA_Data_Fuzzy
    if ablation.snn_dropout is not None:
        config.GlobalConfig.embd_pdrop = config.GlobalConfig.attn_pdrop = config.GlobalConfig.resid_pdrop = ablation.snn_dropout
    if ('--image_architecture' in rest and rest[rest.index('--image_architecture') + 1].startswith('ms_resnet')
            and '--snn_calibration_rate' not in rest):
        # pretrained spiking camera (its own neuron): no threshold calibration of converted ANN layers
        rest += ['--snn_calibration_rate', '0']
        sys.argv = [sys.argv[0]] + rest
        print('MS-ResNet camera: threshold calibration switched off')

    # record the ablation next to args.txt (rank 0)
    logdir = rest[rest.index('--logdir') + 1] if '--logdir' in rest else 'log'
    run_id = rest[rest.index('--id') + 1] if '--id' in rest else 'transfuser'
    if int(os.environ.get('RANK', '0')) == 0:
        os.makedirs(os.path.join(logdir, run_id), exist_ok=True)
        with open(os.path.join(logdir, run_id, 'ablation.json'), 'w') as f:
            json.dump(vars(ablation), f, indent=2)
    print('Encoder ablation:', vars(ablation))
    train.main()


if __name__ == '__main__':
    mp.set_start_method('fork')
    main()
