import argparse
import json
import os
from tqdm import tqdm

import numpy as np
import torch
import torch.distributed as dist
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from config import GlobalConfig
from model import LidarCenterNet
from data import CARLA_Data, lidar_bev_cam_correspondences

import pathlib
import datetime
from torch.distributed.elastic.multiprocessing.errors import record
import importlib
import random
from torch.distributed.optim import ZeroRedundancyOptimizer
import torch.multiprocessing as mp

from diskcache import Cache
# Records error and tracebacks in case of failure
@record
def main():
    torch.cuda.empty_cache()

    parser = argparse.ArgumentParser()
    parser.add_argument('--id', type=str, default='transfuser', help='Unique experiment identifier.')
    parser.add_argument('--epochs', type=int, default=41, help='Number of train epochs.')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate.')
    parser.add_argument('--batch_size', type=int, default=12, help='Batch size for one GPU. When training with multiple GPUs the effective batch size will be batch_size*num_gpus')
    parser.add_argument('--logdir', type=str, default='log', help='Directory to log data to.')
    parser.add_argument('--load_file', type=str, default=None, help='ckpt to load.')
    parser.add_argument('--start_epoch', type=int, default=0, help='Epoch to start with. Useful when continuing trainings via load_file.')
    parser.add_argument('--resume_lr', type=float, default=None, help='If set, overrides the learning rate restored from the optimizer checkpoint of load_file.')
    parser.add_argument('--setting', type=str, default='all', help='What training setting to use. Options: '
                                                                   'all: Train on all towns no validation data. '
                                                                   '02_05_withheld: Do not train on Town 02 and Town 05. Use the data as validation data.')
    parser.add_argument('--root_dir', type=str, default=r'/mnt/qb/geiger/kchitta31/datasets/carla/pami_v1_dataset_23_11', help='Root directory of your training data')
    parser.add_argument('--schedule', type=int, default=1,
                        help='Whether to train with a learning rate schedule. 1 = True')
    parser.add_argument('--schedule_reduce_epoch_01', type=int, default=30,
                        help='Epoch at which to reduce the lr by a factor of 10 the first time. Only used with --schedule 1')
    parser.add_argument('--schedule_reduce_epoch_02', type=int, default=40,
                        help='Epoch at which to reduce the lr by a factor of 10 the second time. Only used with --schedule 1')
    parser.add_argument('--backbone', type=str, default='transFuser',
                        help='Which Fusion backbone to use. Options: transFuser, late_fusion, latentTF, geometric_fusion')
    parser.add_argument('--image_architecture', type=str, default='regnety_032',
                        help='Which architecture to use for the image branch. efficientnet_b0, resnet34, regnety_032 etc.')
    parser.add_argument('--lidar_architecture', type=str, default='regnety_032',
                        help='Which architecture to use for the lidar branch. Tested: efficientnet_b0, resnet34, regnety_032 etc.')
    parser.add_argument('--use_velocity', type=int, default=0,
                        help='Whether to use the velocity input. Currently only works with the TransFuser backbone. Expected values are 0:False, 1:True')
    parser.add_argument('--n_layer', type=int, default=4, help='Number of transformer layers used in the transfuser')
    parser.add_argument('--attn_pdrop', type=float, default=None, help='If set, overrides the attention dropout of the transformer in config.py.')
    parser.add_argument('--resid_pdrop', type=float, default=None, help='If set, overrides the residual/projection dropout of the transformer in config.py.')
    parser.add_argument('--wp_only', type=int, default=0,
                        help='Valid values are 0, 1. 1 = using only the wp loss; 0= using all losses')
    parser.add_argument('--use_target_point_image', type=int, default=1,
                        help='Valid values are 0, 1. 1 = using target point in the LiDAR0; 0 = dont do it')
    parser.add_argument('--use_point_pillars', type=int, default=0,
                        help='Whether to use the point_pillar lidar encoder instead of voxelization. 0:False, 1:True')
    parser.add_argument('--parallel_training', type=int, default=1,
                        help='If this is true/1 you need to launch the train.py script with CUDA_VISIBLE_DEVICES=0,1 torchrun --nnodes=1 --nproc_per_node=2 --max_restarts=0 --rdzv_id=123456780 --rdzv_backend=c10d train.py '
                             ' the code will be parallelized across GPUs. If set to false/0, you launch the script with python train.py and only 1 GPU will be used.')
    parser.add_argument('--val_every', type=int, default=5, help='At which epoch frequency to validate.')
    parser.add_argument('--no_bev_loss', type=int, default=0, help='If set to true the BEV loss will not be trained. 0: Train normally, 1: set training weight for BEV to 0')
    parser.add_argument('--sync_batch_norm', type=int, default=0, help='0: Compute batch norm for each GPU independently, 1: Synchronize Batch norms accross GPUs. Only use with --parallel_training 1')
    parser.add_argument('--zero_redundancy_optimizer', type=int, default=0, help='0: Normal AdamW Optimizer, 1: Use Zero Reduncdancy Optimizer to reduce memory footprint. Only use with --parallel_training 1')
    parser.add_argument('--num_workers', type=int, default=8, help='Number of dataloader workers per GPU process. Only used with --parallel_training 1')
    parser.add_argument('--transfuser_module', type=str, default='transfuser',
                        help='Python module that provides TransfuserBackbone, SegDecoder and DepthDecoder, e.g. transfuser (default) or transfuser_fullsnn (spiking network).')
    parser.add_argument('--snn_calibration_rate', type=float, default=0.15,
                        help='Spiking networks (modules with calibrate_spiking_rates): target firing rate for calibrating the thresholds of the camera encoder initialized from ImageNet weights. 0 disables. Not done when loading a checkpoint.')
    parser.add_argument('--grad_clip', type=float, default=0.0, help='Clip the gradient norm to this value. 0 disables.')
    parser.add_argument('--mixed_precision', type=str, default='none', choices=['none', 'bf16', 'fp16'],
                        help='Autocast the forward pass to bfloat16 / float16 to save memory. fp16 uses gradient scaling, bf16 does not need it.')
    parser.add_argument('--snn_topdown_upsample', type=str, default='nearest', choices=['nearest', 'bilinear'],
                        help='Spiking networks (transfuser_fullsnn): upsampling of the spiking BEV top down path. nearest makes the BEV features constant over 8x8 blocks, bilinear is the original TransFuser.')
    parser.add_argument('--use_disk_cache', type=int, default=0, help='0: Do not cache the dataset 1: Cache the dataset on the disk pointed to by the SCRATCH enironment variable. Useful if the dataset is stored on slow HDDs and can be temporarily stored on faster SSD storage.')


    args = parser.parse_args()
    args.logdir = os.path.join(args.logdir, args.id)
    parallel = bool(args.parallel_training)

    if(bool(args.use_disk_cache) == True):
        if (parallel == True):
            # NOTE: This is specific to our cluster setup where the data is stored on slow storage.
            # During training we cache the dataset on the fast storage of the local compute nodes.
            # Adapt to your cluster setup as needed.
            # Important initialize the parallel threads from torch run to the same folder (so they can share the cache).
            tmp_folder = str(os.environ.get('SCRATCH'))
            print("Tmp folder for dataset cache: ", tmp_folder)
            tmp_folder = tmp_folder + "/dataset_cache"
            # We use a local diskcache to cache the dataset on the faster SSD drives on our cluster.
            shared_dict = Cache(directory=tmp_folder ,size_limit=int(768 * 1024 ** 3))
        else:
            shared_dict = Cache(size_limit=int(768 * 1024 ** 3))
    else:
        shared_dict = None

    # Use torchrun for starting because it has proper error handling. Local rank will be set automatically
    if(parallel == True): #Non distributed works better with my local debugger
        rank       = int(os.environ["RANK"]) #Rank accross all processes
        local_rank = int(os.environ["LOCAL_RANK"]) # Rank on Node
        world_size = int(os.environ['WORLD_SIZE']) # Number of processes
        print(f"RANK, LOCAL_RANK and WORLD_SIZE in environ: {rank}/{local_rank}/{world_size}")

        device = torch.device('cuda:{}'.format(local_rank))
        # Note: do not set CUDA_VISIBLE_DEVICES here. CUDA is already initialized at this point, so it would not hide any
        # device, but torch.cuda.device_count() would report 1 and calls like torch.load(map_location=cuda:1) or bfloat16
        # autocast fail on ranks > 0. torch.cuda.set_device(device) below selects the GPU of this process.

        torch.distributed.init_process_group(backend='nccl', init_method='env://', world_size=world_size, rank=rank,
                                             timeout=datetime.timedelta(minutes=15))

        torch.distributed.barrier(device_ids=[local_rank])
    else:
        rank       = 0
        local_rank = 0
        world_size = 1
        device = torch.device('cuda:{}'.format(local_rank))

    torch.cuda.set_device(device)

    torch.backends.cudnn.benchmark = True # Wen want the highest performance

    # Configure config
    config = GlobalConfig(root_dir=args.root_dir, setting=args.setting)
    config.use_target_point_image = bool(args.use_target_point_image)
    config.n_layer = args.n_layer
    if (args.attn_pdrop is not None):
        config.attn_pdrop = args.attn_pdrop
    if (args.resid_pdrop is not None):
        config.resid_pdrop = args.resid_pdrop
    print("Transformer dropout: attn_pdrop", config.attn_pdrop, "resid_pdrop", config.resid_pdrop, "embd_pdrop", config.embd_pdrop)
    config.use_point_pillars = bool(args.use_point_pillars)
    config.backbone = args.backbone
    config.transfuser_module = args.transfuser_module
    config.snn_topdown_upsample = args.snn_topdown_upsample
    if(bool(args.no_bev_loss)):
        index_bev = config.detailed_losses.index("loss_bev")
        config.detailed_losses_weights[index_bev] = 0.0

    # Create model and optimizers
    model = LidarCenterNet(config, device, args.backbone, args.image_architecture, args.lidar_architecture, bool(args.use_velocity))

    tf_module = importlib.import_module(args.transfuser_module)
    if (hasattr(tf_module, 'calibrate_spiking_rates') and args.snn_calibration_rate > 0 and args.load_file is None
            and getattr(config, 'snn_image_encoder', True)):
        # The spiking camera encoder starts from ImageNet weights of a ReLU network, which leaves most spiking layers silent.
        # Calibrate their thresholds before the DDP wrapper (which broadcasts the buffers of rank 0 to all ranks).
        calib_set = CARLA_Data(root=config.train_data[:2], config=config)
        calib_batches = [batch for _, batch in zip(range(2), DataLoader(calib_set, batch_size=12, shuffle=True, num_workers=4,
                                                                       generator=torch.Generator().manual_seed(0)))]
        rates = tf_module.calibrate_spiking_rates(model, lambda batch: compute_losses(model, batch, device, config, args, None),
                                                  calib_batches, '_model.image_encoder.features.s', target_rate=args.snn_calibration_rate)
        before = [b for b, a in rates.values()]
        after = [a for b, a in rates.values()]
        print(f"Calibrated {len(rates)} spiking layers of the camera encoder: firing rate {min(before):.3f}-{max(before):.3f} -> {min(after):.3f}-{max(after):.3f}")
        del calib_set, calib_batches

    if (parallel == True):
        # Synchronizing the Batch Norms increases the Batch size with which they are compute by *num_gpus
        if(bool(args.sync_batch_norm) == True):
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False, find_unused_parameters=False)

    model.cuda(device=device)

    if ((bool(args.zero_redundancy_optimizer) == True) and (parallel == True)):

        optimizer = ZeroRedundancyOptimizer(model.parameters(), optimizer_class=optim.AdamW, lr=args.lr) # Saves GPU memory during DDP training
    else:
        optimizer = optim.AdamW(make_param_groups(model, args.lr), lr=args.lr) # For single GPU training


    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    params = sum([np.prod(p.size()) for p in model_parameters])
    print ('Total trainable parameters: ', params)

    # Data
    train_set = CARLA_Data(root=config.train_data, config=config, shared_dict=shared_dict)
    val_set   = CARLA_Data(root=config.val_data,   config=config, shared_dict=shared_dict)

    g_cuda = torch.Generator(device='cpu')
    g_cuda.manual_seed(torch.initial_seed())

    if(parallel == True):
        sampler_train = torch.utils.data.distributed.DistributedSampler(train_set, shuffle=True, num_replicas=world_size, rank=rank)
        sampler_val   = torch.utils.data.distributed.DistributedSampler(val_set,   shuffle=True, num_replicas=world_size, rank=rank)
        dataloader_train = DataLoader(train_set, sampler=sampler_train, batch_size=args.batch_size, worker_init_fn=seed_worker, generator=g_cuda, num_workers=args.num_workers, pin_memory=True)
        dataloader_val   = DataLoader(val_set,   sampler=sampler_val,   batch_size=args.batch_size, worker_init_fn=seed_worker, generator=g_cuda, num_workers=args.num_workers, pin_memory=True)
    else:
      dataloader_train = DataLoader(train_set, shuffle=True, batch_size=args.batch_size, worker_init_fn=seed_worker, generator=g_cuda, num_workers=0, pin_memory=True)
      dataloader_val   = DataLoader(val_set,   shuffle=True, batch_size=args.batch_size, worker_init_fn=seed_worker, generator=g_cuda, num_workers=0, pin_memory=True)

    # Create logdir
    if ((not os.path.isdir(args.logdir)) and (rank == 0)):
        print('Created dir:', args.logdir, rank)
        os.makedirs(args.logdir, exist_ok=True)

    # We only need one process to log the losses
    if(rank == 0):
        writer = SummaryWriter(log_dir=args.logdir)
        # Log args
        with open(os.path.join(args.logdir, 'args.txt'), 'w') as f:
            json.dump(args.__dict__, f, indent=2)
    else:
        writer = None

    if (not (args.load_file is None)):
        # Load checkpoint
        print("=============load=================")
        # Load to CPU first, load_state_dict moves the tensors to the device of the model / optimizer parameters.
        model.load_state_dict(torch.load(args.load_file, map_location='cpu'))
        optimizer.load_state_dict(torch.load(args.load_file.replace("model_", "optimizer_"), map_location='cpu'))
        if (args.resume_lr is not None):
            # The optimizer checkpoint restores its old learning rate, override it if requested.
            for g in optimizer.param_groups:
                g['lr'] = args.resume_lr * g.get('lr_scale', 1.0) # groups with a learning rate scale keep their ratio
        print("Learning rate after loading checkpoint:", optimizer.param_groups[0]['lr'])


    trainer = Engine(model=model, optimizer=optimizer, dataloader_train=dataloader_train, dataloader_val=dataloader_val,
                     args=args, config=config, writer=writer, device=device, rank=rank, world_size=world_size,
                     parallel=parallel, cur_epoch=args.start_epoch)

    for epoch in range(trainer.cur_epoch, args.epochs):
        if(parallel == True):
            # Update the seed depending on the epoch so that the distributed sampler will use different shuffles across different epochs
            sampler_train.set_epoch(epoch)
        if ((epoch == args.schedule_reduce_epoch_01) or (epoch==args.schedule_reduce_epoch_02)) and (args.schedule == 1):
            # every parameter group by a factor 10 (groups with a learning rate scale keep their ratio)
            for g in optimizer.param_groups:
                g['lr'] = g['lr'] * 0.1
            print("Reduce learning rate by factor 10 to:", [g['lr'] for g in optimizer.param_groups])
        trainer.train()

        if((args.setting != 'all') and (epoch % args.val_every == 0)):
            trainer.validate()

        if (parallel == True):
            if (bool(args.zero_redundancy_optimizer) == True):
                optimizer.consolidate_state_dict(0) # To save the whole optimizer we need to gather it on GPU 0.
            if (rank == 0):
                trainer.save()
        else:
            trainer.save()

class Engine(object):
    """
    Engine that runs training.
    """

    def __init__(self, model, optimizer, dataloader_train, dataloader_val, args, config, writer, device, rank=0, world_size=1, parallel=False, cur_epoch=0):
        self.cur_epoch = cur_epoch
        self.bestval_epoch = cur_epoch
        self.train_loss = []
        self.val_loss = []
        self.bestval = 1e10
        self.model = model
        self.optimizer = optimizer
        self.dataloader_train = dataloader_train
        self.dataloader_val   = dataloader_val
        self.args = args
        self.config = config
        self.writer = writer
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.parallel = parallel
        self.vis_save_path = self.args.logdir + r'/visualizations'
        if(self.config.debug == True):
            pathlib.Path(self.vis_save_path).mkdir(parents=True, exist_ok=True)

        self.detailed_losses         = config.detailed_losses
        if self.args.wp_only:
            detailed_losses_weights = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        else:
            detailed_losses_weights = config.detailed_losses_weights
        self.detailed_weights = {key: detailed_losses_weights[idx] for idx, key in enumerate(self.detailed_losses)}

        # Mixed precision: autocast for the forward pass, gradient scaling for float16 (bfloat16 has the range of float32)
        self.autocast_dtype = {'none': None, 'bf16': torch.bfloat16, 'fp16': torch.float16}[self.args.mixed_precision]
        self.grad_scaler = torch.cuda.amp.GradScaler(enabled=(self.args.mixed_precision == 'fp16'))

    def autocast(self):
        return torch.autocast(device_type='cuda', dtype=self.autocast_dtype, enabled=(self.autocast_dtype is not None))

    def load_data_compute_loss(self, data):
        return compute_losses(self.model, data, self.device, self.config, self.args, self.vis_save_path)

    def train(self):
        self.model.train()

        num_batches = 0
        loss_epoch = 0.0
        detailed_losses_epoch  = {key: 0.0 for key in self.detailed_losses}
        grad_norms = []
        self.cur_epoch += 1

        # Train loop
        for data in tqdm(self.dataloader_train):
            self.optimizer.zero_grad(set_to_none=True)
            with self.autocast():
                losses = self.load_data_compute_loss(data)
            loss = torch.tensor(0.0).to(self.device, dtype=torch.float32)

            for key, value in losses.items():
                loss += self.detailed_weights[key] * value
                detailed_losses_epoch[key] += float(self.detailed_weights[key] * value.item())
            self.grad_scaler.scale(loss).backward()

            # Gradient norm (logged) and clipping. unscale_ is a no-op without float16 gradient scaling.
            self.grad_scaler.unscale_(self.optimizer)
            max_norm = self.args.grad_clip if self.args.grad_clip > 0 else float('inf')
            grad_norms.append(torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm).item())

            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
            num_batches += 1
            loss_epoch += float(loss.item())

        self.log_losses(loss_epoch, detailed_losses_epoch, num_batches, '')
        if (self.writer is not None and len(grad_norms) > 0):
            finite = np.array([g for g in grad_norms if np.isfinite(g)])
            if (len(finite) > 0):
                self.writer.add_scalar('grad_norm_mean', float(finite.mean()), self.cur_epoch)
                self.writer.add_scalar('grad_norm_max', float(finite.max()), self.cur_epoch)
            if (self.args.grad_clip > 0):
                self.writer.add_scalar('grad_clipped_fraction', float((np.array(grad_norms) > self.args.grad_clip).mean()), self.cur_epoch)


    @torch.inference_mode() # Faster version of torch_no_grad
    def validate(self):
        self.model.eval()

        num_batches = 0
        loss_epoch = 0.0
        detailed_val_losses_epoch  = {key: 0.0 for key in self.detailed_losses}

        # Evaluation loop loop
        for data in tqdm(self.dataloader_val):
            with self.autocast():
                losses = self.load_data_compute_loss(data)

            loss = torch.tensor(0.0).to(self.device, dtype=torch.float32)

            for key, value in losses.items():
                loss += self.detailed_weights[key] * value
                detailed_val_losses_epoch[key] += float(self.detailed_weights[key] * value.item())

            num_batches += 1
            loss_epoch += float(loss.item())

        self.log_losses(loss_epoch, detailed_val_losses_epoch, num_batches, 'val_')

    def log_losses(self, loss_epoch, detailed_losses_epoch, num_batches, prefix=''):
        # Average all the batches into one number
        loss_epoch = loss_epoch / num_batches
        for key, value in detailed_losses_epoch.items():
            detailed_losses_epoch[key] = value / num_batches

        # In parallel training aggregate all values onto the master node.

        gathered_detailed_losses = [None for _ in range(self.world_size)]
        gathered_loss = [None for _ in range(self.world_size)]

        if (self.parallel == True):
            torch.distributed.gather_object(obj=detailed_losses_epoch,
                                            object_gather_list=gathered_detailed_losses if self.rank == 0 else None, 
                                            dst=0)
            torch.distributed.gather_object(obj=loss_epoch, 
                                            object_gather_list=gathered_loss if self.rank == 0 else None,
                                            dst=0)
        else:
            gathered_detailed_losses[0] = detailed_losses_epoch
            gathered_loss[0] = loss_epoch
            
        if (self.rank == 0):
            # Log main loss
            aggregated_total_loss = sum(gathered_loss) / len(gathered_loss)
            self.writer.add_scalar(prefix + 'loss_total', aggregated_total_loss, self.cur_epoch)

            # Log detailed losses
            for key, value in detailed_losses_epoch.items():
                aggregated_value = 0.0
                for i in range(self.world_size):
                    aggregated_value += gathered_detailed_losses[i][key]

                aggregated_value = aggregated_value / self.world_size

                self.writer.add_scalar(prefix + key, aggregated_value, self.cur_epoch)

    def save(self):
        # NOTE saving the model with torch.save(model.module.state_dict(), PATH) if parallel processing is used would be cleaner, we keep it for backwards compatibility
        torch.save(self.model.state_dict(), os.path.join(self.args.logdir, 'model_%d.pth' % self.cur_epoch))
        torch.save(self.optimizer.state_dict(), os.path.join(self.args.logdir, 'optimizer_%d.pth' % self.cur_epoch))

def make_param_groups(model, lr):
    """ Optimizer parameter groups. Parameters with an attribute _lr_scale (e.g. the learnable fuzzy input encoder of
    transfuser_fullsnn) get their own group with lr = lr_scale * lr and no weight decay; without such parameters a single
    group with all parameters (the same as model.parameters()). """
    params = list(model.parameters())
    scaled = [p for p in params if hasattr(p, '_lr_scale')]
    if not scaled:
        return params
    groups = {}
    for p in scaled:
        groups.setdefault(float(p._lr_scale), []).append(p)
    base = [p for p in params if not hasattr(p, '_lr_scale')]
    result = [{'params': base}]
    for scale, ps in groups.items():
        result.append({'params': ps, 'lr': lr * scale, 'lr_scale': scale, 'weight_decay': 0.0})
    print('Optimizer parameter groups:', [(len(g['params']), g.get('lr_scale', 1.0), g.get('weight_decay', 'default')) for g in result])
    return result


# We need to seed the workers individually otherwise random processes in the dataloader return the same values across workers!
def compute_losses(model, data, device, config, args, vis_save_path):
    """ Moves a batch to the GPU and returns the losses of the model (dict). """
    # Move data to GPU
    rgb = data['rgb'].to(device, dtype=torch.float32)
    if config.multitask:
        depth = data['depth'].to(device, dtype=torch.float32)
        semantic = data['semantic'].squeeze(1).to(device, dtype=torch.long)
    else:
        depth = None
        semantic = None

    bev = data['bev'].to(device, dtype=torch.long)

    if (config.use_point_pillars == True):
        lidar = data['lidar_raw'].to(device, dtype=torch.float32)
        num_points = data['num_points'].to(device, dtype=torch.int32)
    else:
        lidar = data['lidar'].to(device, dtype=torch.float32)
        num_points = None

    label = data['label'].to(device, dtype=torch.float32)
    ego_waypoint = data['ego_waypoint'].to(device, dtype=torch.float32)

    target_point = data['target_point'].to(device, dtype=torch.float32)
    target_point_image = data['target_point_image'].to(device, dtype=torch.float32)

    ego_vel = data['speed'].to(device, dtype=torch.float32)

    if ((args.backbone == 'transFuser') or (args.backbone == 'late_fusion') or (args.backbone == 'latentTF')):
        losses = model(rgb, lidar, ego_waypoint=ego_waypoint, target_point=target_point,
                       target_point_image=target_point_image,
                       ego_vel=ego_vel.reshape(-1, 1), bev=bev,
                       label=label, save_path=vis_save_path,
                       depth=depth, semantic=semantic, num_points=num_points)
    elif (args.backbone == 'geometric_fusion'):

        bev_points = data['bev_points'].long().to('cuda', dtype=torch.int64)
        cam_points = data['cam_points'].long().to('cuda', dtype=torch.int64)
        losses = model(rgb, lidar, ego_waypoint=ego_waypoint, target_point=target_point,
                       target_point_image=target_point_image,
                       ego_vel=ego_vel.reshape(-1, 1), bev=bev,
                       label=label, save_path=vis_save_path,
                       depth=depth, semantic=semantic, num_points=num_points,
                       bev_points=bev_points, cam_points=cam_points)
    else:
        raise ("The chosen vision backbone does not exist. The options are: transFuser, late_fusion, geometric_fusion, latentTF")

    return losses


def seed_worker(worker_id):
    # Torch initial seed is properly set across the different workers, we need to pass it to numpy and random.
    worker_seed = (torch.initial_seed()) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


if __name__ == "__main__":
    # The default method fork can run into deadlocks.
    # To use the dataloader with multiple workers forkserver or spawn should be used.
    mp.set_start_method('fork')
    print("Start method of multiprocessing:", mp.get_start_method())
    main()
