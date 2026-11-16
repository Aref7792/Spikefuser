import math
import torch
from torch import nn
import torch.nn.functional as F
import timm
import torch as th
import types
import numpy as np
import collections
try:
    import cupy # runs the fused neuron kernels (generated with the CUDA kernel generator of SpikingJelly)
    _HAS_CUPY = True
except ImportError:
    _HAS_CUPY = False

# Backend of all spiking neurons, set from config.snn_lif_backend by TransfuserBackbone (the decoders and heads are built
# after the backbone and use the same backend): 'cupy' = fused CUDA kernels, 'torch' = step-by-step PyTorch code (same results).
LIF_BACKEND = 'cupy'

class TransfuserBackbone(nn.Module):
    """
    Multi-scale Fusion Transformer for image + LiDAR feature fusion
    image_architecture: Architecture used in the image branch. ResNet, RegNet and ConvNext are supported
    lidar_architecture: Architecture used in the lidar branch. ResNet, RegNet and ConvNext are supported
    use_velocity: Whether to use the velocity input in the transformer.
    """

    def __init__(self, config, image_architecture='resnet34', lidar_architecture='resnet18', use_velocity=True):
        super().__init__()
        self.config = config
        # Number of time steps of the spiking network. The inputs are repeated T times at the start and the time
        # dimension is kept (flattened into the batch dimension as T*B) through the whole backbone.
        self.num_time_steps = getattr(config, 'snn_time_steps', 4)
        global LIF_BACKEND
        LIF_BACKEND = getattr(config, 'snn_lif_backend', 'cupy')
        # 'per_step': the fusion transformers give every time step its own output (spiking network).
        # 'mean': they average over time and give every time step the same output, as in transfuser1.py.
        self.fusion_time_mode = getattr(config, 'snn_fusion_time_mode', 'per_step')

        self.avgpool_img = nn.AdaptiveAvgPool2d((self.config.img_vert_anchors, self.config.img_horz_anchors))
        self.avgpool_lidar = nn.AdaptiveAvgPool2d((self.config.lidar_vert_anchors, self.config.lidar_horz_anchors))
        
        if (image_architecture.startswith('ms_resnet')):
            # ImageNet-pretrained MS-ResNet (trained as a spiking network, its own neuron), see ms_resnet_snn.py.
            # config.ms_resnet_checkpoint: path of an official checkpoint (default: pretrained/ms_resnet/resnet18|34.pth).
            from ms_resnet_snn import MSResNetImageCNN
            assert getattr(config, 'snn_image_encoder', True), 'MS-ResNet is a spiking encoder'
            self.image_encoder = MSResNetImageCNN(image_architecture, self.num_time_steps, getattr(config, 'ms_resnet_checkpoint', None))
        else:
            self.image_encoder = ImageCNN(architecture=image_architecture, normalize=True,
                                          out_features=self.config.perception_output_features)
            if (getattr(config, 'image_pretrained_weights', 'timm') == 'torchvision_v2'):
                # torchvision's IMAGENET1K_V2 weights of RegNetX-3.2GF (81.2% top-1, same architecture as timm's regnetx_032 with
                # its 78.2% weights). Loaded before the spiking conversion, which keeps the parameter names.
                load_torchvision_regnetx_3_2gf_v2(self.image_encoder.features, image_architecture)
            if (getattr(config, 'snn_image_encoder', True)):
                # Spiking camera encoder with membrane shortcuts, initialized from the ImageNet weights of the ANN.
                # Use RegNetX (e.g. regnetx_032) for a fully spiking encoder, RegNetY keeps its squeeze-excitation blocks.
                assert image_architecture.startswith('regnet'), 'The spiking image encoder supports RegNet only.'
                # config.snn_image_integer_max = D > 0: integer LIF neurons (I-LIF) in the camera encoder, leak config.snn_image_integer_beta
                image_max_spike = getattr(config, 'snn_image_integer_max', 0) or None
                image_beta = getattr(config, 'snn_image_integer_beta', 0.25) if image_max_spike else 0.6
                self.num_spiking_image_layers = spiking_regnet(self.image_encoder.features, self.num_time_steps, max_spike=image_max_spike, beta=image_beta)

        # Input encoding (config.snn_input_encoding): 'direct' = the inputs repeated at every time step, 'fuzzy' = triangular
        # membership functions (camera: per RGB channel, config.fuzzy_camera_sets; LiDAR: fuzzy height histogram of
        # data_fuzzy.CARLA_Data_Fuzzy, config.fuzzy_lidar_sets), encoded as spikes over the time steps (config.fuzzy_spikes) or
        # repeated as currents.
        self.input_encoding = getattr(config, 'snn_input_encoding', 'direct')
        assert self.input_encoding in ('direct', 'fuzzy', 'fuzzy_if'), self.input_encoding
        if self.input_encoding == 'fuzzy_if':
            # Learnable triangular memberships -> IF neurons -> spikes (FuzzyIFEncoder). Camera: memberships of the RGB intensities
            # (fuzzy_camera_sets per channel). LiDAR: memberships of the values of the two original histogram channels
            # (fuzzy_lidar_centers, empty cells give no spikes); the target point image goes through a fixed IF neuron.
            assert not image_architecture.startswith('ms_resnet'), 'fuzzy encoding: RegNet camera only'
            learnable = getattr(config, 'fuzzy_learnable', True)
            v_init = getattr(config, 'fuzzy_if_v_init', 0.5)
            cam_sets = getattr(config, 'fuzzy_camera_sets', 3)
            lr_scale = getattr(config, 'fuzzy_lr_scale', 1.0)   # learning rate factor of the membership parameters
            self.camera_fuzzy = FuzzyIFEncoder(3, list(np.linspace(0, 1, cam_sets)), self.num_time_steps, learnable, False, v_init, lr_scale)
            self.lidar_fuzzy = FuzzyIFEncoder(2 * config.lidar_seq_len, list(getattr(config, 'fuzzy_lidar_centers', (0.2, 0.6, 1.0))),
                                              self.num_time_steps, learnable, True, v_init, lr_scale)
            self.fuzzy_if_v_init = v_init
            self.register_buffer('fuzzy_camera_centers', torch.linspace(0, 1, cam_sets), persistent=False)
            expand_stem_for_memberships(self.image_encoder.features, self.fuzzy_camera_centers)
        if self.input_encoding == 'fuzzy':
            assert not image_architecture.startswith('ms_resnet'), 'fuzzy encoding: RegNet camera only'
            self.fuzzy_camera_sets = getattr(config, 'fuzzy_camera_sets', 8)
            self.fuzzy_spikes = getattr(config, 'fuzzy_spikes', True)
            # number of LiDAR fuzzy channels: fuzzy_lidar_sets ('height' layout) or 2 * fuzzy_lidar_sets_per_bin ('two_bins')
            self.fuzzy_lidar_sets = (2 * getattr(config, 'fuzzy_lidar_sets_per_bin', 3) if getattr(config, 'fuzzy_lidar_layout', 'height') == 'two_bins'
                                     else getattr(config, 'fuzzy_lidar_sets', 8))
            self.fuzzy_lidar_mode = getattr(config, 'fuzzy_lidar_mode', 'counts')
            # how memberships become spikes: 'rate' (deterministic rate code) or 'if' (IF neurons driven by the memberships)
            self.fuzzy_encoder = getattr(config, 'fuzzy_encoder', 'rate')
            assert self.fuzzy_encoder in ('rate', 'if'), self.fuzzy_encoder
            self.fuzzy_if_threshold = getattr(config, 'fuzzy_if_threshold', 1.0)
            self.fuzzy_if_v_init = getattr(config, 'fuzzy_if_v_init', 0.5)
            self.register_buffer('fuzzy_camera_centers', torch.linspace(0, 1, self.fuzzy_camera_sets), persistent=False)
            expand_stem_for_memberships(self.image_encoder.features, self.fuzzy_camera_centers)

        if(config.use_point_pillars == True):
            in_channels = config.num_features[-1]
        elif (self.input_encoding == 'fuzzy'):
            in_channels = self.fuzzy_lidar_sets
        elif (self.input_encoding == 'fuzzy_if'):
            in_channels = self.lidar_fuzzy.num_outputs
        else:
            in_channels = 2 * config.lidar_seq_len

        if(self.config.use_target_point_image == True):
            in_channels += 1

        self.lidar_encoder = LidarEncoder(architecture=lidar_architecture, in_channels=in_channels,
                                          out_features=self.config.perception_output_features)
        if (getattr(config, 'snn_lidar_encoder', True)):
            # Spiking LiDAR encoder with membrane shortcuts. The squeeze-excitation blocks of RegNetY
            # (ReLU + sigmoid gate on the pooled channels) stay non-spiking, RegNetX has none.
            assert lidar_architecture.startswith(('regnet', 'resnet')), 'The spiking LiDAR encoder supports RegNet and ResNet (BasicBlock).'
            # config.snn_lidar_integer_max = D > 0: integer LIF neurons (I-LIF, 0..D spikes per time step) in the LiDAR encoder,
            # with the leak config.snn_lidar_integer_beta (SpikeYOLO: 0.25). Binary neurons keep beta = 0.6.
            lidar_max_spike = getattr(config, 'snn_lidar_integer_max', 0) or None
            lidar_beta = getattr(config, 'snn_lidar_integer_beta', 0.25) if lidar_max_spike else 0.6
            convert = spiking_regnet if lidar_architecture.startswith('regnet') else spiking_resnet
            self.num_spiking_lidar_layers = convert(self.lidar_encoder._model, self.num_time_steps, max_spike=lidar_max_spike, beta=lidar_beta)

        self.transformer1 = GPT(n_embd=self.image_encoder.features.feature_info[1]['num_chs'],
                            n_head=config.n_head,
                            block_exp=config.block_exp,
                            n_layer=config.n_layer,
                            img_vert_anchors=config.img_vert_anchors,
                            img_horz_anchors=config.img_horz_anchors,
                            lidar_vert_anchors=config.lidar_vert_anchors,
                            lidar_horz_anchors=config.lidar_horz_anchors,
                            seq_len=config.seq_len,
                            embd_pdrop=config.embd_pdrop,
                            attn_pdrop=config.attn_pdrop,
                            resid_pdrop=config.resid_pdrop,
                            config=config, use_velocity=use_velocity)

        self.transformer2 = GPT(n_embd=self.image_encoder.features.feature_info[2]['num_chs'],
                            n_head=config.n_head,
                            block_exp=config.block_exp,
                            n_layer=config.n_layer,
                            img_vert_anchors=config.img_vert_anchors,
                            img_horz_anchors=config.img_horz_anchors,
                            lidar_vert_anchors=config.lidar_vert_anchors,
                            lidar_horz_anchors=config.lidar_horz_anchors,
                            seq_len=config.seq_len,
                            embd_pdrop=config.embd_pdrop,
                            attn_pdrop=config.attn_pdrop,
                            resid_pdrop=config.resid_pdrop,
                            config=config, use_velocity=use_velocity)

        self.transformer3 = GPT(n_embd=self.image_encoder.features.feature_info[3]['num_chs'],
                            n_head=config.n_head,
                            block_exp=config.block_exp,
                            n_layer=config.n_layer,
                            img_vert_anchors=config.img_vert_anchors,
                            img_horz_anchors=config.img_horz_anchors,
                            lidar_vert_anchors=config.lidar_vert_anchors,
                            lidar_horz_anchors=config.lidar_horz_anchors,
                            seq_len=config.seq_len,
                            embd_pdrop=config.embd_pdrop,
                            attn_pdrop=config.attn_pdrop,
                            resid_pdrop=config.resid_pdrop,
                            config=config, use_velocity=use_velocity)

        self.transformer4 = GPT(n_embd=self.image_encoder.features.feature_info[4]['num_chs'],
                            n_head=config.n_head,
                            block_exp=config.block_exp,
                            n_layer=config.n_layer,
                            img_vert_anchors=config.img_vert_anchors,
                            img_horz_anchors=config.img_horz_anchors,
                            lidar_vert_anchors=config.lidar_vert_anchors,
                            lidar_horz_anchors=config.lidar_horz_anchors,
                            seq_len=config.seq_len,
                            embd_pdrop=config.embd_pdrop,
                            attn_pdrop=config.attn_pdrop,
                            resid_pdrop=config.resid_pdrop,
                            config=config, use_velocity=use_velocity)

        if(self.image_encoder.features.feature_info[4]['num_chs'] != self.config.perception_output_features):
            self.change_channel_conv_image = nn.Conv2d(self.image_encoder.features.feature_info[4]['num_chs'], self.config.perception_output_features, (1, 1))
            self.change_channel_conv_lidar = nn.Conv2d(self.image_encoder.features.feature_info[4]['num_chs'], self.config.perception_output_features, (1, 1))
        else:
            self.change_channel_conv_image = nn.Sequential()
            self.change_channel_conv_lidar = nn.Sequential()

        # FPN fusion
        channel = self.config.bev_features_chanels
        self.relu = nn.ReLU(inplace=True)
        # top down
        self.upsample = nn.Upsample(scale_factor=self.config.bev_upsample_factor, mode='bilinear', align_corners=False)
        self.up_conv5 = nn.Conv2d(channel, channel, (1, 1))
        self.up_conv4 = nn.Conv2d(channel, channel, (1, 1))
        self.up_conv3 = nn.Conv2d(channel, channel, (1, 1))
        
        # lateral
        self.c5_conv = nn.Conv2d(self.config.perception_output_features, channel, (1, 1))

        # Spiking decoders: the top down path, the depth / semantic / BEV decoders and the CenterNet heads are spiking
        # and the backbone returns its outputs per time step (T*B, ...). The readouts average over time.
        self.spiking_decoders = getattr(config, 'snn_decoders', True)
        if (self.spiking_decoders):
            T = self.num_time_steps
            dec = decoder_neuron_args(config) # integer LIF neurons in the decoders / heads with config.snn_decoder_integer_max
            self.top_down_input_lif = MultiStepLIF(T, **dec) # the LiDAR features are real-valued (membrane shortcuts)
            self.c5_bn, self.up_conv5_bn, self.up_conv4_bn, self.up_conv3_bn = [nn.BatchNorm2d(channel) for _ in range(4)]
            self.c5_lif, self.up_conv5_lif, self.up_conv4_lif, self.up_conv3_lif = [MultiStepLIF(T, **dec) for _ in range(4)]
            # Upsampling of the spiking top down path (config.snn_topdown_upsample):
            # 'nearest': upsample the spikes, then 1x1 conv. With only 1x1 convs the 64x64 BEV features are constant over
            #            8x8 blocks (the resolution of the LiDAR features), which costs BEV accuracy.
            # 'bilinear': as the original TransFuser. The 1x1 conv runs on the spikes and its output is upsampled, which is
            #            the same as upsampling first (both are linear and commute), but the conv receives binary spikes.
            self.topdown_upsample_mode = getattr(config, 'snn_topdown_upsample', 'nearest')
            assert self.topdown_upsample_mode in ('nearest', 'bilinear'), self.topdown_upsample_mode
            self.spike_upsample = nn.Upsample(scale_factor=self.config.bev_upsample_factor, mode='nearest')
            self.feature_upsample = nn.Upsample(scale_factor=self.config.bev_upsample_factor, mode='bilinear', align_corners=False)

    def top_down(self, x):

        if (self.spiking_decoders and self.topdown_upsample_mode == 'bilinear'):
            p5 = self.c5_lif(self.c5_bn(self.c5_conv(self.top_down_input_lif(x))))
            p4 = self.up_conv5_lif(self.up_conv5_bn(self.feature_upsample(self.up_conv5(p5))))
            p3 = self.up_conv4_lif(self.up_conv4_bn(self.feature_upsample(self.up_conv4(p4))))
            p2 = self.up_conv3_lif(self.up_conv3_bn(self.feature_upsample(self.up_conv3(p3))))
            return p2, p3, p4, p5

        if (self.spiking_decoders):
            p5 = self.c5_lif(self.c5_bn(self.c5_conv(self.top_down_input_lif(x))))
            p4 = self.up_conv5_lif(self.up_conv5_bn(self.up_conv5(self.spike_upsample(p5))))
            p3 = self.up_conv4_lif(self.up_conv4_bn(self.up_conv4(self.spike_upsample(p4))))
            p2 = self.up_conv3_lif(self.up_conv3_bn(self.up_conv3(self.spike_upsample(p3))))
            return p2, p3, p4, p5

        p5 = self.relu(self.c5_conv(x))
        p4 = self.relu(self.up_conv5(self.upsample(p5)))
        p3 = self.relu(self.up_conv4(self.upsample(p4)))
        p2 = self.relu(self.up_conv3(self.upsample(p3)))
        
        return p2, p3, p4, p5

    def forward(self, image, lidar, velocity):
        '''
        Image + LiDAR feature fusion using transformers
        Args:
            image_list (list): list of input images
            lidar_list (list): list of input LiDAR BEV
            velocity (tensor): input velocity from speedometer
        '''

        T = self.num_time_steps
        bz = image.shape[0]
        if (self.input_encoding == 'fuzzy_if'):
            # learnable memberships -> IF neurons (surrogate gradient) -> binary spikes (T*B, ...)
            n_lidar = self.lidar_fuzzy.num_channels
            image_tensor = self.camera_fuzzy(image / 255.0)
            lidar_spikes = self.lidar_fuzzy(lidar[:, :n_lidar])
            rest = lidar[:, n_lidar:].clamp(0, 1)   # target point image: fixed IF neuron
            rest_spikes = if_encode(rest, T, 1.0, self.fuzzy_if_v_init, max_spike=1).to(lidar_spikes.dtype)
            lidar_tensor = torch.cat([lidar_spikes.view(T, bz, -1, *lidar.shape[2:]), rest_spikes.view(T, bz, -1, *lidar.shape[2:])], dim=2).flatten(0, 1)
        elif (self.input_encoding == 'fuzzy'):
            # Memberships of the pixel intensities (0..1) to the camera fuzzy sets (B, 3*M, H, W); the LiDAR input is already
            # the fuzzy height histogram (+ target point image), values in 0..1.
            image_tensor = triangular_memberships(image / 255.0, self.fuzzy_camera_centers)
            if (self.fuzzy_encoder == 'if'):
                # IF neurons (no leak, soft reset, threshold fuzzy_if_threshold, initial potential fuzzy_if_v_init * threshold)
                # driven by the memberships as constant input currents. Camera: binary spikes. LiDAR: the summed memberships
                # per cell and set divided by T (one point = one spike over the T steps), integer spikes; target point image: binary.
                th, v0 = self.fuzzy_if_threshold, self.fuzzy_if_v_init
                counts, rest = lidar[:, :self.fuzzy_lidar_sets], lidar[:, self.fuzzy_lidar_sets:].clamp(0, 1)
                image_tensor = if_encode(image_tensor, T, th, v0, max_spike=1)
                lidar_tensor = torch.cat([if_encode(counts / T, T, th, v0, max_spike=None).view(T, bz, *counts.shape[1:]),
                                          if_encode(rest, T, th, v0, max_spike=1).view(T, bz, *rest.shape[1:])], dim=2).flatten(0, 1)
            elif (self.fuzzy_lidar_mode in ('counts', 'memberships')):
                # integer point counts per height set (+ target point image in 0..1): a count n becomes n spikes spread over the
                # time steps (integer spikes if n > T), the target point image a rate code of its value
                counts, rest = lidar[:, :self.fuzzy_lidar_sets], lidar[:, self.fuzzy_lidar_sets:].clamp(0, 1)
                lidar_tensor = torch.cat([counts / T, rest], dim=1) if self.fuzzy_spikes else torch.cat([counts, rest], dim=1)
            else:
                lidar_tensor = lidar.clamp(0, 1)
            if (self.fuzzy_encoder == 'if'):
                pass # already (T*B, ...) spikes
            elif (self.fuzzy_spikes):
                image_tensor = rate_code(image_tensor, T)
                lidar_tensor = rate_code(lidar_tensor, T)
            else:
                image_tensor = image_tensor.unsqueeze(0).repeat(T, 1, 1, 1, 1).flatten(0, 1)
                lidar_tensor = lidar_tensor.unsqueeze(0).repeat(T, 1, 1, 1, 1).flatten(0, 1)
        else:
            if self.image_encoder.normalize:
                image_tensor = normalize_imagenet(image)
            else:
                image_tensor = image
            lidar_tensor = lidar
            # Direct input encoding: the same input at every time step. Time is flattened into the batch dimension
            # (T*B, C, H, W), so convolutions and batch norms work unchanged.
            image_tensor = image_tensor.unsqueeze(0).repeat(T, 1, 1, 1, 1).flatten(0, 1)
            lidar_tensor = lidar_tensor.unsqueeze(0).repeat(T, 1, 1, 1, 1).flatten(0, 1)

        image_features = self.image_encoder.features.conv1(image_tensor)
        image_features = self.image_encoder.features.bn1(image_features)
        image_features = self.image_encoder.features.act1(image_features)
        image_features = self.image_encoder.features.maxpool(image_features)
        lidar_features = self.lidar_encoder._model.conv1(lidar_tensor)
        lidar_features = self.lidar_encoder._model.bn1(lidar_features)
        lidar_features = self.lidar_encoder._model.act1(lidar_features)
        lidar_features = self.lidar_encoder._model.maxpool(lidar_features)

        image_features = self.image_encoder.features.layer1(image_features)
        lidar_features = self.lidar_encoder._model.layer1(lidar_features)

        # Image fusion at (B, 72, 40, 176)
        # Lidar fusion at (B, 72, 64, 64)
        image_embd_layer1 = self.avgpool_img(image_features)
        lidar_embd_layer1 = self.avgpool_lidar(lidar_features)

        image_features_layer1, lidar_features_layer1 = self.transformer1(image_embd_layer1, lidar_embd_layer1, velocity, T, self.fusion_time_mode)
        image_features_layer1 = F.interpolate(image_features_layer1, size=(image_features.shape[2],image_features.shape[3]), mode='bilinear', align_corners=False)
        lidar_features_layer1 = F.interpolate(lidar_features_layer1, size=(lidar_features.shape[2],lidar_features.shape[3]), mode='bilinear', align_corners=False)
        image_features = image_features + image_features_layer1
        lidar_features = lidar_features + lidar_features_layer1

        image_features = self.image_encoder.features.layer2(image_features)
        lidar_features = self.lidar_encoder._model.layer2(lidar_features)
        # Image fusion at (B, 216, 20, 88)
        # Image fusion at (B, 216, 32, 32)
        image_embd_layer2 = self.avgpool_img(image_features)
        lidar_embd_layer2 = self.avgpool_lidar(lidar_features)
        image_features_layer2, lidar_features_layer2 = self.transformer2(image_embd_layer2, lidar_embd_layer2, velocity, T, self.fusion_time_mode)
        image_features_layer2 = F.interpolate(image_features_layer2, size=(image_features.shape[2],image_features.shape[3]), mode='bilinear', align_corners=False)
        lidar_features_layer2 = F.interpolate(lidar_features_layer2, size=(lidar_features.shape[2],lidar_features.shape[3]), mode='bilinear', align_corners=False)
        image_features = image_features + image_features_layer2
        lidar_features = lidar_features + lidar_features_layer2

        image_features = self.image_encoder.features.layer3(image_features)
        lidar_features = self.lidar_encoder._model.layer3(lidar_features)
        # Image fusion at (B, 576, 10, 44)
        # Image fusion at (B, 576, 16, 16)
        image_embd_layer3 = self.avgpool_img(image_features)
        lidar_embd_layer3 = self.avgpool_lidar(lidar_features)
        image_features_layer3, lidar_features_layer3 = self.transformer3(image_embd_layer3, lidar_embd_layer3, velocity, T, self.fusion_time_mode)
        image_features_layer3 = F.interpolate(image_features_layer3, size=(image_features.shape[2],image_features.shape[3]), mode='bilinear', align_corners=False)
        lidar_features_layer3 = F.interpolate(lidar_features_layer3, size=(lidar_features.shape[2],lidar_features.shape[3]), mode='bilinear', align_corners=False)
        image_features = image_features + image_features_layer3
        lidar_features = lidar_features + lidar_features_layer3

        image_features = self.image_encoder.features.layer4(image_features)
        lidar_features = self.lidar_encoder._model.layer4(lidar_features)
        # Image fusion at (B, 1512, 5, 22)
        # Image fusion at (B, 1512, 8, 8)
        image_embd_layer4 = self.avgpool_img(image_features)
        lidar_embd_layer4 = self.avgpool_lidar(lidar_features)

        image_features_layer4, lidar_features_layer4 = self.transformer4(image_embd_layer4, lidar_embd_layer4, velocity, T, self.fusion_time_mode)
        image_features_layer4 = F.interpolate(image_features_layer4, size=(image_features.shape[2],image_features.shape[3]), mode='bilinear', align_corners=False)
        lidar_features_layer4 = F.interpolate(lidar_features_layer4, size=(lidar_features.shape[2],lidar_features.shape[3]), mode='bilinear', align_corners=False)
        image_features = image_features + image_features_layer4
        lidar_features = lidar_features + lidar_features_layer4

        # Downsamples channels to 512
        image_features = self.change_channel_conv_image(image_features)
        lidar_features = self.change_channel_conv_lidar(lidar_features)

        x4 = lidar_features
        image_features_grid = image_features  # For auxilliary information

        image_features = self.image_encoder.features.global_pool(image_features)
        image_features = torch.flatten(image_features, 1)
        lidar_features = self.lidar_encoder._model.global_pool(lidar_features)
        lidar_features = torch.flatten(lidar_features, 1)

        fused_features = image_features + lidar_features

        features = self.top_down(x4)

        # Rate readout for the GRU (not spiking): average over the time steps.
        fused_features = fused_features.view(T, bz, *fused_features.shape[1:]).mean(0)
        if (not self.spiking_decoders):
            # Non-spiking decoders and heads get the time average as well.
            features = tuple(f.view(T, bz, *f.shape[1:]).mean(0) for f in features)
            image_features_grid = image_features_grid.view(T, bz, *image_features_grid.shape[1:]).mean(0)
        return features, image_features_grid, fused_features


def decoder_neuron_args(config):
    """ Neuron of the spiking top down path, decoders and heads: binary LIF (default), or integer LIF (I-LIF) with
    config.snn_decoder_integer_max = D > 0 and the leak config.snn_decoder_integer_beta (0.25). """
    D = getattr(config, 'snn_decoder_integer_max', 0) or None
    return dict(max_spike=D, beta=getattr(config, 'snn_decoder_integer_beta', 0.25) if D else 0.6)


def make_spiking_decoder(decoder, num_time_steps, max_spike=None, beta=0.6):
    """ Makes a SegDecoder / DepthDecoder spiking: input LIF, conv -> batch norm -> LIF instead of conv -> ReLU, and the last
    conv becomes a readout on the time average (non-spiking). Keeps the conv weights. """
    T = num_time_steps
    decoder.input_lif = MultiStepLIF(T, beta=beta, max_spike=max_spike) # the image features are real-valued (residual stream)
    for name in ['deconv1', 'deconv2']:
        seq = getattr(decoder, name)
        setattr(decoder, name, nn.Sequential(*conv_bn_lif(seq[0], T, max_spike, beta), *conv_bn_lif(seq[2], T, max_spike, beta)))
    decoder.deconv3 = spiking_head(decoder.deconv3, T, max_spike, beta)


def _decoder_upsample(decoder, x, scale_factor):
    if (decoder.spiking):
        return F.interpolate(x, scale_factor=scale_factor, mode='nearest') # keeps the spikes binary
    return F.interpolate(x, scale_factor=scale_factor, mode='bilinear', align_corners=False)


class SegDecoder(nn.Module):
    def __init__(self, config, latent_dim=512):
        super().__init__()
        self.config = config
        self.latent_dim = latent_dim
        self.num_class = config.num_class

        self.deconv1 = nn.Sequential(
                    nn.Conv2d(self.latent_dim, self.config.deconv_channel_num_1, 3, 1, 1),
                    nn.ReLU(True),
                    nn.Conv2d(self.config.deconv_channel_num_1, self.config.deconv_channel_num_2, 3, 1, 1),
                    nn.ReLU(True),
                    )
        self.deconv2 = nn.Sequential(
                    nn.Conv2d(self.config.deconv_channel_num_2, self.config.deconv_channel_num_3, 3, 1, 1),
                    nn.ReLU(True),
                    nn.Conv2d(self.config.deconv_channel_num_3, self.config.deconv_channel_num_3, 3, 1, 1),
                    nn.ReLU(True),
                    )
        self.deconv3 = nn.Sequential(
                    nn.Conv2d(self.config.deconv_channel_num_3, self.config.deconv_channel_num_3, 3, 1, 1),
                    nn.ReLU(True),
                    nn.Conv2d(self.config.deconv_channel_num_3, self.num_class, 3, 1, 1),
                    )

        self.spiking = getattr(config, 'snn_decoders', True)
        if (self.spiking):
            make_spiking_decoder(self, getattr(config, 'snn_time_steps', 4), **decoder_neuron_args(config))

    def forward(self, x):
        if (self.spiking):
            x = self.input_lif(x) # (T*B, C, H, W) -> spikes, the readout in deconv3 averages over time
        x = self.deconv1(x)
        x = _decoder_upsample(self, x, self.config.deconv_scale_factor_1)
        x = self.deconv2(x)
        x = _decoder_upsample(self, x, self.config.deconv_scale_factor_2)
        x = self.deconv3(x)

        return x


class DepthDecoder(nn.Module):
    def __init__(self, config, latent_dim=512):
        super().__init__()
        self.config = config
        self.latent_dim = latent_dim

        self.deconv1 = nn.Sequential(
                    nn.Conv2d(self.latent_dim, self.config.deconv_channel_num_1, 3, 1, 1),
                    nn.ReLU(True),
                    nn.Conv2d(self.config.deconv_channel_num_1, self.config.deconv_channel_num_2, 3, 1, 1),
                    nn.ReLU(True),
                    )
        self.deconv2 = nn.Sequential(
                    nn.Conv2d(self.config.deconv_channel_num_2, self.config.deconv_channel_num_3, 3, 1, 1),
                    nn.ReLU(True),
                    nn.Conv2d(self.config.deconv_channel_num_3, self.config.deconv_channel_num_3, 3, 1, 1),
                    nn.ReLU(True),
                    )
        self.deconv3 = nn.Sequential(
                    nn.Conv2d(self.config.deconv_channel_num_3, self.config.deconv_channel_num_3, 3, 1, 1),
                    nn.ReLU(True),
                    nn.Conv2d(self.config.deconv_channel_num_3, 1, 3, 1, 1),
                    )

        self.spiking = getattr(config, 'snn_decoders', True)
        if (self.spiking):
            make_spiking_decoder(self, getattr(config, 'snn_time_steps', 4), **decoder_neuron_args(config))

    def forward(self, x):
        if (self.spiking):
            x = self.input_lif(x) # (T*B, C, H, W) -> spikes, the readout in deconv3 averages over time
        x = self.deconv1(x)
        x = _decoder_upsample(self, x, self.config.deconv_scale_factor_1)
        x = self.deconv2(x)
        x = _decoder_upsample(self, x, self.config.deconv_scale_factor_2)
        x = self.deconv3(x)
        x = torch.sigmoid(x).squeeze(1)

        return x


class GPT(nn.Module):
    """  the full GPT language model, with a context size of block_size """

    def __init__(self, n_embd, n_head, block_exp, n_layer, 
                    img_vert_anchors, img_horz_anchors, 
                    lidar_vert_anchors, lidar_horz_anchors,
                    seq_len, 
                    embd_pdrop, attn_pdrop, resid_pdrop, config, use_velocity=True):
        super().__init__()
        self.n_embd = n_embd
        # We currently only support seq len 1
        self.seq_len = 1
        
        self.img_vert_anchors = img_vert_anchors
        self.img_horz_anchors = img_horz_anchors
        self.lidar_vert_anchors = lidar_vert_anchors
        self.lidar_horz_anchors = lidar_horz_anchors
        self.config = config

        # positional embedding parameter (learnable), image + lidar
        self.pos_emb = nn.Parameter(torch.zeros(1, self.seq_len * img_vert_anchors * img_horz_anchors + self.seq_len * lidar_vert_anchors * lidar_horz_anchors, n_embd))
        
        # velocity embedding
        self.use_velocity = use_velocity
        if(use_velocity == True):
            self.vel_emb = nn.Linear(self.seq_len, n_embd)

        self.drop = nn.Dropout(embd_pdrop)

        # transformer
        use_batchnorm = getattr(config, 'snn_transformer_batchnorm', True)
        # config.snn_fusion_integer_max = D > 0: integer spikes (I-LIF, leak config.snn_fusion_integer_beta) in all transformer neurons
        integer_max = getattr(config, 'snn_fusion_integer_max', 0)
        integer_beta = getattr(config, 'snn_fusion_integer_beta', 0.25)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, 
                        block_exp, attn_pdrop, resid_pdrop, use_batchnorm, integer_max, integer_beta)
                        for layer in range(n_layer)])
        
        # decoder head
        self.ln_f = TokenBN(n_embd) if use_batchnorm else nn.LayerNorm(n_embd)

        self.block_size = self.seq_len
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=self.config.gpt_linear_layer_init_mean, std=self.config.gpt_linear_layer_init_std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(self.config.gpt_layer_norm_init_weight)

    def forward(self, image_tensor, lidar_tensor, velocity, num_time_steps=4, time_mode='per_step'):
        """
        Args:
            image_tensor (tensor): T*B*seq_len, C, H, W (time flattened into the batch dimension)
            lidar_tensor (tensor): T*B*seq_len, C, H, W
            velocity (tensor): ego-velocity (B, 1)
            num_time_steps (int): number of time steps T
            time_mode (str): 'per_step' gives every time step its own output, 'mean' averages the output over time
                             and gives every time step the same output (the behaviour of transfuser1.py)
        """
        T = num_time_steps
        bz = lidar_tensor.shape[0] // T
        lidar_h, lidar_w = lidar_tensor.shape[2:4]
        img_h, img_w = image_tensor.shape[2:4]
        n_img_tokens = self.seq_len * self.img_vert_anchors * self.img_horz_anchors
        n_tokens = n_img_tokens + self.seq_len * self.lidar_vert_anchors * self.lidar_horz_anchors

        assert self.seq_len == 1
        image_tensor = image_tensor.view(T * bz, self.seq_len, -1, img_h, img_w).permute(0,1,3,4,2).contiguous().view(T, bz, -1, self.n_embd)
        lidar_tensor = lidar_tensor.view(T * bz, self.seq_len, -1, lidar_h, lidar_w).permute(0,1,3,4,2).contiguous().view(T, bz, -1, self.n_embd)

        token_embeddings = torch.cat((image_tensor, lidar_tensor), dim=2) # (T, B, L, C)

        # project velocity to n_embed
        if(self.use_velocity==True):
            velocity_embeddings = self.vel_emb(velocity) # (B, C)
            # add (learnable) positional embedding and velocity embedding for all tokens
            x = self.pos_emb + token_embeddings + velocity_embeddings.unsqueeze(1) #(T, B, L, C)
        else:
            x = self.pos_emb + token_embeddings

        if (time_mode == 'mean'):
            # All time steps have the same input here, one dropout mask for all of them as in transfuser1.py.
            x = self.drop(x[0]).unsqueeze(0).repeat(T, 1, 1, 1)
        else:
            x = self.drop(x)

        x = self.blocks(x) # (T, B, L, C)

        if (time_mode == 'mean'):
            x = self.ln_f(x.mean(0)).unsqueeze(0).repeat(T, 1, 1, 1)
        else:
            x = self.ln_f(x)

        x = x.reshape(T * bz, n_tokens, self.n_embd)

        image_tensor_out = x[:, :n_img_tokens, :].contiguous().view(T * bz * self.seq_len, -1, img_h, img_w)
        lidar_tensor_out = x[:, n_img_tokens:, :].contiguous().view(T * bz * self.seq_len, -1, lidar_h, lidar_w)

        return image_tensor_out, lidar_tensor_out

        
class ImageCNN(nn.Module):
    """ 
    Encoder network for image input list.
    Args:
        architecture (string): Vision architecture to be used from the TIMM model library.
        normalize (bool): whether the input images should be normalized
    """

    def __init__(self, architecture, normalize=True, out_features=512):
        super().__init__()
        self.normalize = normalize
        self.features = timm.create_model(architecture, pretrained=True)
        self.features.fc = None
        # Delete parts of the networks we don't want
        if (architecture.startswith('regnet')): # Rename modules so we can use the same code
            self.features.conv1 = self.features.stem.conv
            self.features.bn1  = self.features.stem.bn
            self.features.act1 = nn.Sequential() #The Relu is part of the batch norm here.
            self.features.maxpool =  nn.Sequential()
            self.features.layer1 =self.features.s1
            self.features.layer2 =self.features.s2
            self.features.layer3 =self.features.s3
            self.features.layer4 =self.features.s4
            self.features.global_pool = nn.AdaptiveAvgPool2d(output_size=1)
            self.features.head = nn.Sequential()

        elif (architecture.startswith('convnext')):
            self.features.conv1 = self.features.stem._modules['0']
            self.features.bn1 = self.features.stem._modules['1']
            self.features.act1 = nn.Sequential()  # Don't see any activatin function after the stem. Need to verify
            self.features.maxpool = nn.Sequential()
            self.features.layer1 = self.features.stages._modules['0']
            self.features.layer2 = self.features.stages._modules['1']
            self.features.layer3 = self.features.stages._modules['2']
            self.features.layer4 = self.features.stages._modules['3']
            self.features.global_pool = self.features.head
            self.features.global_pool.flatten = nn.Sequential()
            self.features.global_pool.fc = nn.Sequential()
            self.features.head = nn.Sequential()
            # ConvNext don't have the 0th entry that res nets use.
            self.features.feature_info.append(self.features.feature_info[3])
            self.features.feature_info[3] = self.features.feature_info[2]
            self.features.feature_info[2] = self.features.feature_info[1]
            self.features.feature_info[1] = self.features.feature_info[0]

            #This layer norm is not pretrained anymore but that shouldn't matter since it is the last layer in the network.
            _tmp = self.features.global_pool.norm
            self.features.global_pool.norm = nn.LayerNorm((out_features,1,1), _tmp.eps, _tmp.elementwise_affine)


def torchvision_regnet_to_timm(tv_state_dict):
    """ Maps the parameter names of a torchvision RegNet (stem.0/1, trunk_output.blockS.blockS-J.{proj,f.a,f.b,f.c}.0/1, fc)
    to timm's RegNet (stem.conv/bn, sS.b{J+1}.{downsample,conv1,conv2,conv3}.conv/bn, head.fc). """
    blocks = {'proj': 'downsample', 'f.a': 'conv1', 'f.b': 'conv2', 'f.c': 'conv3'}
    layers = {'0': 'conv', '1': 'bn'}
    out = {}
    for k, v in tv_state_dict.items():
        if k.startswith('stem.'):
            _, idx, rest = k.split('.', 2)
            out[f'stem.{layers[idx]}.{rest}'] = v
        elif k.startswith('fc.'):
            out['head.' + k] = v
        else:
            # trunk_output.block2.block2-0.f.a.1.running_mean
            _, stage, block, rest = k.split('.', 3)
            s = int(stage[len('block'):])
            j = int(block.split('-')[1])
            for tv_name, timm_name in blocks.items():
                if rest.startswith(tv_name + '.'):
                    idx, param = rest[len(tv_name) + 1:].split('.', 1)
                    out[f's{s}.b{j + 1}.{timm_name}.{layers[idx]}.{param}'] = v
                    break
            else:
                raise KeyError(k)
    return out


def load_torchvision_regnetx_3_2gf_v2(regnet, architecture):
    """ Loads torchvision's RegNet_X_3_2GF IMAGENET1K_V2 weights (81.196% top-1) into a timm regnetx_032 (the ImageCNN features).
    All backbone parameters and batch norm statistics are replaced; the classification head is not used by TransFuser. """
    assert architecture == 'regnetx_032', 'torchvision_v2 weights are RegNetX-3.2GF (timm regnetx_032)'
    from torchvision.models import RegNet_X_3_2GF_Weights
    tv_state_dict = RegNet_X_3_2GF_Weights.IMAGENET1K_V2.get_state_dict(progress=False)
    state_dict = {k: v for k, v in torchvision_regnet_to_timm(tv_state_dict).items() if not k.startswith('head.')}
    own = regnet.state_dict()
    for k, v in state_dict.items():
        assert k in own and own[k].shape == v.shape, (k, v.shape)
    result = regnet.load_state_dict(state_dict, strict=False)
    # every stem / stage tensor must come from the checkpoint (conv1, bn1, layer1-4 are aliases of stem / s1-s4 in ImageCNN)
    missing = [k for k in result.missing_keys if k.split('.')[0] in ('stem', 's1', 's2', 's3', 's4')]
    assert not missing and not result.unexpected_keys, (missing[:5], result.unexpected_keys[:5])
    return len(state_dict)


def triangular_memberships(x, centers):
    """ Memberships of x (B, C, H, W) to triangular fuzzy sets with evenly spaced centers (M,): (B, C*M, H, W), channel
    order (c, set). Half width = spacing, values outside the range belong to the edge sets, the memberships sum to 1 and
    sum(c_i * mu_i(x)) = x (piecewise linear interpolation). """
    width = centers[1] - centers[0]
    x = x.clamp(float(centers[0]), float(centers[-1])).unsqueeze(2)                      # (B, C, 1, H, W)
    mu = (1.0 - (x - centers.view(1, 1, -1, 1, 1)).abs() / width).clamp(min=0)          # (B, C, M, H, W)
    return mu.flatten(1, 2)


def rate_code(m, num_time_steps):
    """ Deterministic rate code of values m >= 0 (B, ...): floor(m * T + 0.5) spikes spread evenly over the T time steps
    (cumulative count floor(m * (t + 1) + 0.5)); binary for m <= 1, integer spike counts for larger m (m = n / T gives
    exactly n spikes for an integer n). Returns (T*B, ...). """
    T = num_time_steps
    steps = torch.arange(1, T + 1, device=m.device, dtype=m.dtype).view(T, *([1] * m.dim()))
    cumulative = torch.floor(m.unsqueeze(0) * steps + 0.5)
    spikes = cumulative - torch.cat([torch.zeros_like(cumulative[:1]), cumulative[:-1]], dim=0)
    return spikes.flatten(0, 1)


def if_encode(current, num_time_steps, threshold=1.0, v_init=0.5, max_spike=1):
    """ Integrate-and-fire encoding: a constant input current (B, ...) drives one IF neuron per element for T steps:
        v_t = v_{t-1} + current, s_t = clip(floor(v_t / threshold), 0, max_spike) (max_spike=None: no upper limit),
        v_t <- v_t - threshold * s_t (soft reset), v_0 = v_init * threshold, no leak.
    With threshold 1 and v_init 0.5, binary: floor(T * current + 0.5) spikes for current in [0, 1], the same spikes as
    rate_code. Returns (T*B, ...) spikes (no gradient: the inputs are data). """
    with torch.no_grad():
        v = torch.full_like(current, v_init * threshold)
        spikes = []
        for _ in range(num_time_steps):
            v = v + current
            s = torch.floor(v / threshold).clamp(min=0)
            if max_spike is not None:
                s = s.clamp(max=max_spike)
            v = v - threshold * s
            spikes.append(s)
        return torch.stack(spikes, dim=0).flatten(0, 1)


def _inverse_softplus(y):
    return y + torch.log(-torch.expm1(-y))


class FuzzyIFEncoder(nn.Module):
    """ Learnable fuzzy encoding of C input channels with values in [0, 1] (B, C, H, W) -> spikes (T*B, C*M, H, W):
      memberships: M triangular sets per channel, centres c_1 < .. < c_M (learnable: c_1 and positive increments), half widths w_m
                   (learnable, positive), mu_m(x) = max(0, 1 - |x - c_m| / w_m); the first / last set is a shoulder (1 below
                   c_1 / above c_M). empty_is_zero: x = 0 (no input, e.g. an empty LiDAR cell) gives no membership.
      IF neurons: one per channel and set, input current g_m * mu_m(x) at every time step (learnable gain g, = 1 / threshold),
                   no leak, threshold 1, soft reset, initial potential v_init, binary spikes, arctan surrogate gradient
                   (the LIF neuron of this file with beta = 1), so the membership parameters are trained through the spikes.
    Channel order of the output: (input channel, set). """

    def __init__(self, num_channels, centers, num_time_steps, learnable=True, empty_is_zero=False, v_init=0.5, lr_scale=1.0):
        super().__init__()
        C, M = num_channels, len(centers)
        self.num_channels, self.num_sets, self.num_outputs = C, M, C * M
        self.num_time_steps, self.empty_is_zero, self.v_init = num_time_steps, empty_is_zero, v_init
        c = torch.tensor([float(x) for x in centers])
        spacing = (c[1:] - c[:-1]).mean() if M > 1 else torch.tensor(1.0)
        self.start = nn.Parameter(c[0].repeat(C).clone(), requires_grad=learnable)
        self.raw_increments = nn.Parameter(_inverse_softplus(c[1:] - c[:-1]).repeat(C, 1).clone(), requires_grad=learnable)
        self.raw_widths = nn.Parameter(_inverse_softplus(spacing).repeat(C, M).clone(), requires_grad=learnable)
        self.log_gain = nn.Parameter(torch.zeros(C, M), requires_grad=learnable)
        self.neuron = LIF(1.0, 1.0, persistent=False)   # beta = 1: integrate-and-fire
        # train.make_param_groups: learning rate lr_scale * lr and no weight decay for the membership parameters
        for p in self.parameters():
            p._lr_scale = lr_scale

    def centers(self):
        increments = F.softplus(self.raw_increments)
        return torch.cat([self.start[:, None], self.start[:, None] + torch.cumsum(increments, dim=1)], dim=1)   # (C, M)

    def memberships(self, x):
        C, M = self.num_channels, self.num_sets
        d = x.float().unsqueeze(2) - self.centers().view(1, C, M, 1, 1)          # (B, C, M, H, W)
        mu = (1.0 - d.abs() / F.softplus(self.raw_widths).view(1, C, M, 1, 1)).clamp(min=0)
        first = torch.where(d[:, :, :1] <= 0, torch.ones_like(mu[:, :, :1]), mu[:, :, :1])
        last = torch.where(d[:, :, -1:] >= 0, torch.ones_like(mu[:, :, -1:]), mu[:, :, -1:])
        mu = torch.cat([first, mu[:, :, 1:-1], last], dim=2) if M > 1 else torch.ones_like(mu)
        if self.empty_is_zero:
            mu = mu * (x > 0).unsqueeze(2).to(mu.dtype)
        return mu                                                                   # (B, C, M, H, W)

    def forward(self, x):
        T = self.num_time_steps
        current = (self.memberships(x) * self.log_gain.exp().view(1, self.num_channels, self.num_sets, 1, 1)).flatten(1, 2)
        x_seq = current.unsqueeze(0).expand(T, *current.shape)
        x_seq = torch.cat([x_seq[:1] + self.v_init, x_seq[1:]], dim=0)            # initial potential v_init
        return _neuron_multi_step(self.neuron, x_seq, ternary=False).flatten(0, 1)


def expand_stem_for_memberships(features, centers):
    """ Replaces the first convolution (3 input channels, ImageNet-normalized pixels) of a timm RegNet / ImageCNN by one with
    3*M input channels (memberships of the pixel intensities in 0..1) that computes exactly the same output when the
    memberships are fed as currents: x_norm = (x - mean) / std = sum_i ((c_i - mean) / std) * mu_i(x), so
    W'[:, (c, i)] = W[:, c] * (c_i - mean_c) / std_c. """
    old = features.conv1
    M = len(centers)
    new = nn.Conv2d(3 * M, old.out_channels, old.kernel_size, old.stride, old.padding, old.dilation, old.groups, old.bias is not None)
    mean = torch.tensor([0.485, 0.456, 0.406]); std = torch.tensor([0.229, 0.224, 0.225])
    with torch.no_grad():
        scale = (centers.cpu().view(1, -1) - mean.view(-1, 1)) / std.view(-1, 1)          # (3, M)
        w = old.weight.unsqueeze(2) * scale.view(1, 3, M, 1, 1).to(old.weight.dtype)     # (out, 3, M, k, k)
        new.weight.copy_(w.flatten(1, 2))
        if old.bias is not None:
            new.bias.copy_(old.bias)
    features.conv1 = new
    if hasattr(features, 'stem') and getattr(features.stem, 'conv', None) is old:
        features.stem.conv = new
    return new


def normalize_imagenet(x):
    """ Normalize input images according to ImageNet standards.
    Args:
        x (tensor): input images
    """
    x = x.clone()
    x[:, 0] = ((x[:, 0] / 255.0) - 0.485) / 0.229
    x[:, 1] = ((x[:, 1] / 255.0) - 0.456) / 0.224
    x[:, 2] = ((x[:, 2] / 255.0) - 0.406) / 0.225
    return x


class LidarEncoder(nn.Module):
    """
    Encoder network for LiDAR input list
    Args:
        architecture (string): Vision architecture to be used from the TIMM model library.
        in_channels: input channels
    """

    def __init__(self, architecture, in_channels=2, out_features=512):
        super().__init__()

        self._model = timm.create_model(architecture, pretrained=False)
        self._model.fc = None

        if (architecture.startswith('regnet')): # Rename modules so we can use the same code
            self._model.conv1 = self._model.stem.conv
            self._model.bn1  = self._model.stem.bn
            self._model.act1 = nn.Sequential()
            self._model.maxpool =  nn.Sequential()
            self._model.layer1 = self._model.s1
            self._model.layer2 = self._model.s2
            self._model.layer3 = self._model.s3
            self._model.layer4 = self._model.s4
            self._model.global_pool = nn.AdaptiveAvgPool2d(output_size=1)
            self._model.head = nn.Sequential()

        elif (architecture.startswith('convnext')):
            self._model.conv1 = self._model.stem._modules['0']
            self._model.bn1 = self._model.stem._modules['1']
            self._model.act1 = nn.Sequential()
            self._model.maxpool = nn.Sequential()
            self._model.layer1 = self._model.stages._modules['0']
            self._model.layer2 = self._model.stages._modules['1']
            self._model.layer3 = self._model.stages._modules['2']
            self._model.layer4 = self._model.stages._modules['3']
            self._model.global_pool = self._model.head
            self._model.global_pool.flatten = nn.Sequential()
            self._model.global_pool.fc = nn.Sequential()
            self._model.head = nn.Sequential()
            _tmp = self._model.global_pool.norm
            self._model.global_pool.norm = nn.LayerNorm((out_features,1,1), _tmp.eps, _tmp.elementwise_affine)

        # Change the first conv layer so that it matches the amount of channels in the LiDAR
        # Timm might be able to do this automatically
        _tmp = self._model.conv1
        use_bias = (_tmp.bias != None)
        self._model.conv1 = nn.Conv2d(in_channels, out_channels=_tmp.out_channels,
            kernel_size=_tmp.kernel_size, stride=_tmp.stride, padding=_tmp.padding, bias=use_bias)
        # Need to delete the old conv_layer to avoid unused parameters
        if architecture.startswith('convnext'):
          del self._model.stem._modules['0']
        elif architecture.startswith('regnet'):
          del self._model.stem.conv
        torch.cuda.empty_cache()
        if(use_bias):
            self._model.conv1.bias = _tmp.bias

        del _tmp


# class SelfAttention(nn.Module):
#     """
#     A vanilla multi-head masked self-attention layer with a projection at the end.
#     """

#     def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop):
#         super().__init__()
#         assert n_embd % n_head == 0
#         # key, query, value projections for all heads
#         self.key = nn.Linear(n_embd, n_embd)
#         self.query = nn.Linear(n_embd, n_embd)
#         self.value = nn.Linear(n_embd, n_embd)
#         # regularization
#         self.attn_drop = nn.Dropout(attn_pdrop)
#         self.resid_drop = nn.Dropout(resid_pdrop)
#         # output projection
#         self.proj = nn.Linear(n_embd, n_embd)
#         self.n_head = n_head

#     def forward(self, x):
#         B, T, C = x.size()

#         # calculate query, key, values for all heads in batch and move head forward to be the batch dim
#         k = self.key(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
#         q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
#         v = self.value(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

#         # self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
#         att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
#         att = F.softmax(att, dim=-1)
#         att = self.attn_drop(att)
#         y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
#         y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

#         # output projection
#         y = self.resid_drop(self.proj(y))
#         return y


# class Block(nn.Module):
#     """ an unassuming Transformer block """

#     def __init__(self, n_embd, n_head, block_exp, attn_pdrop, resid_pdrop):
#         super().__init__()
#         self.ln1 = nn.LayerNorm(n_embd)
#         self.ln2 = nn.LayerNorm(n_embd)
#         self.attn = SelfAttention(n_embd, n_head, attn_pdrop, resid_pdrop)
#         self.mlp = nn.Sequential(
#             nn.Linear(n_embd, block_exp * n_embd),
#             nn.ReLU(True), # changed from GELU
#             nn.Linear(block_exp * n_embd, n_embd),
#             nn.Dropout(resid_pdrop),
#         )

#     def forward(self, x):
#         x = x + self.attn(self.ln1(x))
#         x = x + self.mlp(self.ln2(x))

#         return x





######################################################################

class PseudoSpikeRect(th.autograd.Function):
    """ Pseudo-gradient function for spike - Derivative of Rect Function """
    @staticmethod
    def forward(ctx, input_, x):
        ctx.save_for_backward(input_,)
        dtype = input_.dtype # keep the input precision instead of forcing float32
        out = (x >= 0).to(dtype) * (input_ > 0).to(dtype) - (x < 0).to(dtype) * (input_ < 0).to(dtype)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (input_,) = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad = (
                2
                / 2
                / (1 + (th.pi / 2 * 2 * input_).pow(2))
                * grad_input
        )
        return grad, None


def atan():
    """ArcTan surrogate gradient enclosed with a parameterized slope."""
    def inner(x, x_):
        return PseudoSpikeRect.apply(x, x_)
    return inner


# define a neuron (stateless: membrane potential is passed in/out explicitly)
class IF(nn.Module):
    def __init__(self, beta, vth):
        super(IF, self).__init__()
        self.vth = vth
        self.vthp = vth
        self.vthn = vth
        self.register_buffer("beta", th.tensor(float(beta)))   # buffer so .to(device) moves it
        self.pseudo_spike = atan()

    def _spike(self, vmem):
        mem_shift = (vmem >= 0) * (vmem - self.vthp) + (vmem < 0) * (vmem + self.vthn)
        return self.pseudo_spike(mem_shift, th.sign(vmem))

    def forward(self, input_, vmem=None):
        if vmem is None or vmem.shape != input_.shape:
            vmem = th.zeros_like(input_)
        reset = self._spike(vmem).detach()
        new_vmem = (self.beta.clamp(0, 1) * vmem + input_
                    - (reset >= 0).float() * reset * self.vthp
                    - (reset < 0).float() * reset * self.vthn)
        return self._spike(new_vmem), new_vmem

    def multi_step(self, x_seq):
        """ x_seq (T, ...) -> ternary spikes (T, ...), the same as calling forward for every time step. """
        return _neuron_multi_step(self, x_seq, ternary=True)


class ATanSpike(th.autograd.Function):
    """ Binary spike (input_ > 0) with the same arctan pseudo-gradient as PseudoSpikeRect """
    @staticmethod
    def forward(ctx, input_):
        ctx.save_for_backward(input_,)
        return (input_ > 0).to(input_.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (input_,) = ctx.saved_tensors
        return grad_output / (1 + (th.pi * input_).pow(2))


# binary neuron (spikes in {0, 1}) with the same update and reset rule as IF:
# v_t = beta * v_{t-1} + input_t - vth * spike_{t-1}
class LIF(nn.Module):
    def __init__(self, beta, vth, persistent=True):
        super(LIF, self).__init__()
        self.vth = vth
        # beta is a constant. persistent=False keeps it out of the state_dict (the transformer neurons keep it
        # so that checkpoints of transfuser1.py still load).
        self.register_buffer("beta", th.tensor(float(beta)), persistent=persistent)

    def forward(self, input_, vmem=None):
        if vmem is None or vmem.shape != input_.shape:
            vmem = th.zeros_like(input_)
        reset = ATanSpike.apply(vmem - self.vth).detach()
        new_vmem = self.beta.clamp(0, 1) * vmem + input_ - reset * self.vth
        return ATanSpike.apply(new_vmem - self.vth), new_vmem

    def multi_step(self, x_seq):
        """ x_seq (T, ...) -> spikes (T, ...), the same as calling forward for every time step. """
        return _neuron_multi_step(self, x_seq, ternary=False)


# Integer LIF neuron (I-LIF, SpikeYOLO dynamics, see _integer_neuron_multi_step) for the spiking transformers: spikes in
# {min_spike, .., max_spike} (signed for the neurons that were ternary). beta is a buffer, as in LIF / IF.
class IntLIF(nn.Module):
    def __init__(self, beta, vth, max_spike, min_spike=0):
        super(IntLIF, self).__init__()
        self.vth, self.max_spike, self.min_spike = vth, max_spike, min_spike
        self.register_buffer("beta", th.tensor(float(beta)))

    def multi_step(self, x_seq):
        """ x_seq (T, ...) -> integer spikes (T, ...) """
        return _integer_neuron_multi_step(self, x_seq, self.max_spike, self.min_spike)


######################################################################
# Fused CUDA kernels (CuPy, built with the kernel generator of SpikingJelly) for all spiking neurons: the ternary IF
# neuron and the binary LIF neuron (transformers, encoders, decoders, heads). One thread per neuron runs over all time
# steps, only the membrane potential h is saved for the backward pass. The dynamics are exactly the ones of IF.forward / LIF.forward:
#     h_t = beta * h_{t-1} + x_t - vth * s_{t-1}          (reset after the leak, h_{-1} = s_{-1} = 0)
#     ternary: s_t = +1 if h_t > vth, -1 if h_t < -vth, else 0      binary: s_t = 1 if h_t > vth, else 0
#     surrogate: ds_t/dh_t = 1 / (1 + (pi * m_t)^2), m_t = h_t - vth (ternary: h_t + vth for h_t < 0)
#     the reset is detached, so dL/dh_t = dL/ds_t * ds_t/dh_t + beta * dL/dh_{t+1} and dL/dx_t = dL/dh_t.
# The arithmetic uses explicitly rounded intrinsics in the order of the PyTorch code, so the results are bit-identical.

_fused_neuron_kernels = {}


def _fused_neuron_kernel(ternary, backward):
    key = (ternary, backward)
    if key in _fused_neuron_kernels:
        return _fused_neuron_kernels[key]
    from spikingjelly.activation_based.auto_cuda import base as sj_base
    name = f"transformer_{'ternary' if ternary else 'binary'}_neuron_{'bptt' if backward else 'fptt'}"
    kernel = sj_base.CKernel2D(kernel_name=name, reverse=backward)
    if (not backward):
        kernel.add_param(ctype='const float *', cname='x_seq')
        kernel.add_param(ctype='float *', cname='h_seq')
        kernel.add_param(ctype='float *', cname='spike_seq')
        kernel.add_param(ctype='const float &', cname='v_th')
        kernel.add_param(ctype='const float &', cname='beta')
        kernel.pre_core = '''
                float v = 0.0f;
                float s_prev = 0.0f;
        '''
        fire = ('const float s = (h > v_th) ? 1.0f : ((h < -v_th) ? -1.0f : 0.0f);' if ternary
                else 'const float s = (__fsub_rn(h, v_th) > 0.0f) ? 1.0f : 0.0f;')
        kernel.core = f'''
                    const float h = __fsub_rn(__fadd_rn(__fmul_rn(beta, v), x_seq[t]), __fmul_rn(s_prev, v_th));
                    h_seq[t] = h;
                    {fire}
                    spike_seq[t] = s;
                    v = h;
                    s_prev = s;
        '''
    else:
        kernel.add_param(ctype='const float *', cname='grad_spike_seq')
        kernel.add_param(ctype='const float *', cname='h_seq')
        kernel.add_param(ctype='float *', cname='grad_x_seq')
        kernel.add_param(ctype='const float &', cname='v_th')
        kernel.add_param(ctype='const float &', cname='beta')
        kernel.pre_core = '''
                float grad_h = 0.0f;
        '''
        if (ternary): # PseudoSpikeRect: 2 / 2 / (1 + (pi * m)^2) * grad
            surrogate = '''
                    const float m = (h >= 0.0f) ? __fsub_rn(h, v_th) : __fadd_rn(h, v_th);
                    const float pm = __fmul_rn(3.14159265358979323846f, m);
                    const float grad_s = __fmul_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, __fmul_rn(pm, pm))), grad_spike_seq[t]);
            '''
        else: # ATanSpike: grad / (1 + (pi * m)^2)
            surrogate = '''
                    const float pm = __fmul_rn(3.14159265358979323846f, __fsub_rn(h, v_th));
                    const float grad_s = __fdiv_rn(grad_spike_seq[t], __fadd_rn(1.0f, __fmul_rn(pm, pm)));
            '''
        kernel.core = f'''
                    const float h = h_seq[t];
                    {surrogate}
                    grad_h = __fadd_rn(grad_s, __fmul_rn(grad_h, beta));
                    grad_x_seq[t] = grad_h;
        '''
    _fused_neuron_kernels[key] = kernel
    return kernel


def _launch_fused_neuron_kernel(kernel, tensors, v_th, beta):
    from spikingjelly.activation_based import cuda_utils
    ref = next(iter(tensors.values()))
    T, N = ref.shape
    device = ref.get_device()
    with cuda_utils.DeviceEnvironment(device):
        py_dict = {'numel': cupy.asarray(T * N), 'N': cupy.asarray(N),
                   'v_th': cupy.asarray(v_th, dtype=np.float32), 'beta': cupy.asarray(beta, dtype=np.float32), **tensors}
    threads = 512
    kernel(((N + threads - 1) // threads,), (threads,), py_dict)


class _FusedTransformerNeuron(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_seq, v_th, beta, ternary):
        shape = x_seq.shape
        x = x_seq.reshape(shape[0], -1).contiguous()
        h = torch.empty_like(x)
        spikes = torch.empty_like(x)
        _launch_fused_neuron_kernel(_fused_neuron_kernel(ternary, backward=False),
                                    {'x_seq': x, 'h_seq': h, 'spike_seq': spikes}, v_th, beta)
        ctx.save_for_backward(h)
        ctx.v_th, ctx.beta, ctx.ternary = v_th, beta, ternary
        return spikes.view(shape)

    @staticmethod
    def backward(ctx, grad_spikes):
        (h,) = ctx.saved_tensors
        grad = grad_spikes.reshape(h.shape).contiguous()
        grad_x = torch.empty_like(h)
        _launch_fused_neuron_kernel(_fused_neuron_kernel(ctx.ternary, backward=True),
                                    {'grad_spike_seq': grad, 'h_seq': h, 'grad_x_seq': grad_x}, ctx.v_th, ctx.beta)
        return grad_x.view(grad_spikes.shape), None, None, None


def _neuron_multi_step(neuron, x_seq, ternary):
    """ Runs an IF (ternary) or LIF (binary) neuron over the time steps of x_seq (T, ...). Uses the fused CUDA kernel for
    CUDA tensors (if CuPy is installed and snn_lif_backend is 'cupy'), the step-by-step PyTorch code otherwise.
    Mixed precision: float16 / bfloat16 inputs are integrated in float32 (exact thresholds and surrogate gradients), the
    spikes (0, +-1, exact in any precision) are returned in the input precision. """
    dtype = x_seq.dtype
    x32 = x_seq.float()
    if (_HAS_CUPY and LIF_BACKEND == 'cupy' and x_seq.is_cuda):
        if (ternary):
            assert neuron.vthp == neuron.vthn, 'the fused kernel uses one threshold'
        beta = float(neuron.beta.clamp(0, 1))
        return _FusedTransformerNeuron.apply(x32, float(neuron.vth), beta, ternary).to(dtype)
    vmem = None
    spikes = []
    for step in range(x32.shape[0]):
        spk, vmem = neuron(x32[step], vmem)
        spikes.append(spk)
    return torch.stack(spikes, dim=0).to(dtype)


######################################################################
# Integer LIF neuron (I-LIF, Luo et al., "Integer-Valued Training and Spike-Driven Inference Spiking Neural Network for
# High-performance and Energy-efficient Object Detection", ECCV 2024, Eqs. 8, 10, 11 and the official code):
#     u_t = h_{t-1} + x_t                         (h_{-1} = 0)
#     s_t = clip(round(u_t / vth), 0, D)          integer number of spikes in {0, ..., D}
#     h_t = beta * (u_t - vth * s_t)              reset by subtraction BEFORE the leak (the rounding error is carried)
#     straight-through gradient: ds_t/du_t = 1 / vth for 0 <= u_t / vth <= D, else 0 (the reset is detached)
# SpikeYOLO uses beta = 0.25 (decay), vth = 1, D = 4. Unlike our binary LIF (leak, then subtract), the carry is only the
# decayed rounding error, so the spike counts track the input. At inference an integer s_t is s_t binary spikes in D
# virtual sub-steps, so the network stays spike-driven (accumulates).

class IntegerSpike(th.autograd.Function):
    @staticmethod
    def forward(ctx, u, max_spike, min_spike=0.0):
        ctx.save_for_backward(u)
        ctx.max_spike, ctx.min_spike = max_spike, min_spike
        return torch.clamp(torch.round(u), min_spike, max_spike)

    @staticmethod
    def backward(ctx, grad_output):
        (u,) = ctx.saved_tensors
        return grad_output * ((u >= ctx.min_spike) & (u <= ctx.max_spike)).to(grad_output.dtype), None, None


def _integer_neuron_step_loop(neuron, x_seq, max_spike, min_spike=0.0):
    """ PyTorch reference of the integer LIF neuron (x_seq: (T, ...), float32). """
    h = torch.zeros_like(x_seq[0])
    beta = neuron.beta.clamp(0, 1)
    spikes = []
    for step in range(x_seq.shape[0]):
        u = h + x_seq[step]
        s = IntegerSpike.apply(u / neuron.vth, max_spike, min_spike)
        spikes.append(s)
        h = beta * (u - s.detach() * neuron.vth)
    return torch.stack(spikes, dim=0)


_integer_neuron_kernels = {}


def _integer_neuron_kernel(backward):
    if backward in _integer_neuron_kernels:
        return _integer_neuron_kernels[backward]
    from spikingjelly.activation_based.auto_cuda import base as sj_base
    kernel = sj_base.CKernel2D(kernel_name=f"integer_lif_neuron_{'bptt' if backward else 'fptt'}", reverse=backward)
    if (not backward):
        kernel.add_param(ctype='const float *', cname='x_seq')
        kernel.add_param(ctype='float *', cname='h_seq')
        kernel.add_param(ctype='float *', cname='spike_seq')
        kernel.add_param(ctype='const float &', cname='v_th')
        kernel.add_param(ctype='const float &', cname='beta')
        kernel.add_param(ctype='const float &', cname='max_spike')
        kernel.add_param(ctype='const float &', cname='min_spike')
        kernel.pre_core = '''
                float h = 0.0f;
        '''
        # h_seq stores u_t (the membrane before the reset), which the straight-through gradient needs
        kernel.core = '''
                    const float u = __fadd_rn(h, x_seq[t]);
                    h_seq[t] = u;
                    const float s = fminf(fmaxf(rintf(__fdiv_rn(u, v_th)), min_spike), max_spike);
                    spike_seq[t] = s;
                    h = __fmul_rn(beta, __fsub_rn(u, __fmul_rn(s, v_th)));
        '''
    else:
        kernel.add_param(ctype='const float *', cname='grad_spike_seq')
        kernel.add_param(ctype='const float *', cname='h_seq')
        kernel.add_param(ctype='float *', cname='grad_x_seq')
        kernel.add_param(ctype='const float &', cname='v_th')
        kernel.add_param(ctype='const float &', cname='beta')
        kernel.add_param(ctype='const float &', cname='max_spike')
        kernel.add_param(ctype='const float &', cname='min_spike')
        kernel.pre_core = '''
                float grad_h = 0.0f;
        '''
        kernel.core = '''
                    const float u = __fdiv_rn(h_seq[t], v_th);
                    const float grad_s = (u >= min_spike && u <= max_spike) ? __fdiv_rn(grad_spike_seq[t], v_th) : 0.0f;
                    grad_h = __fadd_rn(grad_s, __fmul_rn(grad_h, beta));
                    grad_x_seq[t] = grad_h;
        '''
    _integer_neuron_kernels[backward] = kernel
    return kernel


def _launch_integer_neuron_kernel(kernel, tensors, v_th, beta, max_spike, min_spike=0.0):
    from spikingjelly.activation_based import cuda_utils
    ref = next(iter(tensors.values()))
    T, N = ref.shape
    with cuda_utils.DeviceEnvironment(ref.get_device()):
        py_dict = {'numel': cupy.asarray(T * N), 'N': cupy.asarray(N), 'v_th': cupy.asarray(v_th, dtype=np.float32),
                   'beta': cupy.asarray(beta, dtype=np.float32), 'max_spike': cupy.asarray(max_spike, dtype=np.float32),
                   'min_spike': cupy.asarray(min_spike, dtype=np.float32), **tensors}
    threads = 512
    kernel(((N + threads - 1) // threads,), (threads,), py_dict)


class _FusedIntegerNeuron(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_seq, v_th, beta, max_spike, min_spike=0.0):
        shape = x_seq.shape
        x = x_seq.reshape(shape[0], -1).contiguous()
        h = torch.empty_like(x)
        spikes = torch.empty_like(x)
        _launch_integer_neuron_kernel(_integer_neuron_kernel(backward=False), {'x_seq': x, 'h_seq': h, 'spike_seq': spikes}, v_th, beta, max_spike, min_spike)
        ctx.save_for_backward(h)
        ctx.v_th, ctx.beta, ctx.max_spike, ctx.min_spike = v_th, beta, max_spike, min_spike
        return spikes.view(shape)

    @staticmethod
    def backward(ctx, grad_spikes):
        (h,) = ctx.saved_tensors
        grad = grad_spikes.reshape(h.shape).contiguous()
        grad_x = torch.empty_like(h)
        _launch_integer_neuron_kernel(_integer_neuron_kernel(backward=True), {'grad_spike_seq': grad, 'h_seq': h, 'grad_x_seq': grad_x},
                                      ctx.v_th, ctx.beta, ctx.max_spike, ctx.min_spike)
        return grad_x.view(grad_spikes.shape), None, None, None, None


def _integer_neuron_multi_step(neuron, x_seq, max_spike, min_spike=0.0):
    """ Integer LIF neuron over the time steps of x_seq (T, ...): fused CUDA kernel or PyTorch step loop (same results).
    Integrates in float32, returns the integer spike counts (exact in bfloat16 / float16) in the input precision. """
    dtype = x_seq.dtype
    x32 = x_seq.float()
    if (_HAS_CUPY and LIF_BACKEND == 'cupy' and x_seq.is_cuda):
        return _FusedIntegerNeuron.apply(x32, float(neuron.vth), float(neuron.beta.clamp(0, 1)), float(max_spike), float(min_spike)).to(dtype)
    return _integer_neuron_step_loop(neuron, x32, float(max_spike), float(min_spike)).to(dtype)


# Unflattens the time steps, runs the binary LIF neuron over them and flattens the spikes again.
class MultiStepLIF(nn.Module):
    """ Binary LIF neuron for convolutional layers, whose tensors have time flattened into the batch dimension (T*B, ...).
    Same neuron and fused CUDA kernel as the LIF neurons of the spiking transformer (reset after the leak):
    h_t = beta * h_{t-1} + x_t - vth * s_{t-1}, s_t = h_t > vth, arctan surrogate gradient.
    max_spike = D: integer LIF neuron (I-LIF) instead, s_t in {0, ..., D}, straight-through gradient (see IntegerSpike). """
    def __init__(self, num_time_steps, beta=0.6, vth=1.0, max_spike=None):
        super(MultiStepLIF, self).__init__()
        self.num_time_steps = num_time_steps
        self.vth = vth
        self.max_spike = max_spike
        self.lif = LIF(beta, vth, persistent=False)
        # Scales the input current, i.e. the threshold becomes vth / input_scale. Set by calibrate_spiking_rates() for layers
        # initialized from ANN weights (ReLU fires above 0, the LIF neuron above vth). Saved with the model.
        self.register_buffer("input_scale", torch.ones(()))

    def forward(self, x):
        T = self.num_time_steps
        x = (x * self.input_scale).view(T, x.shape[0] // T, *x.shape[1:])
        if (self.max_spike is not None):
            return _integer_neuron_multi_step(self.lif, x, self.max_spike).flatten(0, 1)
        return _neuron_multi_step(self.lif, x, ternary=False).flatten(0, 1)


@torch.no_grad()
def calibrate_spiking_rates(model, run_model, batches, prefix, target_rate=0.15, refinements=3, max_samples=2**20):
    """ Sets input_scale of every MultiStepLIF whose name starts with prefix so that it fires at about target_rate on the
    given batches. Needed for spiking layers initialized from ANN weights, which are mostly silent otherwise.
    run_model(batch) runs a forward pass. The first pass sets the scales in forward order inside pre-hooks (later layers see
    the calibrated spikes of earlier ones), the refinement passes correct them with the measured rates.
    Integer LIF layers (max_spike = D) are calibrated like a quantized ReLU instead: input_scale = D * vth / c with the clipping
    point c (a quantile of the layer input) that minimizes the squared error between ReLU(x) and the dequantized integer output
    clip(round(x * D / c), 0, D) * c / D. They are not changed by the rate refinements.
    Returns {layer name: (rate before, rate after)} (integer layers: mean spike count). Runs in train mode like the training
    (batch norm with batch statistics). """
    layers = {n: m for n, m in model.named_modules() if isinstance(m, MultiStepLIF) and n.startswith(prefix)}
    assert len(layers) > 0, prefix
    binary_layers = {n: m for n, m in layers.items() if m.max_spike is None}
    was_training = model.training
    model.train()

    def measure():
        rates = {n: [] for n in layers}
        hooks = [m.register_forward_hook(lambda mod, i, o, n=n: rates[n].append(o.float().mean().item())) for n, m in layers.items()]
        for batch in batches:
            run_model(batch)
        for h in hooks:
            h.remove()
        return {n: sum(r) / len(r) for n, r in rates.items()}

    before = measure()

    def set_scale_from_quantile(mod, inp):
        x = inp[0].detach().flatten().float()
        if (x.numel() > max_samples):
            x = x[torch.randint(0, x.numel(), (max_samples,), device=x.device)]
        if (mod.max_spike is not None):
            D = float(mod.max_spike)
            relu = x.clamp(min=0)
            best = None
            for p in [0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9999, 1.0]:
                c = torch.quantile(x, p).item()
                if (c <= 0):
                    continue
                err = (relu - torch.clamp(torch.round(x * (D / c)), 0, D) * (c / D)).pow(2).mean().item()
                if (best is None or err < best[0]):
                    best = (err, c)
            if (best is not None):
                mod.input_scale.fill_(D * mod.vth / best[1])
            return
        q = torch.quantile(x, 1.0 - target_rate).item()
        if (q > 0):
            mod.input_scale.fill_(mod.vth / q)
    hooks = [m.register_forward_pre_hook(set_scale_from_quantile) for m in layers.values()]
    run_model(batches[0])
    for h in hooks:
        h.remove()

    for _ in range(refinements if binary_layers else 0):
        rates = measure()
        for n, m in binary_layers.items():
            m.input_scale.mul_(min(max((target_rate / max(rates[n], 1e-4)) ** 0.5, 0.25), 4.0))

    after = measure()
    model.train(was_training)
    return {n: (before[n], after[n]) for n in layers}


def spiking_relus(module, num_time_steps, skip_types=(), max_spike=None, beta=0.6):
    """ Replaces every nn.ReLU inside module by a MultiStepLIF neuron (integer LIF with max_spike = D), except inside
    modules of skip_types. beta: leak of the neurons. Returns the number of replaced activations. """
    replaced = 0
    for name, child in module.named_children():
        if isinstance(child, nn.ReLU):
            setattr(module, name, MultiStepLIF(num_time_steps, beta=beta, max_spike=max_spike))
            replaced += 1
        elif not isinstance(child, skip_types):
            replaced += spiking_relus(child, num_time_steps, skip_types, max_spike, beta)
    return replaced


# Rate readout: averages a (T*B, ...) tensor over its time steps to (B, ...).
class TimeMean(nn.Module):
    def __init__(self, num_time_steps):
        super(TimeMean, self).__init__()
        self.num_time_steps = num_time_steps

    def forward(self, x):
        T = self.num_time_steps
        return x.view(T, x.shape[0] // T, *x.shape[1:]).mean(0)


def conv_bn_lif(conv, num_time_steps, max_spike=None, beta=0.6):
    """ conv -> batch norm -> LIF neuron. """
    return nn.Sequential(conv, nn.BatchNorm2d(conv.out_channels), MultiStepLIF(num_time_steps, beta=beta, max_spike=max_spike))


def spiking_head(head, num_time_steps, max_spike=None, beta=0.6):
    """ Turns a head nn.Sequential(conv, ReLU, conv) that receives spikes into
    conv -> batch norm -> LIF -> average over time -> conv (non-spiking readout). Keeps the conv weights.
    Averaging before the last conv is the same as after it (the conv is linear) and T times cheaper. """
    assert len(head) == 3 and isinstance(head[1], nn.ReLU), head
    return nn.Sequential(*conv_bn_lif(head[0], num_time_steps, max_spike, beta), TimeMean(num_time_steps), head[2])


def make_spiking_heads(model):
    """ Called by LidarCenterNet in model.py: makes the BEV decoder and the CenterNet heads spiking. """
    config = model.config
    if not getattr(config, 'snn_decoders', True):
        return
    T = getattr(config, 'snn_time_steps', 4)
    dec = decoder_neuron_args(config)
    model.pred_bev = spiking_head(model.pred_bev, T, **dec).to(model.device)
    for name in ['heatmap_head', 'wh_head', 'offset_head', 'yaw_class_head', 'yaw_res_head', 'velocity_head', 'brake_head']:
        setattr(model.head, name, spiking_head(getattr(model.head, name), T, **dec).to(model.device))


def _ms_bottleneck_forward(self, x):
    # Membrane shortcut (MS-ResNet): the residual stream stays real-valued and the block input is turned into spikes
    # once, so every convolution of the block (including the shortcut convolution) receives spikes.
    # Spiking after the residual addition instead (LIF of the spiking shortcut) makes deep stages fall silent.
    spikes = self.input_lif(x)
    shortcut = x
    x = self.conv1(spikes)
    x = self.conv2(x)
    x = self.se(x)
    x = self.conv3(x)
    if self.downsample is not None:
        shortcut = shortcut if isinstance(self.downsample, nn.Identity) else self.downsample(spikes)
        x = self.drop_path(x) + shortcut
    return x


def _ms_basic_block_forward(self, x):
    # Membrane shortcut for timm ResNet BasicBlocks: the block input becomes spikes once, conv1 / conv2 / the shortcut convolution
    # receive spikes, the residual stream stays real-valued (no ReLU after the addition).
    spikes = self.input_lif(x)
    out = self.conv1(spikes)
    out = self.bn1(out)
    out = self.drop_block(out)
    out = self.act1(out) # LIF
    out = self.aa(out)
    out = self.conv2(out)
    out = self.bn2(out)
    if self.se is not None:
        out = self.se(out)
    if self.drop_path is not None:
        out = self.drop_path(out)
    shortcut = x if self.downsample is None else self.downsample(spikes)
    return out + shortcut


def spiking_resnet(resnet, num_time_steps, max_spike=None, beta=0.6):
    """ Turns a timm ResNet with BasicBlocks (resnet18 / resnet34) into a spiking network with membrane shortcuts: a neuron on
    every block input, the ReLU after conv1 becomes a neuron, the ReLU after the addition and the stem ReLU become linear.
    max_spike = D: integer LIF neurons (I-LIF). Parameter names are unchanged. Returns the number of neuron layers. """
    resnet.act1 = nn.Identity()
    num_lif = 0
    for stage in ['layer1', 'layer2', 'layer3', 'layer4']:
        for block in getattr(resnet, stage):
            assert isinstance(block, timm.models.resnet.BasicBlock), 'spiking_resnet supports BasicBlocks (resnet18 / resnet34)'
            block.input_lif = MultiStepLIF(num_time_steps, beta=beta, max_spike=max_spike)
            block.act1 = MultiStepLIF(num_time_steps, beta=beta, max_spike=max_spike)
            block.act2 = nn.Identity()
            block.forward = types.MethodType(_ms_basic_block_forward, block)
            num_lif += 2
    return num_lif


def spiking_regnet(regnet, num_time_steps, max_spike=None, beta=0.6):
    """ Turns a timm RegNet into a spiking network with membrane shortcuts. The ReLUs after conv1 and conv2 of every
    block become LIF neurons, each block gets a LIF neuron on its input, the stem and the activation after the
    residual addition become linear. The squeeze-excitation blocks stay non-spiking. Parameter names are unchanged.
    max_spike = D: integer LIF neurons (I-LIF, spikes 0..D per time step) instead of binary ones. beta: leak of the neurons.
    Returns the number of LIF neurons. """
    regnet.stem.bn.act = nn.Identity() # the first block turns the stem output into spikes
    num_lif = 0
    for module in regnet.modules():
        if isinstance(module, timm.models.regnet.Bottleneck):
            module.act3 = nn.Identity()
            module.input_lif = MultiStepLIF(num_time_steps, beta=beta, max_spike=max_spike)
            module.forward = types.MethodType(_ms_bottleneck_forward, module)
            num_lif += 1 + spiking_relus(module.conv1, num_time_steps, max_spike=max_spike, beta=beta) + spiking_relus(module.conv2, num_time_steps, max_spike=max_spike, beta=beta)
    return num_lif


# BatchNorm over the channels of all tokens, for (..., C) tensors. Unlike LayerNorm it stays well-behaved
# for tokens whose input is all zeros (no spikes), which would otherwise blow up the gradients.
class TokenBN(nn.Module):
    def __init__(self, num_features):
        super(TokenBN, self).__init__()
        self.bn = nn.BatchNorm1d(num_features)

    def forward(self, x):
        shape = x.shape
        return self.bn(x.reshape(-1, shape[-1])).reshape(shape)


class TTSA(nn.Module):
    def __init__(self, n_embd, n_head, num_steps = 4, attn_drop=0.0, proj_drop=0.0, integer_max=0, integer_beta=0.25):
        super().__init__()
        assert n_embd % n_head == 0, f"dim {n_embd} should be divided by num_heads {n_head}."
        self.n_embd = n_embd
        self.n_head = n_head
        self.numsteps = num_steps
        self.q_conv = nn.Linear(self.n_embd, self.n_embd)
        self.k_conv = nn.Linear(self.n_embd, self.n_embd)
        self.v_conv = nn.Linear(self.n_embd, self.n_embd)
        # Normalize before every spiking neuron so the firing rates do not depend on the layer width or weight scale.
        self.q_norm = TokenBN(self.n_embd)
        self.k_norm = TokenBN(self.n_embd)
        self.attn_norm = TokenBN(self.n_embd)
        if integer_max:
            # integer spikes (I-LIF): signed -D..D instead of ternary for the input / Q / K neurons, 0..D for the attention map and output
            D = integer_max
            self.q_lif, self.q_lif1, self.k_lif = [IntLIF(integer_beta, 1.0, D, -D) for _ in range(3)]
            self.blif, self.attn_lif = [IntLIF(integer_beta, 1.0, D, 0) for _ in range(2)]
        else:
            self.q_lif = IF(0.6, 1)
            self.q_lif1 = IF(0.6, 1)
            self.k_lif = IF(0.6, 1)
            self.blif = LIF(.6, 1)
            self.attn_lif = LIF(.6, 1)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(self.n_embd, self.n_embd)
        self.proj_drop = nn.Dropout(proj_drop)

    def _heads(self, t):
        B, L, D = t.shape
        return t.reshape(B, L, self.n_head, D // self.n_head).permute(0, 2, 1, 3).contiguous()

    def forward(self, x):
        # x: (T, B, L, D). All time steps at once, the neurons run over the time dimension (fused CUDA kernels).
        # The membrane potentials start at zero for every forward call.
        T, B, L, D = x.shape
        q_1 = self.q_lif1.multi_step(x)
        q_conv_out = self.q_lif.multi_step(self.q_norm(self.q_conv(q_1)))
        k_conv_out = self.k_lif.multi_step(self.k_norm(self.k_conv(q_1)))
        Q = self._heads(q_conv_out.flatten(0, 1)) # (T*B, H, L, Dh)
        K = self._heads(k_conv_out.flatten(0, 1))
        V = self._heads(self.v_conv(q_1).flatten(0, 1))
        att = (Q @ K.transpose(-2, -1)) * (1.0 / math.sqrt(K.size(-1)))
        spk_att = self.blif.multi_step(att.view(T, B, *att.shape[1:])).flatten(0, 1)
        # Average (not sum) V over the attended tokens, so the output does not grow with their number.
        att_ = (self.attn_drop(spk_att) @ V) / spk_att.sum(-1, keepdim=True).clamp(min=1)
        cur_x = att_.permute(0, 2, 1, 3).reshape(T, B, L, D)
        spk_att_ = self.attn_lif.multi_step(self.attn_norm(cur_x))
        return self.proj_drop(self.proj(spk_att_))



class MLP(nn.Module):
    def __init__(self, n_embd, block_exp, num_time_steps=4, integer_max=0, integer_beta=0.25):
        super().__init__()
        in_features = n_embd
        hidden_features = n_embd * block_exp
        out_features = n_embd
        self.fc1_linear = nn.Linear(in_features, hidden_features)
        self.num_time_steps = num_time_steps
        self.fc_lif = IntLIF(integer_beta, 1.0, integer_max, 0) if integer_max else LIF(.6, 1)
        self.fc1_norm = TokenBN(hidden_features)
        self.fc1_lif = IntLIF(integer_beta, 1.0, integer_max, 0) if integer_max else LIF(.6, 1)
        self.fc2_linear = nn.Linear(hidden_features, out_features)
        self.fc2_norm = TokenBN(out_features)
        self.fc2_lif = IntLIF(integer_beta, 1.0, integer_max, 0) if integer_max else LIF(.6, 1)
        self.c_hidden = hidden_features
        self.c_output = out_features

    def forward(self, x):
        # x: (T, B, L, C), all time steps at once
        spkx = self.fc_lif.multi_step(x) # input is already normalized by the block
        spk1 = self.fc1_lif.multi_step(self.fc1_norm(self.fc1_linear(spkx)))
        spk2 = self.fc2_lif.multi_step(self.fc2_norm(self.fc2_linear(spk1)))
        return spk2



class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_exp, attn_pdrop, resid_pdrop, use_batchnorm=False, integer_max=0, integer_beta=0.25):
        super().__init__()
        # Batch norm (fixed statistics at inference) can be folded into the following weights / neuron thresholds on
        # neuromorphic hardware, layer norm (statistics of every token at run time) cannot.
        norm = TokenBN if use_batchnorm else nn.LayerNorm
        self.norm1 = norm(n_embd)
        self.attn = TTSA(n_embd, n_head, attn_drop=attn_pdrop, proj_drop=resid_pdrop, integer_max=integer_max, integer_beta=integer_beta)
        self.norm2 = norm(n_embd)
        self.mlp = MLP(n_embd, block_exp, num_time_steps=4, integer_max=integer_max, integer_beta=integer_beta)

    def forward(self, x):
        
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x




######################################################################
# Firing rates, operations and energy estimate

E_MAC_PJ = 4.6 # energy of a 32 bit floating point multiply-accumulate in 45 nm CMOS (Horowitz, ISSCC 2014)
E_AC_PJ = 0.9  # energy of a 32 bit floating point accumulate, the operation of a spike arriving at a synapse

REPORT_PARTS = [('_model.image_encoder', 'camera encoder'), ('_model.lidar_encoder', 'LiDAR encoder'),
                ('_model.transformer', 'fusion transformers'), ('_model.change_channel', 'channel change convs'), ('_model.', 'top down path'), ('seg_decoder', 'semantic decoder'),
                ('depth_decoder', 'depth decoder'), ('pred_bev', 'BEV decoder'), ('head', 'CenterNet head'), ('join', 'GRU input MLP')]


def _report_part(name):
    for prefix, part in REPORT_PARTS:
        if name.startswith(prefix):
            return part
    return None


@torch.no_grad()
def spiking_energy_report(model, run_model, batches, num_time_steps, train_mode=False):
    """ Estimates the firing rates, the operations and the energy per part of the network for one sample.
    Counts the Conv2d / Linear layers and the attention matmuls of the spiking transformers. A layer with spiking input
    does accumulates (AC) only for the input values that are spikes (rate x dense operations), a layer with real-valued input
    does multiply-accumulates (MAC). The ANN reference executes the same layers once (no time steps) with dense MACs.
    Not counted: batch norms (foldable), neuron updates, the GRU (not spiking, small). Runs in eval mode (a trained model),
    train_mode=True uses batch statistics (for an untrained model whose running statistics are meaningless). Returns {part: dict}. """
    T = num_time_steps
    stats = collections.defaultdict(lambda: collections.defaultdict(float))
    samples = [0]
    hooks = []

    def layer_hook(mod, inp, out, part, per_step_calls):
        x = inp[0]
        if isinstance(mod, nn.Conv2d):
            dense = out.numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
            runs_per_time_step = (x.shape[0] == T * samples[0])
        else:
            dense = out.numel() * mod.in_features
            runs_per_time_step = per_step_calls
        # spikes: binary / ternary, or integer spike counts of I-LIF neurons (an integer k = k spike events = k accumulates)
        is_spike = bool(((x == torch.round(x)) & (x.abs() <= 16)).all())
        if (is_spike):
            stats[part]['AC'] += dense * x.abs().float().mean().item()
        else:
            stats[part]['MAC'] += dense
        stats[part]['ANN_MAC'] += dense / T if runs_per_time_step else dense

    def attention_hook(mod, inp, out, part, density):
        T_, B, L, D = inp[0].shape
        dense = B * L * L * D # one of the two matmuls (Q K^T, A V) for one time step
        stats[part]['AC'] += T_ * dense + T_ * dense * density['A'] # Q K^T counted dense (ternary spikes), A V with the density of A
        stats[part]['ANN_MAC'] += 2 * dense

    def neuron_hook(mod, inp, out, part):
        spikes = out[0] if isinstance(out, tuple) else out
        stats[part]['spikes'] += spikes.abs().float().sum().item() # spike events (integer neurons: counts)
        stats[part]['neurons'] += spikes.numel()

    for name, mod in model.named_modules():
        part = _report_part(name)
        if part is None:
            continue
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            per_step = '.blocks.' in name # the linears of the transformer blocks are called once per time step
            hooks.append(mod.register_forward_hook(lambda m, i, o, p=part, s=per_step: layer_hook(m, i, o, p, s)))
        elif isinstance(mod, TTSA):
            density = {'A': 0.0}
            hooks.append(mod.blif.register_forward_hook(lambda m, i, o, d=density: d.__setitem__('A', o[0].float().mean().item())))
            hooks.append(mod.register_forward_hook(lambda m, i, o, p=part, d=density: attention_hook(m, i, o, p, d)))
        if isinstance(mod, (MultiStepLIF, IF, IntLIF)) or (isinstance(mod, LIF) and not name.endswith('.lif')) or type(mod).__name__ == 'MSNeuron':
            hooks.append(mod.register_forward_hook(lambda m, i, o, p=part: neuron_hook(m, i, o, p)))

    was_training = model.training
    model.train(train_mode)
    for batch in batches:
        samples[0] = batch['rgb'].shape[0]
        run_model(batch)
    model.train(was_training)
    for h in hooks:
        h.remove()

    n = sum(b['rgb'].shape[0] for b in batches)
    report = {}
    for prefix, part in REPORT_PARTS:
        s = stats.get(part)
        if s is None:
            continue
        energy = (s['MAC'] * E_MAC_PJ + s['AC'] * E_AC_PJ) / n * 1e-9 # mJ per sample
        ann_energy = s['ANN_MAC'] * E_MAC_PJ / n * 1e-9
        report[part] = {'firing_rate': s['spikes'] / s['neurons'] if s['neurons'] else float('nan'),
                        'GMAC': s['MAC'] / n / 1e9, 'GAC': s['AC'] / n / 1e9, 'ANN_GMAC': s['ANN_MAC'] / n / 1e9,
                        'energy_mJ': energy, 'ANN_energy_mJ': ann_energy}
    return report
