"""
MS-ResNet (Hu et al., "Advancing Spiking Neural Networks towards Deep Residual Learning", TNNLS 2024) as the camera encoder of
the spiking TransFuser, with the ImageNet checkpoints of the official repository (https://github.com/Ariande1/MS-ResNet,
models/MS_ResNet.py, copied to <pretrained>/ms_resnet/MS_ResNet_original.py).

Same network as the official ResNet_origin_18 / BasicBlock_18 (resnet18, resnet34), with time flattened into the batch
dimension (T*B, ...) as in transfuser_fullsnn.py:
    stem: 7x7 conv stride 2 -> tdBN (no neuron, the max pool of the official code is not used in its forward)
    stages conv2_x .. conv5_x (here layer1 .. layer4): first block stride 2, widths 64 / 128 / 256 / 512, strides 4 / 8 / 16 / 32
    block: [neuron -> 3x3 conv -> tdBN -> neuron -> 3x3 conv -> tdBN] + shortcut, shortcut = identity or 1x1 conv -> tdBN on the
           real-valued block input (membrane shortcut)
    neuron: u_t = u_{t-1} * decay * (1 - s_{t-1}) + x_t (hard reset, u_0 = x_0), s_t = u_t > 0.5, decay 0.25,
            rectangular surrogate gradient 1 / (2 * lens) for |u_t - 0.5| < lens, lens = 0.5, the reset is detached
    tdBN: BatchNorm3d over (B, C, T, H, W) = BatchNorm2d over the flattened (T*B, C, H, W) (same statistics per channel)
The official checkpoints were trained with T = 6. The number of time steps is a parameter here (T = 4 in TransFuser).
"""

import os
import numpy as np
import torch
from torch import nn

import transfuser_fullsnn as fs

MS_RESNET_CHECKPOINTS = os.environ.get('MS_RESNET_CHECKPOINTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pretrained', 'ms_resnet'))
MS_RESNET_LAYERS = {'ms_resnet18': [2, 2, 2, 2], 'ms_resnet34': [3, 4, 6, 3]}


class _RectSpike(torch.autograd.Function):
    """ PyTorch reference of the official ActFun: s = u > thresh, ds/du = 1 / (2 * lens) for |u - thresh| < lens. """
    @staticmethod
    def forward(ctx, u, thresh, lens):
        ctx.save_for_backward(u)
        ctx.thresh, ctx.lens = thresh, lens
        return u.gt(thresh).to(u.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (u,) = ctx.saved_tensors
        temp = (abs(u - ctx.thresh) < ctx.lens) / (2 * ctx.lens)
        return grad_output.clone() * temp.float(), None, None


def _ms_neuron_step_loop(x_seq, thresh, decay, lens):
    """ The official mem_update for x_seq (T, ...), float32. """
    spikes = []
    mem_old = 0
    spike = torch.zeros_like(x_seq[0])
    for i in range(x_seq.shape[0]):
        if i >= 1:
            mem = mem_old * decay * (1 - spike.detach()) + x_seq[i]
        else:
            mem = x_seq[i]
        spike = _RectSpike.apply(mem, thresh, lens)
        mem_old = mem.clone()
        spikes.append(spike)
    return torch.stack(spikes, dim=0)


_ms_kernels = {}


def _ms_neuron_kernel(backward):
    if backward in _ms_kernels:
        return _ms_kernels[backward]
    from spikingjelly.activation_based.auto_cuda import base as sj_base
    kernel = sj_base.CKernel2D(kernel_name=f"ms_resnet_neuron_{'bptt' if backward else 'fptt'}", reverse=backward)
    if (not backward):
        kernel.add_param(ctype='const float *', cname='x_seq')
        kernel.add_param(ctype='float *', cname='h_seq')
        kernel.add_param(ctype='float *', cname='spike_seq')
        kernel.add_param(ctype='const float &', cname='v_th')
        kernel.add_param(ctype='const float &', cname='decay')
        kernel.add_param(ctype='const float &', cname='lens')
        kernel.pre_core = '''
                float h_prev = 0.0f;
                float s_prev = 0.0f;
        '''
        # same rounding order as the official code: (mem_old * decay) * (1 - spike) + x
        kernel.core = '''
                    const float h = __fadd_rn(__fmul_rn(__fmul_rn(h_prev, decay), __fsub_rn(1.0f, s_prev)), x_seq[t]);
                    h_seq[t] = h;
                    const float s = (h > v_th) ? 1.0f : 0.0f;
                    spike_seq[t] = s;
                    h_prev = h;
                    s_prev = s;
        '''
    else:
        kernel.add_param(ctype='const float *', cname='grad_spike_seq')
        kernel.add_param(ctype='const float *', cname='h_seq')
        kernel.add_param(ctype='float *', cname='grad_x_seq')
        kernel.add_param(ctype='const float &', cname='v_th')
        kernel.add_param(ctype='const float &', cname='decay')
        kernel.add_param(ctype='const float &', cname='lens')
        kernel.pre_core = '''
                float grad_h = 0.0f;
        '''
        # dL/du_t = dL/ds_t * surrogate(u_t) + dL/du_{t+1} * (1 - s_t) * decay   (the reset is detached)
        kernel.core = '''
                    const float h = h_seq[t];
                    const float s = (h > v_th) ? 1.0f : 0.0f;
                    const float sg = (fabsf(__fsub_rn(h, v_th)) < lens) ? __fdiv_rn(1.0f, __fmul_rn(2.0f, lens)) : 0.0f;
                    grad_h = __fadd_rn(__fmul_rn(grad_spike_seq[t], sg), __fmul_rn(__fmul_rn(grad_h, __fsub_rn(1.0f, s)), decay));
                    grad_x_seq[t] = grad_h;
        '''
    _ms_kernels[backward] = kernel
    return kernel


def _launch(kernel, tensors, v_th, decay, lens):
    from spikingjelly.activation_based import cuda_utils
    import cupy
    ref = next(iter(tensors.values()))
    T, N = ref.shape
    with cuda_utils.DeviceEnvironment(ref.get_device()):
        py_dict = {'numel': cupy.asarray(T * N), 'N': cupy.asarray(N), 'v_th': cupy.asarray(v_th, dtype=np.float32),
                   'decay': cupy.asarray(decay, dtype=np.float32), 'lens': cupy.asarray(lens, dtype=np.float32), **tensors}
    threads = 512
    kernel(((N + threads - 1) // threads,), (threads,), py_dict)


class _FusedMSNeuron(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_seq, v_th, decay, lens):
        shape = x_seq.shape
        x = x_seq.reshape(shape[0], -1).contiguous()
        h = torch.empty_like(x)
        spikes = torch.empty_like(x)
        _launch(_ms_neuron_kernel(False), {'x_seq': x, 'h_seq': h, 'spike_seq': spikes}, v_th, decay, lens)
        ctx.save_for_backward(h)
        ctx.args = (v_th, decay, lens)
        return spikes.view(shape)

    @staticmethod
    def backward(ctx, grad_spikes):
        (h,) = ctx.saved_tensors
        grad = grad_spikes.reshape(h.shape).contiguous()
        grad_x = torch.empty_like(h)
        _launch(_ms_neuron_kernel(True), {'grad_spike_seq': grad, 'h_seq': h, 'grad_x_seq': grad_x}, *ctx.args)
        return grad_x.view(grad_spikes.shape), None, None, None


class MSNeuron(nn.Module):
    """ The MS-ResNet neuron for (T*B, ...) tensors. float16 / bfloat16 inputs are integrated in float32. """
    def __init__(self, num_time_steps, thresh=0.5, decay=0.25, lens=0.5):
        super().__init__()
        self.num_time_steps = num_time_steps
        self.thresh, self.decay, self.lens = thresh, decay, lens

    def forward(self, x):
        T = self.num_time_steps
        dtype = x.dtype
        x_seq = x.float().view(T, x.shape[0] // T, *x.shape[1:])
        if (fs._HAS_CUPY and fs.LIF_BACKEND == 'cupy' and x.is_cuda):
            s = _FusedMSNeuron.apply(x_seq, float(self.thresh), float(self.decay), float(self.lens))
        else:
            s = _ms_neuron_step_loop(x_seq, self.thresh, self.decay, self.lens)
        return s.flatten(0, 1).to(dtype)


class TDBN(nn.Module):
    """ Threshold-dependent batch norm of MS-ResNet (BatchNorm3d over B, T, H, W per channel) on (T*B, C, H, W) tensors.
    Keeps the parameter names of the official code (.bn.weight, ...). """
    def __init__(self, num_features):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features)

    def forward(self, x):
        return self.bn(x)


class MSBasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, num_time_steps):
        super().__init__()
        T = num_time_steps
        self.residual_function = nn.Sequential(
            MSNeuron(T), nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False), TDBN(out_channels),
            MSNeuron(T), nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False), TDBN(out_channels))
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False), TDBN(out_channels))

    def forward(self, x):
        return self.residual_function(x) + self.shortcut(x)


class MSResNetFeatures(nn.Module):
    """ MS-ResNet-18/34 with the module names TransFuser uses: conv1, bn1, act1, maxpool, layer1..4, global_pool, feature_info.
    Inputs (T*B, 3, H, W) with the image repeated T times, outputs (T*B, C, h, w) real-valued residual streams. """
    def __init__(self, architecture, num_time_steps):
        super().__init__()
        T = num_time_steps
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = TDBN(64)
        self.act1 = nn.Identity()
        self.maxpool = nn.Identity()   # defined but not used by the official forward: stage 1 downsamples instead
        in_ch = 64
        for i, (n, out_ch) in enumerate(zip(MS_RESNET_LAYERS[architecture], [64, 128, 256, 512]), start=1):
            blocks = []
            for j in range(n):
                blocks.append(MSBasicBlock(in_ch, out_ch, 2 if j == 0 else 1, T))
                in_ch = out_ch
            setattr(self, f'layer{i}', nn.Sequential(*blocks))
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.feature_info = [dict(num_chs=64, reduction=2, module='bn1')] + \
                            [dict(num_chs=c, reduction=r, module=f'layer{i}') for i, (c, r) in enumerate(zip([64, 128, 256, 512], [4, 8, 16, 32]), start=1)]


def official_to_features_state_dict(state_dict):
    """ Maps the official checkpoint names (conv1.0, conv1.1, conv2_x .. conv5_x, fc) to MSResNetFeatures (fc is dropped). """
    out = {}
    for k, v in state_dict.items():
        k = k.replace('module.', '', 1)
        if k.startswith('fc.'):
            continue
        k = k.replace('conv1.0.', 'conv1.', 1).replace('conv1.1.', 'bn1.', 1)
        for i in range(2, 6):
            k = k.replace(f'conv{i}_x.', f'layer{i - 1}.', 1)
        out[k] = v
    return out


class MSResNetImageCNN(nn.Module):
    """ Camera encoder for transfuser_fullsnn.TransfuserBackbone (replaces ImageCNN): ImageNet-pretrained MS-ResNet. """
    def __init__(self, architecture, num_time_steps, checkpoint=None, normalize=True):
        super().__init__()
        assert architecture in MS_RESNET_LAYERS, architecture
        self.normalize = normalize
        self.features = MSResNetFeatures(architecture, num_time_steps)
        if checkpoint is None:
            checkpoint = f"{MS_RESNET_CHECKPOINTS}/{architecture.replace('ms_', '')}.pth"
        if checkpoint:
            state_dict = official_to_features_state_dict(torch.load(checkpoint, map_location='cpu'))
            self.features.load_state_dict(state_dict, strict=True)
            self.checkpoint = checkpoint


class MSResNetClassifier(nn.Module):
    """ The complete official classifier (features + final neuron + average pool + mean over time + fc), for checks. """
    def __init__(self, architecture, num_time_steps, checkpoint):
        super().__init__()
        self.T = num_time_steps
        self.features = MSResNetFeatures(architecture, num_time_steps)
        self.mem_update = MSNeuron(num_time_steps)
        self.fc = nn.Linear(512, 1000)
        sd = torch.load(checkpoint, map_location='cpu')
        self.features.load_state_dict(official_to_features_state_dict(sd), strict=True)
        self.fc.load_state_dict({'weight': sd['module.fc.weight'], 'bias': sd['module.fc.bias']})

    def forward(self, x):
        T, B = self.T, x.shape[0]
        f = self.features
        y = f.bn1(f.conv1(x.unsqueeze(0).repeat(T, 1, 1, 1, 1).flatten(0, 1)))
        y = f.layer4(f.layer3(f.layer2(f.layer1(y))))
        y = f.global_pool(self.mem_update(y)).flatten(1).view(T, B, -1).mean(0)
        return self.fc(y)
