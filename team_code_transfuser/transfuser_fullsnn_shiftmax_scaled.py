"""
Full spiking TransFuser with SCALED SHIFTMAX attention (user request 2026-11-12, option (a)+(b)): exact bit shifts as Shiftmax, but
trainable. New file; transfuser_fullsnn_shiftmax.py (planned Shiftmax, diverged: grad norm 1e10 at epoch 1) is unchanged.

Diagnosis of the Shiftmax divergence (CPU, logs/fullsnn_shiftmax_scratch/model_1 and model_12): the attention sublayers of the two deep
fusion transformers (head dim 108 and 252) multiply the backward gradient by 5-36x per block, because the integer scores Q K^T are not scaled
(dS/dQ = K is sqrt(d) larger than with 1/sqrt(d), and rows become one-hot with scores up to +-d) and gamma is detached (the backward pass
pushes all scores of a row up together, a direction the forward pass ignores).

    Shiftmax (diverged):  A = 2 ^ clamp(S - gamma, -30, 0),            gamma = ceil(log2 sum_j 2^S_j),   gamma detached
    here:                 e = floor(S / 2^k)  (= S >> k, arithmetic shift),  2^k = power of two nearest to sqrt(head dim)
                          A = 2 ^ clamp(e - gamma, -30, 0),            gamma = ceil(log2 sum_j 2^e_j)
                          backward (b): gradient of the normalized base-2 softmax,  dL/de_j = ln2 (w_j g_j - p_j sum_i w_i g_i),
                          p = w / sum w  (gamma included; the row-wise common component of the gradient is removed)
                          backward (a): straight-through floor, de/dS = 2^-k

with S = Q K^T the integer scores of the ternary Q and K spikes. Forward: e and gamma are integers, every weight is an exact power of two
2^-n and A @ V is shift-and-add (v >> n), as in Shiftmax; the only difference is the shift by k of the scores. Per transformer
(head dims 24 / 48 / 108 / 252 for regnetx_032): k = 2 / 3 / 3 / 4, i.e. 2^k = 4 / 8 / 8 / 16 (sqrt d = 4.9 / 6.9 / 10.4 / 15.9).
Scores in fp32 (exact integers).

Parameters and buffers are exactly those of transfuser_fullsnn / transfuser_fullsnn_bitshift. Use --transfuser_module transfuser_fullsnn_shiftmax_scaled.
"""

import math

import torch

import transfuser_fullsnn_bitshift as _bs

# everything of transfuser_fullsnn_bitshift (and through it transfuser_fullsnn)
for _name in dir(_bs):
    if not _name.startswith('__'):
        globals()[_name] = getattr(_bs, _name)

LN2 = math.log(2.0)


def score_shift(head_dim):
    """ k with 2^k the power of two nearest to sqrt(head_dim) (rounded in the log domain). """
    return int(round(0.5 * math.log2(head_dim)))


class ShiftmaxNormGrad(torch.autograd.Function):
    """ Forward: Shiftmax 2^clamp(e - gamma, -30, 0), gamma = ceil(log2 sum 2^e) (e integer-valued -> exact powers of two).
    Backward: gradient of the normalized base-2 softmax (gamma not treated as a constant). """

    @staticmethod
    def forward(ctx, e):
        m = e.max(dim=-1, keepdim=True)[0]
        gamma = m + torch.ceil(torch.log2(torch.exp2(e - m).sum(dim=-1, keepdim=True)))
        w = torch.exp2((e - gamma).clamp(-30.0, 0.0))
        ctx.save_for_backward(w)
        return w

    @staticmethod
    def backward(ctx, g):
        w, = ctx.saved_tensors
        wg = w * g
        return LN2 * (wg - w * (wg.sum(dim=-1, keepdim=True) / w.sum(dim=-1, keepdim=True)))


def scaled_shiftmax_weights(scores, k):
    """ scores: integer-valued Q K^T (fp32). e = floor(scores / 2^k) with a straight-through gradient 2^-k. """
    s = scores * (2.0 ** -k)
    e = s + (torch.floor(s) - s).detach()
    return ShiftmaxNormGrad.apply(e)


class ScaledShiftmaxTTSA(_bs.BitShiftTTSA):
    """ BitShiftTTSA with Shiftmax weights on the power-of-two scaled integer scores (exact powers of two), gamma-aware gradient. """

    def forward(self, x):
        T, B, L, D = x.shape
        q_1 = self.q_lif1.multi_step(x)
        q_conv_out = self.q_lif.multi_step(self.q_norm(self.q_conv(q_1)))
        k_conv_out = self.k_lif.multi_step(self.k_norm(self.k_conv(q_1)))
        Q = self._heads(q_conv_out.flatten(0, 1))
        K = self._heads(k_conv_out.flatten(0, 1))
        V = self._heads(self.v_conv(q_1).flatten(0, 1))
        with torch.autocast(device_type=x.device.type, enabled=False):
            weights = scaled_shiftmax_weights(Q.float() @ K.float().transpose(-2, -1), score_shift(K.size(-1)))
        att_ = self.attn_drop(weights).to(V.dtype) @ V
        cur_x = att_.permute(0, 2, 1, 3).reshape(T, B, L, D)
        spk_att_ = self.attn_lif.multi_step(self.attn_norm(cur_x))
        return self.proj_drop(self.proj(spk_att_))


class TransfuserBackbone(_bs.TransfuserBackbone):
    """ transfuser_fullsnn_bitshift.TransfuserBackbone with ScaledShiftmaxTTSA in all blocks of the four fusion transformers. """

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        converted = 0
        for module in self.modules():
            if type(module) is _bs.BitShiftTTSA:
                module.__class__ = ScaledShiftmaxTTSA
                converted += 1
        assert converted > 0, 'no BitShiftTTSA found in the fusion transformers'
        print(f'Scaled Shiftmax attention in {converted} fusion transformer blocks (floor(QK^T / 2^k), 2^k ~ sqrt(head dim), '
              f'exact powers of two, gamma-aware gradient)')
