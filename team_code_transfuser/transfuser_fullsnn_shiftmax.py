"""
Full spiking TransFuser with SHIFTMAX attention (Bipolar Self-attention, Wang et al., NeurIPS 2025, Eqs. 13-15) in the fusion transformers
(user request 2026-11-10, option b: exact bit shifts by construction, for the supplementary).

Everything is transfuser_fullsnn_bitshift.py except how the attention weights are computed:

    BitShiftTTSA (fractional):  A = 2 ^ clamp(Q K^T / sqrt(d) - rowmax, -30, 30)            exponents in steps of 1/sqrt(d) -> A @ V multiplies
    ShiftmaxTTSA (here):        A = 2 ^ clamp(Q K^T - gamma, -30, 0),  gamma = ceil(log2 sum_j 2^(Q K^T)_j)

Q and K are ternary spikes, so Q K^T is an integer and gamma is an integer: every weight is an exact power of two 2^-n and A @ V is
shift-and-add (v >> n), as in Shiftmax. There is NO 1/sqrt(d) scaling (the source of the fractional exponents of BitShiftTTSA), so
no two integer scores are merged into one weight level (unlike rounding Q K^T / sqrt(d) to integers). The power-of-two normalization by
gamma keeps the row sum in (0.5, 1] (Shiftmax); the following TokenBN and spiking neuron are unchanged. gamma is piecewise constant and
treated as a constant in the backward pass; the gradient flows through 2^x into Q and K (surrogate gradients of their neurons).
Scores are computed in fp32 (integers up to the head dimension, exact).

Parameters and buffers are exactly those of transfuser_fullsnn / transfuser_fullsnn_bitshift. Use --transfuser_module transfuser_fullsnn_shiftmax.
"""

import torch

import transfuser_fullsnn_bitshift as _bs

# everything of transfuser_fullsnn_bitshift (and through it transfuser_fullsnn)
for _name in dir(_bs):
    if not _name.startswith('__'):
        globals()[_name] = getattr(_bs, _name)


def shiftmax_weights(scores):
    """ Shiftmax(x)_i = 2^(x_i - gamma(x)), gamma(x) = ceil(log2 sum_j 2^x_j), clipped at 2^-30. scores: integer-valued tensor. """
    with torch.no_grad():
        m = scores.max(dim=-1, keepdim=True)[0]
        gamma = m + torch.ceil(torch.log2(torch.exp2(scores - m).sum(dim=-1, keepdim=True)))
    return torch.exp2((scores - gamma).clamp(-30.0, 0.0))


class ShiftmaxTTSA(_bs.BitShiftTTSA):
    """ BitShiftTTSA with Shiftmax weights on the unscaled integer scores (exact powers of two). """

    def forward(self, x):
        T, B, L, D = x.shape
        q_1 = self.q_lif1.multi_step(x)
        q_conv_out = self.q_lif.multi_step(self.q_norm(self.q_conv(q_1)))
        k_conv_out = self.k_lif.multi_step(self.k_norm(self.k_conv(q_1)))
        Q = self._heads(q_conv_out.flatten(0, 1))
        K = self._heads(k_conv_out.flatten(0, 1))
        V = self._heads(self.v_conv(q_1).flatten(0, 1))
        with torch.autocast(device_type=x.device.type, enabled=False):
            weights = shiftmax_weights(Q.float() @ K.float().transpose(-2, -1))
        att_ = self.attn_drop(weights).to(V.dtype) @ V
        cur_x = att_.permute(0, 2, 1, 3).reshape(T, B, L, D)
        spk_att_ = self.attn_lif.multi_step(self.attn_norm(cur_x))
        return self.proj_drop(self.proj(spk_att_))


class TransfuserBackbone(_bs.TransfuserBackbone):
    """ transfuser_fullsnn_bitshift.TransfuserBackbone with ShiftmaxTTSA in all blocks of the four fusion transformers. """

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        converted = 0
        for module in self.modules():
            if type(module) is _bs.BitShiftTTSA:
                module.__class__ = ShiftmaxTTSA
                converted += 1
        assert converted > 0, 'no BitShiftTTSA found in the fusion transformers'
        print(f'Shiftmax attention in {converted} fusion transformer blocks (unscaled integer scores, exact powers of two)')
