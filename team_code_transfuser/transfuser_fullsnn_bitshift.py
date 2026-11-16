"""
Full spiking TransFuser (transfuser_fullsnn.py) with bit-shift attention in the spiking fusion transformers.

Everything is transfuser_fullsnn.py (encoders, decoders, heads, neurons, I-LIF options, MLPs, normalization) except how
the attention weights of TTSA are computed:

    transfuser_fullsnn.TTSA:  A = spiking neuron (blif) of Q K^T / sqrt(d),   out = (A @ V) / sum(A)   (average of V)
    BitShiftTTSA (here):      A = 2 ^ clamp(Q K^T / sqrt(d) - rowmax, -30, 30), out = A @ V            (not normalized)

as fp16_optimized_exp2_softmax of the Spikingformer variant: base-2 exponentials of the (integer, since Q and K are spikes)
attention scores relative to their row maximum, so the weights are powers of two and A @ V becomes shift-and-add instead of
multiply-and-add. Like there, the weights are not normalized by their sum (the following TokenBN before the spiking neuron
normalizes the scale), and the gradient flows through exp2 and the row maximum.

The scores are scaled by 1 / sqrt(d), d = head dimension (K.size(-1)), as in TTSA and the non-spiking attention (the
Spikingformer variant hard-codes 0.125 = 1 / sqrt(64) for its head dimension 64).

    config.snn_bitshift_round (False): True rounds the exponents to integers (straight-through gradient), so every weight is
              exactly 2^-k, a pure bit shift; False is the variant as written (exponents in steps of 1 / sqrt(d))

The parameters and buffers are exactly the ones of transfuser_fullsnn (the spiking attention neuron blif is kept but not
used), so checkpoints load in both directions. Use --transfuser_module transfuser_fullsnn_bitshift.
"""

import math

import torch

import transfuser_fullsnn as _base

# everything of transfuser_fullsnn (SegDecoder, DepthDecoder, make_spiking_heads, calibrate_spiking_rates, ...)
for _name in dir(_base):
    if not _name.startswith('__'):
        globals()[_name] = getattr(_base, _name)


def exp2_attention_weights(scores, rounding=False):
    """ 2 ^ clamp(scores - rowmax, -30, 30) (fp16_optimized_exp2_softmax of the Spikingformer variant, out of place). """
    exponent = (scores - scores.max(dim=-1, keepdim=True)[0]).clamp(-30.0, 30.0)
    if rounding:   # integer exponents: weights 2^-k, a bit shift; straight-through gradient
        exponent = exponent + (torch.round(exponent) - exponent).detach()
    return torch.exp2(exponent)


class BitShiftTTSA(_base.TTSA):
    """ TTSA with bit-shift (base-2 exponential) attention weights instead of the spiking attention map. Instances are
    converted from TTSA (same parameters), see TransfuserBackbone. """

    bitshift_round = False

    def forward(self, x):
        # x: (T, B, L, D), all time steps at once (as TTSA)
        T, B, L, D = x.shape
        q_1 = self.q_lif1.multi_step(x)
        q_conv_out = self.q_lif.multi_step(self.q_norm(self.q_conv(q_1)))
        k_conv_out = self.k_lif.multi_step(self.k_norm(self.k_conv(q_1)))
        Q = self._heads(q_conv_out.flatten(0, 1)) # (T*B, H, L, Dh)
        K = self._heads(k_conv_out.flatten(0, 1))
        V = self._heads(self.v_conv(q_1).flatten(0, 1))
        weights = exp2_attention_weights((Q @ K.transpose(-2, -1)) * (1.0 / math.sqrt(K.size(-1))), self.bitshift_round)
        att_ = self.attn_drop(weights) @ V
        cur_x = att_.permute(0, 2, 1, 3).reshape(T, B, L, D)
        spk_att_ = self.attn_lif.multi_step(self.attn_norm(cur_x))
        return self.proj_drop(self.proj(spk_att_))


class TransfuserBackbone(_base.TransfuserBackbone):
    """ transfuser_fullsnn.TransfuserBackbone with BitShiftTTSA in all blocks of the four fusion transformers. """

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        rounding = bool(getattr(config, 'snn_bitshift_round', False))
        converted = 0
        for module in self.modules():
            if type(module) is _base.TTSA:
                module.__class__ = BitShiftTTSA
                module.bitshift_round = rounding
                converted += 1
        assert converted > 0, 'no TTSA found in the fusion transformers'
        print(f'Bit-shift attention in {converted} fusion transformer blocks (scale 1/sqrt(head dim), integer exponents {rounding})')
