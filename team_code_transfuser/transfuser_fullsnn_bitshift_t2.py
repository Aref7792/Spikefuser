"""
transfuser_fullsnn_bitshift.py (full spiking TransFuser with bit-shift attention) with T = 2 time steps instead of 4.

Nothing else changes. All spiking parts read the number of time steps from config.snn_time_steps (default 4): the encoders
(here, in TransfuserBackbone), the fusion transformers (the time dimension of their input), and the spiking decoders and
heads, which model.LidarCenterNet builds from the same config object after the backbone. TransfuserBackbone sets
config.snn_time_steps before anything is built, so the whole network runs with T steps, also in eval_run.py and in the
closed-loop agent (they load the module named in args.txt).

    config.snn_bitshift_time_steps (2): the number of time steps T

Same parameters and buffers as transfuser_fullsnn_bitshift (T is not a parameter), so checkpoints load in both directions.
Use --transfuser_module transfuser_fullsnn_bitshift_t2.
"""

import transfuser_fullsnn as _base
import transfuser_fullsnn_bitshift as _bitshift

# everything of transfuser_fullsnn_bitshift (SegDecoder, DepthDecoder, make_spiking_heads, BitShiftTTSA, ...)
for _name in dir(_bitshift):
    if not _name.startswith('__'):
        globals()[_name] = getattr(_bitshift, _name)


class TransfuserBackbone(_bitshift.TransfuserBackbone):
    """ transfuser_fullsnn_bitshift.TransfuserBackbone with config.snn_time_steps = T (default 2) for the whole network. """

    def __init__(self, config, *args, **kwargs):
        T = int(getattr(config, 'snn_bitshift_time_steps', 2))
        assert T >= 1, 'snn_bitshift_time_steps must be >= 1'
        config.snn_time_steps = T   # read by the decoders and heads, which are built after the backbone
        super().__init__(config, *args, **kwargs)
        assert self.num_time_steps == T
        print(f'Bit-shift full SNN with T = {T} time steps (encoders, fusion transformers, decoders and heads)')
