"""
train_encoder_ablation.py with a per-step gradient-norm log and a divergence stop (user request 2026-11-12: watch the gradient norm of the
scaled-Shiftmax training). train.py / train_encoder_ablation.py are unchanged; torch.nn.utils.clip_grad_norm_ (called once per step by
train.py) is wrapped.

    GRAD_LOG=<file>          rank 0 appends "unix_time step grad_norm" for steps 1..500 and every 20th step after that
    GRAD_DIVERGE=<value>     after step GRAD_DIVERGE_AFTER (default 2000): if the median of the last 500 norms exceeds the value, rank 0
                             writes <GRAD_LOG>.DIVERGED and raises (torchrun then stops all workers); default 0 = off
"""

import os
import time

import numpy as np
import torch
import torch.multiprocessing as mp

import train_encoder_ablation

_clip = torch.nn.utils.clip_grad_norm_
_LOG = os.environ.get('GRAD_LOG')
_DIVERGE = float(os.environ.get('GRAD_DIVERGE', '0'))
_AFTER = int(os.environ.get('GRAD_DIVERGE_AFTER', '2000'))
_state = {'step': 0, 'recent': []}


def _clip_logged(parameters, max_norm, *args, **kwargs):
    norm = _clip(parameters, max_norm, *args, **kwargs)
    if _LOG and int(os.environ.get('RANK', '0')) == 0:
        _state['step'] += 1
        step, value = _state['step'], float(norm)
        _state['recent'] = (_state['recent'] + [value])[-500:]
        if step <= 500 or step % 20 == 0:
            with open(_LOG, 'a') as f:
                f.write(f'{time.time():.0f} {step} {value:.4e}\n')
        if _DIVERGE > 0 and step > _AFTER and np.median(_state['recent']) > _DIVERGE:
            with open(_LOG + '.DIVERGED', 'w') as f:
                f.write(f'step {step}: median grad norm of the last 500 steps {np.median(_state["recent"]):.3e} > {_DIVERGE:.1e}\n')
            raise RuntimeError(f'gradient norm diverged at step {step}')
    return norm


torch.nn.utils.clip_grad_norm_ = _clip_logged

if __name__ == '__main__':
    mp.set_start_method('fork')
    train_encoder_ablation.main()
