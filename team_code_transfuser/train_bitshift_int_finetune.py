"""
Fine-tuning of the bit-shift SNN with INTEGER attention exponents (user request 2026-11-07, option c: the exact bit-shift model
lost DS in closed loop when the exponents were only rounded at inference).
Same as train_encoder_ablation.py (same arguments), but sets config.snn_bitshift_round = True before training, so every
attention weight is an exact 2^-k in the forward pass and the rounding has a straight-through gradient
(transfuser_fullsnn_bitshift.exp2_attention_weights). train_encoder_ablation.py does not record the flag: the queue script
adds "snn_bitshift_round": true to the run's ablation.json after training, so that every evaluation / caching script that
reads ablation.json builds the integer model.
    torchrun ... train_bitshift_int_finetune.py <train_encoder_ablation.py arguments> --load_file .../model_41.pth --start_epoch 41 \
        --epochs 45 --resume_lr 1e-5
"""
import torch.multiprocessing as mp

import config
import train_encoder_ablation


def main():
    config.GlobalConfig.snn_bitshift_round = True
    print('Integer-exponent fine-tuning: config.snn_bitshift_round = True', flush=True)
    train_encoder_ablation.main()


if __name__ == '__main__':
    mp.set_start_method('fork')
    main()
