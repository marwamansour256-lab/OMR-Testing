"""Selective unfreezing for continued experiment-3 fine-tuning.

No checkpoint is modified by importing this module.
"""
from __future__ import annotations


def configure_final_layers(model):
    """Unfreeze two complete decoder blocks and one active ConvNeXt block."""
    for p in model.parameters():
        p.requires_grad = False
    model.unfreeze_lift_decoder()
    model.unfreeze_key_decoder()
    attention = model.decoder.net.attn_layers
    expected = ('a', 'c', 'f') * 8
    if tuple(attention.layer_types) != expected or len(attention.layers) != 24:
        raise ValueError('Unexpected decoder layout: refusing to guess block boundaries')
    for layer in attention.layers[18:24]:
        for p in layer.parameters():
            p.requires_grad = True
    # Encoder.forward uses forward_intermediates(indices=[2]); stage 3 is unused.
    encoder_block = model.encoder.model.stages[2].blocks[-1]
    for p in encoder_block.parameters():
        p.requires_grad = True
    counts = {'total': sum(p.numel() for p in model.parameters()),
              'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad)}
    return {'decoder_blocks': [6, 7], 'decoder_sublayers': list(range(18, 24)),
            'encoder_block': 'encoder.model.stages.2.blocks.8',
            'reason_encoder': 'Last residual block of the final feature stage actually used by the encoder; permits limited visual adaptation without changing the early backbone.',
            'reason_decoder': 'Final two complete self-attention/cross-attention/feed-forward groups can adapt integration of image evidence with musical sequence context.',
            'parameters': counts,
            'trainable_names': [n for n,p in model.named_parameters() if p.requires_grad]}


def optimizer_groups(model, heads_lr=1e-4, decoder_lr=1e-5, encoder_lr=2e-6):
    """Use the smallest learning rate for the already-trained visual backbone."""
    groups = {name: {'params': [], 'lr': lr, 'weight_decay': 0.0, 'group_name': name}
              for name, lr in [('heads', heads_lr), ('decoder', decoder_lr), ('encoder', encoder_lr)]}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        group = 'encoder' if name.startswith('encoder.') else 'decoder' if name.startswith('decoder.net.attn_layers.') else 'heads'
        groups[group]['params'].append(p)
    if any(not group['params'] for group in groups.values()):
        raise ValueError('At least one requested trainable group is empty')
    return list(groups.values())
