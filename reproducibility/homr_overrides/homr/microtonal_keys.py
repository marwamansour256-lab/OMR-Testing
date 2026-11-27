"""Strict encoding of the supported, whole microtonal key signatures."""
import re

from homr.transformer.vocabulary import MICROTONAL_KEY_SIGNATURES


def key_token(entries):
    parts = []
    seen = set()
    for step, alter in entries:
        if step in seen or step not in 'ABCDEFG':
            raise ValueError('Invalid or duplicated key step')
        seen.add(step)
        value = float(alter)
        sign = 'hb' if -1 < value < 0 else 'h#' if 0 < value < 1 else {-1: 'b', 1: '#', 0: 'N'}.get(value)
        if sign is None:
            raise ValueError(f'Unsupported key alteration: {value}')
        parts.append(step + sign)
    token = 'keySignature_' + '_'.join(parts)
    if token not in MICROTONAL_KEY_SIGNATURES:
        raise ValueError(f'Unsupported microtonal key combination: {token}')
    return token


def key_entries(token):
    if token not in MICROTONAL_KEY_SIGNATURES:
        raise ValueError(f'Unsupported microtonal key: {token}')
    entries = []
    for part in token.split('_')[1:]:
        match = re.fullmatch(r'([A-G])(hb|h#|b|#|N)', part)
        if not match:
            raise ValueError(f'Invalid key component {part}')
        step, sign = match.groups()
        value, symbol = {'hb': (-0.44, 'slash-flat'), 'h#': (0.5, 'quarter-sharp'),
                         'b': (-1, 'flat'), '#': (1, 'sharp'), 'N': (0, 'natural')}[sign]
        entries.append((step, value, symbol))
    return entries
