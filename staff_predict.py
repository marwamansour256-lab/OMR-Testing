#!/usr/bin/env python3
"""Run a homr transformer checkpoint on staff images (no distortion) and score it against the labels.

  python staff_predict.py --index staff_dataset/tiny_check.txt --out experiments/x/before_tiny \
      [--checkpoint experiments/x/best_model.pth]     (default: homr's original model 396)

Writes <out>.json (every staff: reference and predicted tokens, per-note comparison) and <out>.csv
(one row per staff), and prints a summary. Notes are aligned by duration+pitch; the accidental of
each aligned note is then compared, so a half-flat read as a flat shows up as "hb -> b".
Metrics: complete-note recall/precision (duration, pitch and accidental all right) and precision /
recall for half-flat (hb) and half-sharp (h#) separately, plus the accidental confusion table.
"""
from __future__ import annotations
import argparse
import csv
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import sys

HOMR_SOURCE = Path(__file__).resolve().parent / 'homr_source'
sys.path.insert(0, str(HOMR_SOURCE))

import torch  # noqa: E402

from homr.staff_parsing import add_image_into_tr_omr_canvas  # noqa: E402
from homr.transformer.configs import Config  # noqa: E402
from training.architecture.transformer.tromr_arch import load_model  # noqa: E402
from training.transformer.image_utils import (  # noqa: E402
    ndarray_to_tensor, pad_to_3_dims, prepare_for_tensor, read_image_to_ndarray)
from training.transformer.training_vocabulary import read_tokens  # noqa: E402

NEW = ('hb', 'h#')

def notes(symbols) -> list[tuple[str, str, str]]:
    return [(s.rhythm, s.pitch, s.lift) for s in symbols if s.rhythm.startswith('note')]

def compare(ref, pred) -> dict:
    """Align reference and predicted notes; return matched pairs and complete-note matches."""
    full = SequenceMatcher(None, ref, pred, autojunk=False)
    complete = sum(b.size for b in full.get_matching_blocks())
    by_pitch = SequenceMatcher(None, [r[:2] for r in ref], [p[:2] for p in pred], autojunk=False)
    pairs = [(ref[b.a + k][2], pred[b.b + k][2], ref[b.a + k][1]) for b in by_pitch.get_matching_blocks()
             for k in range(b.size)]
    return {'complete': complete, 'pairs': pairs}

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='Output path without extension')
    parser.add_argument('--checkpoint', type=Path, help="Default: homr's original pretrained model")
    parser.add_argument('--label', default='', help='Free text stored with the results, e.g. "training-set results"')
    args = parser.parse_args(argv)
    config = Config()
    # homr resolves the checkpoint against the current folder; use the copy inside homr_source
    config.filepaths.checkpoint = str(args.checkpoint.resolve() if args.checkpoint else
                                      HOMR_SOURCE / Path(config.filepaths.checkpoint).relative_to(Path.cwd()))
    model = load_model(config); model.eval()
    device = next(model.parameters()).device
    staffs, totals = [], Counter()
    confusion = Counter()
    index_lines = args.index.read_text(encoding='utf-8').splitlines()
    for item_number, line in enumerate(index_lines, 1):
        image, tokens = line.strip().split(',')
        img = add_image_into_tr_omr_canvas(read_image_to_ndarray(image))
        x = pad_to_3_dims(ndarray_to_tensor(prepare_for_tensor(img))).unsqueeze(0).to(device)
        with torch.no_grad():
            predicted = model.generate(x)
        ref, pred = notes(read_tokens(tokens)), notes(predicted)
        ref_keys = [s.rhythm for s in read_tokens(tokens) if s.rhythm.startswith('keySignature')]
        pred_keys = [s.rhythm for s in predicted if s.rhythm.startswith('keySignature')]
        predicted_key_symbols = [s for s in predicted if s.rhythm.startswith('keySignature')]
        totals['key_staffs'] += 1
        totals['key_exact'] += ref_keys == pred_keys
        micro_key = any(not k.split('_')[1].lstrip('-').isdigit() for k in ref_keys)
        if micro_key:
            totals['micro_key_staffs'] += 1
            totals['micro_key_exact'] += ref_keys == pred_keys
        for marker, prefix in [('hb', 'half_flat_key'), ('h#', 'half_sharp_key')]:
            if any(marker in k for k in ref_keys):
                totals[prefix + '_staffs'] += 1
                totals[prefix + '_exact'] += ref_keys == pred_keys
        c = compare(ref, pred)
        stats = Counter(ref_notes=len(ref), pred_notes=len(pred), complete=c['complete'])
        for r, p, _ in c['pairs']:
            confusion[(r, p)] += 1
            for t in NEW:
                stats[f'{t}_tp'] += r == t and p == t
                stats[f'{t}_fn'] += r == t and p != t
                stats[f'{t}_fp'] += r != t and p == t
        for t in NEW:  # reference notes of the new kind that were not even aligned are misses too
            stats[f'{t}_ref'] = sum(1 for n in ref if n[2] == t)
            stats[f'{t}_pred'] = sum(1 for n in pred if n[2] == t)
        totals.update(stats)
        staffs.append({'image': image, 'tokens': tokens, **stats,
                       'reference_key_signatures': ref_keys, 'predicted_key_signatures': pred_keys,
                       'predicted_key_symbols': [str(s) for s in predicted_key_symbols],
                       'predicted_key_symbols_valid': all(s.is_valid() for s in predicted_key_symbols),
                       'key_signature_exact': ref_keys == pred_keys,
                       'reference': [' '.join(n) for n in ref], 'predicted': [' '.join(n) for n in pred],
                       'accidental_pairs': [f'{p[2]}: {p[0] or "-"} -> {p[1] or "-"}' for p in c['pairs'] if p[0] != p[1]]})
        if item_number % 50 == 0 or item_number == len(index_lines):
            print(f'Evaluated {item_number}/{len(index_lines)} staff images', file=sys.stderr, flush=True)

    def ratio(a, b):
        return round(a / b, 4) if b else None
    summary = {'label': args.label, 'checkpoint': config.filepaths.checkpoint, 'index': str(args.index), 'staffs': len(staffs),
               'complete_note_recall': ratio(totals['complete'], totals['ref_notes']),
               'complete_note_precision': ratio(totals['complete'], totals['pred_notes'])}
    summary['key_signatures'] = {'staffs': totals['key_staffs'], 'exact': totals['key_exact'],
                                'accuracy': ratio(totals['key_exact'], totals['key_staffs']),
                                'microtonal_staffs': totals['micro_key_staffs'],
                                'microtonal_exact': totals['micro_key_exact'],
                                'microtonal_accuracy': ratio(totals['micro_key_exact'], totals['micro_key_staffs'])}
    for prefix in ('half_flat_key', 'half_sharp_key'):
        summary['key_signatures'][prefix] = {'staffs': totals[prefix + '_staffs'],
                                            'exact': totals[prefix + '_exact'],
                                            'accuracy': ratio(totals[prefix + '_exact'], totals[prefix + '_staffs'])}
    for t in NEW:
        summary[t] = {'reference_notes': totals[f'{t}_ref'], 'predicted_notes': totals[f'{t}_pred'],
                      'correct': totals[f'{t}_tp'],
                      'recall': ratio(totals[f'{t}_tp'], totals[f'{t}_ref']),
                      'precision': ratio(totals[f'{t}_tp'], totals[f'{t}_pred'])}
    summary['accidental_confusion'] = {f'{r or "-"} -> {p or "-"}': n for (r, p), n in sorted(confusion.items()) if r != p}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix('.json').write_text(json.dumps({'summary': summary, 'staffs': staffs}, indent=1))
    fields = ['image', 'ref_notes', 'pred_notes', 'complete', 'hb_ref', 'hb_tp', 'hb_fp', 'h#_ref', 'h#_tp', 'h#_fp',
              'reference_key_signatures', 'predicted_key_signatures', 'key_signature_exact']
    with args.out.with_suffix('.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader()
        for s in staffs:
            w.writerow({**s, 'image': Path(s['image']).name})
    print(json.dumps(summary, indent=1))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
