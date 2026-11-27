#!/usr/bin/env python3
"""Audit microtonal test predictions after aligning notes by pitch alone.

This supplementary alignment can be ambiguous when pitches repeat. It does not
replace the saved duration-sensitive evaluation or calculate a new precision.
"""
import json
import argparse
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--experiment', default='experiment 2')
args = parser.parse_args()
source = root / args.experiment / 'final_test/trained_model.json'
data = json.loads(source.read_text())
counts = Counter()
examples = []
for staff in data['staffs']:
    reference = [x.split() for x in staff['reference']]
    predicted = [x.split() for x in staff['predicted']]
    alignment = {}
    matcher = SequenceMatcher(None, [x[1] for x in reference], [x[1] for x in predicted], autojunk=False)
    for a, b, count in matcher.get_matching_blocks():
        for k in range(count):
            alignment[a+k] = b+k
    for i, ref in enumerate(reference):
        if ref[2] not in ('hb', 'h#'):
            continue
        pred = predicted[alignment[i]] if i in alignment else None
        if pred is None:
            outcome = 'unaligned'
        elif pred[2] != ref[2]:
            outcome = 'wrong_accidental'
        elif pred[0] != ref[0]:
            outcome = 'correct_accidental_wrong_duration'
        else:
            outcome = 'correct_accidental_and_duration'
        counts[(ref[2], outcome)] += 1
        if outcome != 'correct_accidental_and_duration':
            examples.append({'image': staff['image'], 'reference_note_position': i+1,
                             'reference': ' '.join(ref), 'predicted': ' '.join(pred) if pred else None,
                             'outcome': outcome})
summary = {symbol: {outcome: counts[(symbol, outcome)] for outcome in
                   ('correct_accidental_and_duration', 'correct_accidental_wrong_duration',
                    'wrong_accidental', 'unaligned')} for symbol in ('hb', 'h#')}
result = {'scope': 'held-out test set, fine-tuned model',
          'method': 'SequenceMatcher aligns by pitch alone; repeated pitches can produce ambiguous alignments.',
          'summary': summary, 'examples': examples}
dest = root / args.experiment / 'final_test/duration_audit.json'
dest.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(summary, indent=2))
