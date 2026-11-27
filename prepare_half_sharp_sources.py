#!/usr/bin/env python3
"""Make reproducible synthetic half-sharp score inputs from clean dataset references.

Original pairs are never modified. Counts refer to pitched notes, not printed signs.
"""
import argparse
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

from staff_dataset import key_steps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=Path('dataset_arabic'))
    p.add_argument('--output', type=Path, default=Path('dataset_arabic/half_sharp_sources'))
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    entries = [json.loads(line) for line in (args.dataset / 'manifest.jsonl').open()]
    entries = [e for e in entries if e['variant'] == 'clean']
    trees, candidates, target = [], [], 0
    rng = random.Random(args.seed)
    for entry in entries:
        root = ET.parse(args.dataset / entry['reference']).getroot()
        trees.append((entry, root))
        for part in root.findall('part'):
            altered = set()
            for measure in part.findall('measure'):
                key = measure.find('attributes/key')
                if key is not None:
                    altered = key_steps(key)
                notes = measure.findall('note')
                pitches = [(n.findtext('pitch/step'), n.findtext('pitch/octave')) for n in notes if n.find('pitch') is not None]
                for n in notes:
                    pitch = n.find('pitch')
                    if pitch is None:
                        continue
                    alter = pitch.findtext('alter')
                    if alter is not None and -1 < float(alter) < 0:
                        target += 1
                    pair = (pitch.findtext('step'), pitch.findtext('octave'))
                    if (pitches.count(pair) == 1 and pair[0] not in altered and
                        n.find('accidental') is None and alter is None and
                        n.find('tie') is None and n.find('notations/tied') is None and
                        n.find('chord') is None and n.find('grace') is None):
                        candidates.append((entry['score_id'], n))
    if len(candidates) < target:
        raise ValueError(f'Only {len(candidates)} candidates for {target} half-flat notes')
    rng.shuffle(candidates)
    per_score = {}
    for score_id, note in candidates[:target]:
        pitch = note.find('pitch')
        alter = ET.Element('alter'); alter.text = '0.5'; pitch.insert(1, alter)
        acc = ET.Element('accidental'); acc.text = 'quarter-sharp'
        after = [i for i, c in enumerate(note) if c.tag in ('type', 'dot')]
        note.insert(after[-1] + 1 if after else len(note), acc)
        per_score[score_id] = per_score.get(score_id, 0) + 1
    for entry, root in trees:
        ET.ElementTree(root).write(args.output / (entry['score_id'] + '.musicxml'), encoding='utf-8', xml_declaration=True)
    report = {'seed': args.seed, 'source_dataset': str(args.dataset), 'scores': len(trees),
              'half_flat_reference_notes': target, 'eligible_notes': len(candidates),
              'half_sharps_inserted': target, 'insertions_by_score': per_score,
              'note': 'Synthetic edits; verify the rendered MusicXML and images before use.'}
    (args.output / 'insertion_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'insertions_by_score'}, indent=2))


if __name__ == '__main__':
    main()
