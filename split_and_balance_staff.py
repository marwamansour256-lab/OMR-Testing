#!/usr/bin/env python3
"""Split the existing staff data by contiguous book-page blocks and balance training.

Only training examples are changed. Originals remain in images/labels/tokens. MuseScore
re-renders changed examples and they are included only after their labels are checked.
"""
import csv
import json
import random
import re
import shutil
import subprocess
import os
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from staff_dataset import crop_staff, key_steps
from staff_tokens import staff_tokens
from training.transformer.training_vocabulary import token_lines_to_str

ROOT = Path('staff_dataset_arabic_large').resolve()
SEED = 417


def page_number(score):
    match = re.search(r'(\d{5})_([LR])', score)
    if not match:
        raise ValueError(f'No source page in {score}')
    return int(match[1]) * 2 + (match[2] == 'R')


def micro_notes(path):
    result = []
    for note in ET.parse(path).iter('note'):
        if note.find('pitch') is None or note.find('grace') is not None:
            continue
        alter = float(note.findtext('pitch/alter') or 0)
        if -1 < alter < 0 or 0 < alter < 1:
            result.append((note.findtext('pitch/step') + note.findtext('pitch/octave'), 'hb' if alter < 0 else 'h#'))
    return result


def note_signature(path):
    root = ET.parse(path).getroot()
    return [(n.findtext('pitch/step'), n.findtext('pitch/octave'),
             round(float(n.findtext('pitch/alter') or 0), 2), n.findtext('duration'),
             n.find('rest') is not None) for n in root.iter('note')]


def choose_split(rows):
    # 12 adjacent scanned pages form a block. Never split a page or block. Assign
    # entire blocks, optimizing staff counts and half-flat representation.
    by_block = defaultdict(list)
    for row in rows:
        row['page_number'] = page_number(row['score_id'])
        row['block'] = row['page_number'] // 12
        row['hf_notes'] = sum(kind == 'hb' for _, kind in micro_notes(ROOT / 'labels' / (row['id'] + '.musicxml')))
        by_block[row['block']].append(row)
    blocks = list(by_block)
    rng = random.Random(SEED)
    best = None
    for _ in range(20000):
        shuffled = rng.sample(blocks, len(blocks))
        assignments = {b: ('test' if i < 2 else 'validation' if i < 4 else 'train') for i, b in enumerate(shuffled)}
        held = {r['page_number'] for r in rows if assignments[r['block']] != 'train'}
        groups = defaultdict(list)
        for row in rows:
            split = assignments[row['block']]
            if split == 'train' and any(row['page_number'] + delta in held for delta in (-1, 0, 1)):
                split = 'buffer'
            groups[split].append(row)
        hf = {s: sum(r['hf_notes'] for r in groups[s]) for s in ('train', 'validation', 'test')}
        if min(hf['validation'], hf['test']) < 12:
            continue
        total = sum(len(groups[s]) for s in ('train', 'validation', 'test'))
        cost = sum(abs(len(groups[s]) / total - target) * 6 for s, target in [('train', .8), ('validation', .1), ('test', .1)])
        cost += sum(abs(hf[s] / max(1, sum(hf.values())) - target) for s, target in [('train', .8), ('validation', .1), ('test', .1)])
        cost += len(groups['buffer']) / len(rows)
        if best is None or cost < best[0]:
            best = (cost, groups, assignments)
    if best is None:
        raise ValueError('No split has enough half-flat notes in each held-out set')
    return best[1], best[2]


def candidates(path):
    root = ET.parse(path).getroot()
    result = []
    for part in root.findall('part'):
        altered = set()
        for measure in part.findall('measure'):
            key = measure.find('attributes/key')
            if key is not None:
                altered = key_steps(key)
            notes = [n for n in measure.findall('note') if n.find('pitch') is not None]
            pitches = [(n.findtext('pitch/step'), n.findtext('pitch/octave')) for n in notes]
            for note, pitch in zip(notes, pitches):
                if (pitches.count(pitch) == 1 and pitch[0] not in altered and
                    note.find('accidental') is None and note.find('pitch/alter') is None and
                    note.find('tie') is None and note.find('notations/tied') is None and
                    note.find('chord') is None and note.find('grace') is None):
                    result.append(note)
    return root, result


def main():
    rows = [r for r in csv.DictReader((ROOT / 'staffs.csv').open()) if r['status'] == 'ready']
    groups, blocks = choose_split(rows)
    for split in ('train', 'validation', 'test'):
        (ROOT / split).mkdir(exist_ok=False)
    (ROOT / '_balanced_work').mkdir(exist_ok=False)
    rng = random.Random(SEED)
    # Copy the exact original examples. Buffer examples stay only in the original directories.
    for split in ('train', 'validation', 'test'):
        for row in groups[split]:
            for folder, ext in [('images', 'png'), ('labels', 'musicxml'), ('tokens', 'tokens')]:
                src = ROOT / folder / f"{row['id']}.{ext}"
                shutil.copy2(src, ROOT / split / src.name)
    train = groups['train']
    before = Counter(kind for row in train for _, kind in micro_notes(ROOT / 'labels' / (row['id'] + '.musicxml')))
    target = max(0, before['h#'] - before['hb'])
    selected = []
    order = list(train); rng.shuffle(order)
    for row in order:
        root, possible = candidates(ROOT / 'labels' / (row['id'] + '.musicxml'))
        rng.shuffle(possible)
        # Spread additions across staves rather than crowding one image.
        chosen = possible[:min(2, target - len(selected))]
        if not chosen:
            continue
        for note in chosen:
            pitch = note.find('pitch'); alter = ET.Element('alter'); alter.text = '-0.44'; pitch.insert(1, alter)
            sign = ET.Element('accidental'); sign.text = 'slash-flat'
            after = [i for i, item in enumerate(note) if item.tag in ('type', 'dot')]
            note.insert(after[-1] + 1 if after else len(note), sign)
            selected.append(row['id'])
        ET.ElementTree(root).write(ROOT / '_balanced_work' / f"{row['id']}.musicxml", encoding='utf-8', xml_declaration=True)
        if len(selected) >= target:
            break
    jobs = []
    for sid in sorted(set(selected)):
        jobs.append({'in': str(ROOT / '_balanced_work' / f'{sid}.musicxml'),
                     'out': [str(ROOT / '_balanced_work' / f'{sid}.png'),
                             str(ROOT / '_balanced_work' / f'{sid}.export.musicxml')]})
    (ROOT / '_balanced_work' / 'jobs.json').write_text(json.dumps(jobs))
    with (ROOT / '_balanced_work' / 'renderer.log').open('w') as log:
        result = subprocess.run(['mscore', '-r', '300', '-j', str(ROOT / '_balanced_work' / 'jobs.json')],
                                env={**os.environ, 'QT_QPA_PLATFORM': 'offscreen'}, stdout=log, stderr=log)
    failures = []
    applied = 0
    for sid in sorted(set(selected)):
        work = ROOT / '_balanced_work'; source = work / f'{sid}.musicxml'; label = work / f'{sid}.export.musicxml'
        pages = sorted(work.glob(f'{sid}-*.png'))
        try:
            if not label.exists() or len(pages) != 1:
                raise ValueError(f'expected one image and a label; got {len(pages)} images')
            if note_signature(source) != note_signature(label):
                raise ValueError('rendered MusicXML changed notes')
            tmp = work / f'{sid}.cropped.png'
            if crop_staff(pages[0], tmp)[0] != 1:
                raise ValueError('rendered more than one staff')
            symbols = staff_tokens(label)
            expected = micro_notes(label)
            actual = [(s.pitch, s.lift) for s in symbols if s.rhythm.startswith('note') and s.lift in ('hb', 'h#')]
            if expected != actual:
                raise ValueError('microtonal token sequence disagrees with MusicXML')
            (ROOT / 'train' / f'{sid}.tokens').write_text(token_lines_to_str(symbols), encoding='utf-8')
            shutil.copy2(label, ROOT / 'train' / f'{sid}.musicxml')
            shutil.copy2(tmp, ROOT / 'train' / f'{sid}.png')
            applied += selected.count(sid)
        except Exception as exc:
            failures.append({'id': sid, 'reason': str(exc)})
    summary = {'seed': SEED, 'block_size_book_pages': 12, 'rule': 'blocks of consecutive source pages; training pages adjacent to validation/test pages excluded',
               'composition_boundaries_verified': False, 'block_assignments': blocks,
               'buffer_pages': sorted({r['page_number'] for r in groups['buffer']}),
               'source_staves': len(rows), 'training_synthetic_half_flats_requested': target,
               'training_synthetic_half_flats_applied': applied, 'render_exit_code': result.returncode,
               'failures': failures, 'splits': {}}
    for split in ('train', 'validation', 'test'):
        items = groups[split]
        index = []
        counts = Counter()
        for row in items:
            sid = row['id']; folder = ROOT / split
            index.append(f'{folder / (sid + ".png")},{folder / (sid + ".tokens")}\n')
            counts.update(kind for _, kind in micro_notes(folder / (sid + '.musicxml')))
        (ROOT / f'{split}.txt').write_text(''.join(index))
        summary['splits'][split] = {'staves': len(items), 'source_scores': len({r['score_id'] for r in items}),
                                    'half_flat_notes': counts['hb'], 'half_sharp_notes': counts['h#']}
    summary['excluded_buffer_staves'] = len(groups['buffer'])
    (ROOT / 'split_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return int(bool(failures) or result.returncode != 0 or applied != target)


if __name__ == '__main__':
    raise SystemExit(main())
