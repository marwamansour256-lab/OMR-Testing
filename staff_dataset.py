#!/usr/bin/env python3
"""Small single-staff dataset for the first homr fine-tuning experiment (half-flats and half-sharps).

Steps, in this order:
  1. Split book pages into train / validation / test BEFORE cropping. Pages next to a validation or
     test page are left out of training, because a piece can continue onto the next page.
  2. Cut each chosen page's MusicXML (input_xml_arabic) into single staves at the book's line breaks,
     carrying clef, key and time signature into every staff.
  3. Add synthetic half-sharps (sharp with one vertical stroke, alter +0.5) to plain notes until each
     split has about as many half-sharps as half-flats. They are flagged as synthetic in staffs.csv.
  4. MuseScore draws each staff; its own MusicXML export of what it drew is the label, so the image
     and the label cannot disagree. The image is cropped to the staff.

Only staves whose key signature has no half-flat are used (key-signature half-flats are a later step).
Half-flats are the book's slashed flat (alter -0.44, slash-flat), as everywhere else in this project.
"""
from __future__ import annotations
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from restore_arabic_accidentals import split_staves, pitched_notes, local, child, HALF_FLAT, HALF_FLAT_SYMBOL

HALF_SHARP, HALF_SHARP_SYMBOL = 0.5, 'quarter-sharp'  # MuseScore draws a sharp with one vertical stroke
ORDINARY_SIGNS = ('flat', 'sharp', 'natural', 'flat-flat', 'double-sharp')
# Wide, short page so MuseScore keeps a whole book staff on one line.
PAGE = '<defaults><scaling><millimeters>7</millimeters><tenths>40</tenths></scaling><page-layout><page-height>900</page-height><page-width>4200</page-width>' \
       '<page-margins type="both"><left-margin>60</left-margin><right-margin>60</right-margin>' \
       '<top-margin>60</top-margin><bottom-margin>60</bottom-margin></page-margins></page-layout></defaults>'

def page_index(name: str) -> int:
    """Reading order of a book page: 00007_L -> 14, 00007_R -> 15."""
    m = re.search(r'(\d{5})_([LR])', name)
    return int(m[1]) * 2 + (m[2] == 'R')

def staves_with_context(path: Path) -> list[dict]:
    """Each staff of a page as its measures plus the divisions/key/time/clef in force at its start."""
    root = ET.parse(path).getroot()
    state = {'divisions': None, 'key': None, 'time': None, 'clef': None}
    out = []
    for number, measures in enumerate(split_staves(root), 1):
        start = dict(state)
        for measure in measures:
            for attributes in (a for a in measure if local(a) == 'attributes'):
                for name in state:
                    element = child(attributes, name)
                    if element is not None:
                        state[name] = element
        out.append({'staff': number, 'measures': measures, 'context': start})
    return out

def key_has_half_flat(key) -> bool:
    return key is not None and any(local(c) == 'key-alter' and -1 < float(c.text) < 0 for c in key)

def effective_key(staff: dict):
    """The key at the staff's start, or the first key set inside its first measure."""
    first = staff['measures'][0]
    for attributes in (a for a in first if local(a) == 'attributes'):
        if child(attributes, 'key') is not None:
            return child(attributes, 'key')
    return staff['context']['key']

def hidden_half_flats(staff: dict) -> int:
    """Half-flat notes the image cannot show: no slashed flat on the note or earlier in its measure
    (e.g. homr misread the key signature, so the key drawn has no half-flat)."""
    hidden = 0
    for measure in staff['measures']:
        printed = set()
        for _, note, step, octave in pitched_notes([measure]):
            alter = child(child(note, 'pitch'), 'alter')
            acc = child(note, 'accidental')
            if acc is not None and acc.text == HALF_FLAT_SYMBOL:
                printed.add((step, octave))
            elif alter is not None and -1 < float(alter.text) < 0 and (step, octave) not in printed:
                hidden += 1
    return hidden

def staff_score(staff: dict) -> ET.Element:
    """A one-staff MusicXML score: the staff's measures, renumbered, with its signatures in measure 1."""
    root = ET.fromstring(f'<score-partwise version="4.0">{PAGE}<part-list><score-part id="P1">'
                         '<part-name print-object="no"></part-name></score-part></part-list><part id="P1"/></score-partwise>')
    part = root.find('part')
    for index, original in enumerate(staff['measures'], 1):
        measure = copy.deepcopy(original); measure.set('number', str(index))
        for e in [e for e in measure if local(e) == 'print']:
            measure.remove(e)
        part.append(measure)
    first = part[0]
    given = {local(c) for a in first if local(a) == 'attributes' for c in a}
    attributes = ET.Element('attributes')
    for name in ('divisions', 'key', 'time', 'clef'):
        if name not in given and staff['context'][name] is not None:
            attributes.append(copy.deepcopy(staff['context'][name]))
    first.insert(0, attributes)
    return root

def visible_signs(score: ET.Element) -> dict:
    """Signs drawn beside notes (MuseScore's export lists every drawn accidental)."""
    counts = {'half_flat': 0, 'half_sharp': 0, 'ordinary': 0, 'notes': 0}
    for note in score.iter('note'):
        if note.find('pitch') is None:
            continue
        counts['notes'] += 1
        acc = note.find('accidental')
        if acc is None:
            continue
        sign = acc.text.strip()
        if sign == HALF_FLAT_SYMBOL: counts['half_flat'] += 1
        elif sign == HALF_SHARP_SYMBOL: counts['half_sharp'] += 1
        elif sign in ORDINARY_SIGNS: counts['ordinary'] += 1
    return counts

def key_steps(key) -> set[str]:
    """Steps the key signature alters (so a plain-looking note there is not a natural)."""
    if key is None:
        return set()
    fifths = child(key, 'fifths')
    if fifths is not None:
        f = int(fifths.text)
        return set('BEADGCF'[:-f]) if f < 0 else set('FCGDAEB'[:f])
    return {c.text for c in key if local(c) == 'key-step'}

def add_half_sharps(score: ET.Element, wanted: int, rng: random.Random, altered: set[str]) -> int:
    """Turn up to `wanted` plain notes into half-sharps with the sign drawn. A note qualifies if it has no
    accidental, no alter, is not altered by the key, is not tied, and is the only note of its pitch in its
    measure (so no later note silently inherits the half-sharp). F and C first: the usual Arabic half-sharps."""
    candidates = []
    for measure in score.find('part'):
        notes = [n for n in measure if local(n) == 'note' and n.find('pitch') is not None and n.find('grace') is None]
        pitches = [(n.find('pitch/step').text, n.find('pitch/octave').text) for n in notes]
        for n, p in zip(notes, pitches):
            if (pitches.count(p) == 1 and n.find('accidental') is None and n.find('pitch/alter') is None
                    and n.find('tie') is None and n.find('chord') is None and p[0] not in altered):
                candidates.append((p[0] not in 'FC', rng.random(), n))
    chosen = [n for _, _, n in sorted(candidates, key=lambda c: c[:2])[:wanted]]
    for n in chosen:
        pitch = n.find('pitch'); alter = ET.Element('alter'); alter.text = f'{HALF_SHARP:g}'
        pitch.insert(1, alter)
        acc = ET.Element('accidental'); acc.text = HALF_SHARP_SYMBOL
        after = [i for i, c in enumerate(n) if local(c) in ('type', 'dot')]
        n.insert(after[-1] + 1 if after else len(n), acc)
    return len(chosen)

def crop_staff(png: Path, dest: Path) -> tuple[int, int]:
    """Crop to the single staff with room for ledger lines; returns the number of staves found."""
    im = Image.open(png).convert('L'); ink = np.array(im) < 128
    # staff lines run (almost) the whole width of the music; beams and slurs do not
    cols = np.where(ink.any(0))[0]
    rows = np.where(ink.sum(1) > 0.8 * (cols[-1] - cols[0]))[0]
    groups = np.split(rows, np.where(np.diff(rows) > 30)[0] + 1) if len(rows) else []
    staves = [g for g in groups if len(g)]
    if not staves:
        raise ValueError('no staff found')
    top, bottom = staves[0][0], staves[0][-1]
    space = (bottom - top) / 4
    y0, y1 = max(0, int(top - 4 * space)), min(ink.shape[0], int(bottom + 4 * space))
    cols = np.where(ink[y0:y1].any(0))[0]
    x0, x1 = max(0, cols[0] - int(space)), min(ink.shape[1], cols[-1] + int(space))
    im.crop((x0, y0, x1, y1)).save(dest)
    return len(staves), y1 - y0

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', type=Path, default=Path('input_xml_arabic'))
    parser.add_argument('--output', type=Path, default=Path('staff_dataset'))
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--dpi', type=int, default=300)
    parser.add_argument('--plan', nargs=3, type=int, default=[26, 8, 10], metavar=('TRAIN', 'VAL', 'TEST'),
                        help='Number of staves per split')
    parser.add_argument('--skip-failed-from', type=Path, default=Path('dataset_arabic/last_run.json'),
                        help='Leave out pages MuseScore could not read when building the main dataset')
    args = parser.parse_args(argv)
    rng = random.Random(args.seed)
    if args.output.exists():
        shutil.rmtree(args.output)  # this script's own output only; rebuilt from scratch every run
    unreadable = set()
    if args.skip_failed_from.is_file():
        unreadable = {Path(f['input']).stem for f in json.loads(args.skip_failed_from.read_text())['failures']}

    # 1. Candidate staves per page (no half-flat in the key signature, at least 8 notes).
    pages = {}
    for path in sorted(args.input.glob('*.musicxml')):
        if path.stem in unreadable:
            continue
        good = []
        for staff in staves_with_context(path):
            if key_has_half_flat(effective_key(staff)) or len(pitched_notes(staff['measures'])) < 8:
                continue
            if hidden_half_flats(staff):
                continue
            # one staff only: homr reads some book lines as a two-staff (piano) system
            if any(e.text and e.text.strip() != '1' for m in staff['measures'] for e in m.iter('staff')) \
                    or any(True for m in staff['measures'] for _ in m.iter('staves')):
                continue
            hf = sum(1 for _, n, _, _ in pitched_notes(staff['measures'])
                     if n.find('accidental') is not None and n.find('accidental').text == HALF_FLAT_SYMBOL)
            good.append({**staff, 'half_flats_in': hf})
        if good:
            pages[path.stem] = (path, good)

    # Split pages: pages with printed half-flats are shared out first so every split has some.
    with_hf = sorted((p for p in pages if any(s['half_flats_in'] for s in pages[p][1])), key=page_index)
    rng.shuffle(with_hf)
    split_of, budget = {}, {'test': 4, 'validation': 3}
    for page in with_hf:
        for split in ('test', 'validation'):
            near = any(abs(page_index(page) - page_index(q)) <= 1 for q, s in split_of.items() if s != split)
            if budget[split] and not near:
                split_of[page] = split; budget[split] -= 1; break
    held = [p for p, s in split_of.items()]
    blocked = {p for p in pages if p not in split_of and any(abs(page_index(p) - page_index(q)) <= 1 for q in held)}
    for page in pages:
        if page not in split_of and page not in blocked:
            split_of[page] = 'train'

    # 2. Choose staves: half-flat staves, plain staves for half-sharps, ordinary staves.
    targets = dict(zip(('train', 'validation', 'test'), args.plan))
    chosen = []
    for split in ('train', 'validation', 'test'):
        mine = [(p, s) for p, (path, staves) in pages.items() if split_of.get(p) == split for s in staves]
        rng.shuffle(mine)
        hf = [x for x in mine if x[1]['half_flats_in']]
        plain = [x for x in mine if not x[1]['half_flats_in']]
        n_hf = min(len(hf), round(targets[split] * 0.4))
        n_hs = round(targets[split] * 0.4)
        n_ord = targets[split] - n_hf - n_hs
        picks = ([(x, 'half_flat') for x in hf[:n_hf]] + [(x, 'half_sharp') for x in plain[:n_hs]]
                 + [(x, 'ordinary') for x in plain[n_hs:n_hs + n_ord]])
        chosen += [(split, role, page, staff) for (page, staff), role in picks]

    # 3. Build each staff score; add half-sharps until each split's count matches its half-flats.
    out = args.output
    for split in ('train', 'validation', 'test'):
        (out / split).mkdir(parents=True, exist_ok=True)
    work = out / '_render'; work.mkdir(exist_ok=True)
    rows, jobs = [], []
    for split in ('train', 'validation', 'test'):
        items = [c for c in chosen if c[0] == split]
        hf_total = sum(c[3]['half_flats_in'] for c in items)
        hs_staffs = [c for c in items if c[1] == 'half_sharp']
        # half-sharps go to the half-sharp staves, plus one in some half-flat staves (a staff can have both)
        both = [c for c in items if c[1] == 'half_flat'][: max(1, len(hs_staffs) // 3)]
        receivers = hs_staffs + both
        share = {id(c): 0 for c in receivers}
        for i in range(hf_total):
            share[id(receivers[i % len(receivers)])] += 1
        for item in items:
            _, role, page, staff = item
            sid = f'{page.split("-")[-1]}_s{staff["staff"]:02d}'
            score = staff_score(staff)
            altered = key_steps(effective_key(staff))
            added = add_half_sharps(score, share[id(item)], rng, altered) if id(item) in share else 0
            src = work / f'{sid}.musicxml'
            ET.ElementTree(score).write(src, encoding='utf-8', xml_declaration=True)
            jobs.append({'in': str(src.resolve()), 'out': [str((work / f'{sid}.png').resolve()),
                                                          str((out / split / f'{sid}.musicxml').resolve())]})
            rows.append({'id': sid, 'split': split, 'role': role, 'page': page, 'book_staff': staff['staff'],
                         'measures': len(staff['measures']), 'synthetic_half_sharps': added})

    job_file = work / 'job.json'; job_file.write_text(json.dumps(jobs, indent=1))
    env = {**os.environ, 'QT_QPA_PLATFORM': 'offscreen'}
    subprocess.run(['mscore', '-r', str(args.dpi), '-j', str(job_file)], env=env, check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1800)

    # 4. Labels = MuseScore's export; crop images; record counts.
    failed = [r['id'] for r in rows if not list(work.glob(f'{r["id"]}-*.png'))
              or not (out / r['split'] / f'{r["id"]}.musicxml').is_file()]
    if failed:
        print('MuseScore could not draw (left out):', failed)
    rows = [r for r in rows if r['id'] not in failed]
    for row in rows:
        label = out / row['split'] / f'{row["id"]}.musicxml'
        pngs = sorted(work.glob(f'{row["id"]}-*.png'))
        row['render_pages'] = len(pngs)
        row['staves_drawn'], row['height_px'] = crop_staff(pngs[0], out / row['split'] / f'{row["id"]}.png')
        row.update(visible_signs(ET.parse(label).getroot()))
        row['tiny_check'] = ''
    # The 3-5 staff learning check: train staves that show both new signs between them.
    train = [r for r in rows if r['split'] == 'train']
    for r in ([r for r in train if r['half_flat'] and r['half_sharp']][:1] + [r for r in train if r['half_flat'] and not r['half_sharp']][:2]
              + [r for r in train if r['half_sharp'] and not r['half_flat']][:2]):
        r['tiny_check'] = 'yes'

    fields = ['id', 'split', 'role', 'tiny_check', 'page', 'book_staff', 'measures', 'notes', 'half_flat', 'half_sharp',
              'synthetic_half_sharps', 'ordinary', 'staves_drawn', 'render_pages', 'height_px']
    with (out / 'staffs.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    (out / 'splits.json').write_text(json.dumps({
        'rule': 'split by book page before cropping; pages within one page of a validation/test page excluded from training',
        'seed': args.seed,
        'pages': {s: sorted(p for p, v in split_of.items() if v == s) for s in ('train', 'validation', 'test')},
        'excluded_neighbours': sorted(blocked)}, indent=1))
    for s in ('train', 'validation', 'test'):
        r = [x for x in rows if x['split'] == s]
        print(f"{s:10} {len(r):2} staves  half-flats {sum(x['half_flat'] for x in r):3}  half-sharps {sum(x['half_sharp'] for x in r):3}"
              f"  ordinary signs {sum(x['ordinary'] for x in r):3}  pages {len({x['page'] for x in r})}")
    bad = [r['id'] for r in rows if r['staves_drawn'] != 1 or r['render_pages'] != 1]
    if bad:
        print('WARNING: drawn on more than one line/page:', bad)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
