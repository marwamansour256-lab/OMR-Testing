#!/usr/bin/env python3
"""Put the book's Arabic half-flats back into homr's MusicXML.

homr can only output #, ##, natural, b and bb, so it reads every half-flat as a flat.
This script finds the accidentals on each scanned page, classifies them with shape
prototypes reviewed by eye (arabic_accidental_prototypes.npz), and corrects the notes:

  key signature half-flat  -> every note of that step on the staff, unless a written
                              flat overrides it within the measure
  half-flat before a note  -> that note and later notes of the same pitch in the measure

Half-flats are written as alter -0.44 with the slash-flat symbol: that is how MuseScore
stores the flat-with-a-bar sign printed in the book, so it draws it like the book.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

HALF_FLAT = -0.44
HALF_FLAT_SYMBOL = 'slash-flat'
STEPS = 'CDEFGAB'
FLAT_ORDER = 'BEADGCF'
TREBLE_BOTTOM_LINE = 4 * 7 + STEPS.index('E')  # E4: staff position 0 under a G clef
CANVAS_W, CANVAS_H = 24, 48                    # symbol canvas = 2 x 4 staff spaces

# ---------- homr geometry ----------

def extract_geometry(page: str, out_dir: str) -> str:
    """Staff lines, noteheads and image as homr sees them (same detection that produced the XML)."""
    from homr.main import ProcessingConfig, detect_staffs_in_image, load_and_preprocess_predictions, predict_symbols
    out = Path(out_dir) / f'{Path(page).stem}.json'
    if out.exists():
        return out.stem
    config = ProcessingConfig(False, False, False, False, -1, True, True, False)
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        predictions, debug = load_and_preprocess_predictions(page, False, False, True)
        symbols = predict_symbols(debug, predictions)
        multi_staffs, _, _, _ = detect_staffs_in_image(page, config)
    staffs = [s for multi in multi_staffs for s in multi.staffs]
    gray = predictions.preprocessed
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(str(out.with_suffix('.png')), gray)
    out.write_text(json.dumps({
        'shape': list(gray.shape),
        'staffs': [{'grid': [[float(p.x)] + [float(y) for y in p.y] for p in s.grid],
                    'unit': float(s.average_unit_size)} for s in staffs],
        'noteheads': [[float(n.center[0]), float(n.center[1])] for n in symbols.noteheads]}))
    return out.stem

def line_ys(staff: dict, x: float) -> list[float]:
    grid = np.array(staff['grid'])
    return [float(np.interp(x, grid[:, 0], grid[:, i])) for i in range(1, 6)]

def staff_position(staff: dict, x: float, y: float) -> float:
    """Half staff spaces above the bottom line."""
    ys = line_ys(staff, x)
    return 2 * (ys[4] - y) / ((ys[4] - ys[0]) / 4)

def staff_of(staffs: list[dict], x: float, y: float) -> int | None:
    best = None
    for index, staff in enumerate(staffs):
        grid = np.array(staff['grid']); unit = staff['unit']
        if not grid[0, 0] - 3 * unit <= x <= grid[-1, 0] + unit:
            continue
        ys = line_ys(staff, x)
        if ys[0] - 4 * unit <= y <= ys[4] + 4 * unit and (best is None or abs(y - ys[2]) < best[1]):
            best = (index, abs(y - ys[2]))
    return None if best is None else best[0]

def remove_staff_lines(ink: np.ndarray, staff: dict) -> None:
    """Erase staff-line pixels except where a symbol crosses the line."""
    grid = np.array(staff['grid']); thickness = max(1, int(round(staff['unit'] * .12)))
    for x in range(max(0, int(grid[0, 0])), min(ink.shape[1], int(grid[-1, 0]) + 1)):
        for y in line_ys(staff, x):
            y0, y1 = int(round(y)) - thickness - 1, int(round(y)) + thickness + 1
            if 1 <= y0 and y1 < ink.shape[0] - 1 and not (ink[y0 - 1, x] and ink[y1 + 1, x]):
                ink[y0:y1 + 1, x] = 0

# ---------- accidental detection ----------

def classify(canvas: np.ndarray, prototypes) -> str:
    x = cv2.GaussianBlur(canvas, (5, 5), 0).ravel()
    label = prototypes['stage1_labels'][((prototypes['stage1'] - x) ** 2).sum(1).argmin()]
    if label != 'flat_family':
        return str(label)
    upper = cv2.GaussianBlur(canvas, (3, 3), 0)[:28].ravel()
    return str(prototypes['stage2_labels'][((prototypes['stage2'] - upper) ** 2).sum(1).argmin()])

def find_accidentals(geometry: dict, gray: np.ndarray, prototypes) -> list[dict]:
    ink = (gray < 150).astype(np.uint8)
    for staff in geometry['staffs']:
        remove_staff_lines(ink, staff)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    heads = np.array(geometry['noteheads']) if geometry['noteheads'] else np.zeros((0, 2))
    first_note = [np.inf] * len(geometry['staffs'])
    for h in heads:
        si = staff_of(geometry['staffs'], h[0], h[1])
        if si is not None:
            first_note[si] = min(first_note[si], h[0])
    found = []
    for i in range(1, count):
        bx, by, bw, bh, area = stats[i]
        si = staff_of(geometry['staffs'], bx + bw / 2, by + bh / 2)
        if si is None:
            continue
        staff = geometry['staffs'][si]; unit = staff['unit']
        if not (1.3 * unit <= bh <= 3.8 * unit and .35 * unit <= bw <= 1.7 * unit and area > .4 * unit * unit):
            continue
        near = heads[(heads[:, 0] > bx + bw * .5) & (heads[:, 0] - (bx + bw) < 3 * unit)
                     & (np.abs(heads[:, 1] - (by + bh * .65)) < 1.6 * unit)] if len(heads) else heads
        head = near[np.argmin(near[:, 0])] if len(near) else None
        in_key_area = bx < np.array(staff['grid'])[0, 0] + 8 * unit
        if head is None and not in_key_area:
            continue
        mask = (labels[by:by + bh, bx:bx + bw] == i).astype(np.uint8) * 255
        scale = CANVAS_W / (2 * unit)
        mask = cv2.resize(mask, (min(max(1, round(bw * scale)), CANVAS_W), min(max(1, round(bh * scale)), CANVAS_H)),
                          interpolation=cv2.INTER_AREA)
        canvas = np.zeros((CANVAS_H, CANVAS_W), np.float32)
        oy, ox = (CANVAS_H - mask.shape[0]) // 2, (CANVAS_W - mask.shape[1]) // 2
        canvas[oy:oy + mask.shape[0], ox:ox + mask.shape[1]] = mask / 255
        kind = classify(canvas, prototypes)
        if kind not in ('flat', 'half_flat', 'sharp', 'natural'):
            continue
        # The line or space an accidental alters: for a flat, 1.8 half-spaces above the glyph's bottom
        # (median over 260 flats printed tight against their note in the book);
        # for a sharp or natural, its centre.
        marks = staff_position(staff, bx + bw / 2, by + bh) + 1.8 if 'flat' in kind else \
            staff_position(staff, bx + bw / 2, by + bh / 2)
        found.append({'kind': kind, 'staff': si, 'box': [int(bx), int(by), int(bw), int(bh)],
                      'position': int(round(marks)), 'exact_position': float(marks), 'in_key_area': bool(in_key_area and bx < first_note[si]),
                      'head': None if head is None else [float(head[0]), float(head[1])],
                      'head_position': None if head is None else staff_position(staff, head[0], head[1]),
                      'unit': unit})
    return found

def assign_key_symbols(accidentals: list[dict]) -> None:
    """Mark each symbol as key signature or as the accidental of the note after it.

    Everything between the clef and the first note is key signature: the book sometimes engraves
    the key tight against the first note, so a key symbol cannot be told apart from an accidental
    of that note (an accidental there would be missed, never invented). Elsewhere a symbol is a
    note's accidental if it sits tight against the note (less than a staff space away) at its pitch.
    """
    for a in accidentals:
        x, _, w, h = a['box']; unit = a['unit']
        attached = (a['head'] is not None and abs(a['position'] - a['head_position']) <= 1
                    and a['head'][0] - .6 * unit - (x + w) < .8 * unit)
        a['key'] = a['in_key_area']
        # Flats are at most about 3.2 spaces tall; taller "flats" are repeat barlines with dots.
        a['note'] = not a['key'] and attached and not ('flat' in a['kind'] and h > 3.5 * unit)

# ---------- MusicXML ----------

def local(element) -> str:
    return element.tag.split('}')[-1]

def child(element, name):
    return next((c for c in element if local(c) == name), None)

def split_staves(root) -> list[list]:
    """homr starts every staff after the first with <print new-system="yes">."""
    part = next(e for e in root.iter() if local(e) == 'part')
    staves = [[]]
    for measure in (m for m in part if local(m) == 'measure'):
        printed = child(measure, 'print')
        if printed is not None and printed.get('new-system') == 'yes' and staves[-1]:
            staves.append([])
        staves[-1].append(measure)
    return staves

def pitched_notes(measures: list) -> list[tuple]:
    """(measure, note, step, octave) in reading order, skipping rests and grace notes."""
    out = []
    for measure in measures:
        for note in (n for n in measure if local(n) == 'note'):
            pitch = child(note, 'pitch')
            if pitch is None or child(note, 'grace') is not None:
                continue
            out.append((measure, note, child(pitch, 'step').text, int(child(pitch, 'octave').text)))
    return out

def staff_clefs(staves: list[list]) -> list[str]:
    clef, result = 'G2', []
    for measures in staves:
        first = None
        for measure in measures:
            for attributes in (a for a in measure if local(a) == 'attributes'):
                c = child(attributes, 'clef')
                if c is not None:
                    clef = child(c, 'sign').text + child(c, 'line').text
                    first = first or clef
        result.append(first or clef)
    return result

def staff_fifths(staves: list[list]) -> list[int]:
    """The key (as homr read it) in force at the start of each staff."""
    fifths, result = 0, []
    for measures in staves:
        first = None
        for measure in measures:
            for attributes in (a for a in measure if local(a) == 'attributes'):
                key = child(attributes, 'key')
                if key is not None and child(key, 'fifths') is not None:
                    fifths = int(child(key, 'fifths').text)
                    first = fifths if first is None else first
        result.append(fifths if first is None else first)
    return result

def align(head_pitches: list[int], note_pitches: list[int]) -> dict[int, int]:
    """Needleman-Wunsch between noteheads (by x) and XML notes; returns head index -> note index."""
    n, m = len(head_pitches), len(note_pitches)
    score = np.zeros((n + 1, m + 1)); score[:, 0] = -np.arange(n + 1); score[0, :] = -np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diff = abs(head_pitches[i - 1] - note_pitches[j - 1])
            match = 2 if diff == 0 else (0 if diff == 1 else -1)
            score[i, j] = max(score[i - 1, j - 1] + match, score[i - 1, j] - 1, score[i, j - 1] - 1)
    pairs, i, j = {}, n, m
    while i and j:
        diff = abs(head_pitches[i - 1] - note_pitches[j - 1])
        match = 2 if diff == 0 else (0 if diff == 1 else -1)
        if score[i, j] == score[i - 1, j - 1] + match:
            if diff <= 1:
                pairs[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif score[i, j] == score[i - 1, j] - 1:
            i -= 1
        else:
            j -= 1
    return pairs

def set_alter(note, value: float) -> None:
    pitch = child(note, 'pitch'); alter = child(pitch, 'alter')
    if alter is None:
        alter = ET.Element('alter'); pitch.insert(1, alter)
    alter.text = f'{value:g}'

def set_accidental(note, symbol: str | None) -> None:
    """The sign MuseScore draws before the note; None = no sign (pitch comes from the key or earlier in the measure)."""
    old = child(note, 'accidental')
    if old is not None:
        note.remove(old)
    if symbol:
        acc = ET.Element('accidental'); acc.text = symbol
        # MusicXML order: <accidental> follows <type> and <dot>, before <time-modification> and <stem>
        after = [i for i, c in enumerate(note) if local(c) in ('type', 'dot')]
        note.insert(after[-1] + 1 if after else len(note), acc)

def rewrite_keys(measures: list, half_steps: set[str]) -> int:
    """Turn <fifths> keys into explicit keys whose half-flat steps use the book's symbol."""
    changed = 0
    for measure in measures:
        for attributes in (a for a in measure if local(a) == 'attributes'):
            key = child(attributes, 'key')
            if key is None or child(key, 'fifths') is None:
                continue
            fifths = int(child(key, 'fifths').text)
            steps = list(FLAT_ORDER[:-fifths]) if fifths < 0 else []
            steps += [s for s in FLAT_ORDER if s in half_steps and s not in steps]
            if fifths > 0 or not any(s in half_steps for s in steps):
                continue
            for c in list(key):
                key.remove(c)
            for step in steps:
                half = step in half_steps
                for name, text in (('key-step', step), ('key-alter', f'{HALF_FLAT if half else -1:g}'),
                                   ('key-accidental', HALF_FLAT_SYMBOL if half else 'flat')):
                    ET.SubElement(key, name).text = text
            changed += 1
    return changed

def restore_page(xml_path: Path, geometry: dict, accidentals: list[dict]) -> tuple[bytes, dict]:
    tree = ET.parse(xml_path); root = tree.getroot()
    staves = split_staves(root); clefs = staff_clefs(staves)
    report = {'staves_xml': len(staves), 'staves_image': len(geometry['staffs']), 'key_half_flat_staves': 0,
              'inline_half_flats_found': 0, 'inline_half_flats_matched': 0, 'notes_changed': 0, 'staff_mismatch': ''}

    fifths = staff_fifths(staves)
    matched = len(staves) == len(geometry['staffs'])
    if not matched:
        # homr dropped staves it could not read, so XML staves cannot be matched to image staves.
        # Key signatures still apply page-wide; half-flats before single notes are left out.
        report['staff_mismatch'] = 'yes'
    page_fifths = max(set(fifths), key=fifths.count) if fifths else 0
    image_fifths = [fifths[si] if matched else page_fifths for si in range(len(geometry['staffs']))]
    assign_key_symbols(accidentals)
    height, width = geometry['shape'][:2]

    # Which key-signature steps are half-flats. Each key symbol is snapped to the nearest step of
    # the key homr read. Key symbols touching the clef or time signature are often missed, so each
    # step is decided by votes over all staves with the same homr key: a half-flat if seen as one
    # at least as often as it is seen as a plain flat.
    votes = {}  # homr key -> step -> [half-flat votes, flat votes]
    key_symbols = {}  # (homr key, step) -> boxes of half-flat key symbols, for the audit
    for a in accidentals:
        if not a['key'] or a['kind'] not in ('flat', 'half_flat'):
            continue
        key = image_fifths[a['staff']]
        candidates = FLAT_ORDER[:-key] if key < 0 else FLAT_ORDER
        pitch = TREBLE_BOTTOM_LINE + a['exact_position']
        distance = {s: min(abs(pitch - (o * 7 + STEPS.index(s))) for o in (4, 5)) for s in candidates}
        # Measured positions scatter by about half a step; between two near candidates the one
        # earlier in the key order (B before E before A) is the one the key prints first.
        step = next(s for s in candidates if distance[s] <= min(distance.values()) + .75)
        a['step'] = step
        votes.setdefault(key, {}).setdefault(step, [0, 0])[a['kind'] == 'flat'] += 1
        if a['kind'] == 'half_flat':
            key_symbols.setdefault((key, step), []).append(a)
    half_steps = {key: {s for s, (half, flat) in steps.items() if half and half >= flat} for key, steps in votes.items()}
    # A staff whose homr key was never seen with a key symbol (homr misread it) takes the page's key.
    staff_key = [fifths[i] if matched and fifths[i] in votes else page_fifths for i in range(len(staves))]
    key_steps = [set(half_steps.get(staff_key[i], set())) if c == 'G2' else set() for i, c in enumerate(clefs)]

    def where(a):
        x, y, w, h = a['box']
        return f'staff {a["staff"] + 1}, x={x}-{x + w}, y={y}-{y + h} px ({100 * x / width:.1f}% across, {100 * y / height:.1f}% down)'

    audit = []
    for si, measures in enumerate(staves):
        if clefs[si] != 'G2':
            continue
        notes = pitched_notes(measures)
        written = {}  # note index -> symbol printed before it
        inline = [] if report['staff_mismatch'] else [a for a in accidentals if a['staff'] == si and a['note']]
        if inline:
            staff = geometry['staffs'][si]
            heads = sorted((h for h in geometry['noteheads'] if staff_of(geometry['staffs'], h[0], h[1]) == si),
                           key=lambda h: h[0])
            head_pitches = [TREBLE_BOTTOM_LINE + int(round(staff_position(staff, h[0], h[1]))) for h in heads]
            pairs = align(head_pitches, [o * 7 + STEPS.index(s) for _, _, s, o in notes])
        for a in inline:
            report['inline_half_flats_found'] += a['kind'] == 'half_flat'
            hi = next((k for k, h in enumerate(heads) if abs(h[0] - a['head'][0]) < 1 and abs(h[1] - a['head'][1]) < 1), None)
            # The aligned XML note must have the pitch the symbol stands on.
            if hi is not None and hi in pairs and abs(head_pitches[hi] - (notes[pairs[hi]][3] * 7 + STEPS.index(notes[pairs[hi]][2]))) == 0:
                written[pairs[hi]] = a
                report['inline_half_flats_matched'] += a['kind'] == 'half_flat'
        # Walk the staff measure by measure: a printed accidental lasts until the barline, for later
        # notes of the same pitch that homr read the same way as the note it was printed before.
        state = {}; current = None
        for index, (measure, note, step, octave) in enumerate(notes):
            if measure is not current:
                state, current = {}, measure
            pitch = child(note, 'pitch'); alter = child(pitch, 'alter')
            value = float(alter.text) if alter is not None else 0.
            if index in written:
                state[(step, octave)] = (written[index], value)
            printed, homr_value = state.get((step, octave), (None, None))
            reason = None
            if printed is not None:
                if printed['kind'] == 'half_flat' and value == homr_value:
                    reason = ('half-flat printed before this note' if index in written
                              else 'half-flat printed earlier in the measure') + f' at {where(printed)}'
            elif step in key_steps[si] and value == -1:
                seen = [a for a in key_symbols.get((staff_key[si], step), []) if a['staff'] == si]
                reason = f'key signature {step} half-flat ' + (f'at {where(seen[0])}' if seen else
                         f'(symbol not isolated on this staff; seen on staves '
                         f'{sorted({a["staff"] + 1 for a in key_symbols.get((staff_key[si], step), [])})})')
            if reason:
                set_alter(note, HALF_FLAT); report['notes_changed'] += 1
                # printed right before this note -> draw the slashed flat; carried over from
                # earlier in the measure or from the key signature -> draw no sign
                set_accidental(note, HALF_FLAT_SYMBOL if index in written else None)
                audit.append({'staff': si + 1, 'measure': measure.get('number'), 'note': f'{step}{octave}',
                              'homr_alter': f'{value:g}', 'new_alter': f'{HALF_FLAT:g}', 'reason': reason})
        if key_steps[si]:
            report['key_half_flat_staves'] += 1
            rewrite_keys(measures, key_steps[si])
    report['key_half_flat_steps'] = ' '.join(''.join(sorted(s)) or '-' for s in key_steps)
    return ET.tostring(root, encoding='utf-8', xml_declaration=True), report, audit

def review_image(gray: np.ndarray, accidentals: list[dict], path: Path) -> None:
    """Page with detected accidentals: red = half-flat, blue = flat, green = natural, orange = sharp."""
    colors = {'half_flat': (0, 0, 255), 'flat': (255, 0, 0), 'natural': (0, 160, 0), 'sharp': (0, 140, 255)}
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for a in accidentals:
        x, y, w, h = a['box']
        cv2.rectangle(image, (x - 2, y - 2), (x + w + 2, y + h + 2), colors[a['kind']], 3 if a['kind'] == 'half_flat' else 1)
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 85])

def process(job: tuple[str, str, str, str]) -> dict:
    page, xml, geometry_dir, out_dir = job
    stem = Path(page).stem; geometry_dir, out_dir = Path(geometry_dir), Path(out_dir)
    prototypes = np.load(Path(__file__).with_name('arabic_accidental_prototypes.npz'))
    geometry = json.loads((geometry_dir / f'{stem}.json').read_text())
    gray = cv2.imread(str(geometry_dir / f'{stem}.png'), cv2.IMREAD_GRAYSCALE)
    accidentals = find_accidentals(geometry, gray, prototypes)
    data, report, audit = restore_page(Path(xml), geometry, accidentals)
    (out_dir / Path(xml).name).write_bytes(data)
    if audit:
        with (out_dir / 'audit' / f'{stem}.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(audit[0])); writer.writeheader(); writer.writerows(audit)
    review_image(gray, accidentals, out_dir / 'review' / f'{stem}.jpg')
    counts = {k: sum(a['kind'] == k for a in accidentals) for k in ('half_flat', 'flat', 'natural', 'sharp')}
    return {'page': stem, **{f'detected_{k}': v for k, v in counts.items()}, **report}

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pages', type=Path, default=Path('pages'))
    parser.add_argument('--xml', type=Path, default=Path('input_xml'), help="homr's MusicXML for each page")
    parser.add_argument('--output', type=Path, default=Path('input_xml_arabic'))
    parser.add_argument('--geometry', type=Path, default=Path('homr_runs/geometry'), help='Cache of homr detections')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args(argv)
    xmls = sorted(args.xml.glob('*.musicxml'))
    jobs = [(str(args.pages / f'{x.stem}.png'), str(x)) for x in xmls if (args.pages / f'{x.stem}.png').is_file()]
    if not jobs:
        print('ERROR: no page/XML pairs found', file=sys.stderr); return 2
    args.geometry.mkdir(parents=True, exist_ok=True); (args.output / 'review').mkdir(parents=True, exist_ok=True); (args.output / 'audit').mkdir(exist_ok=True)
    print(f'Detecting staves and noteheads on {len(jobs)} pages (cached after the first run)...', flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(extract_geometry, [p for p, _ in jobs], [str(args.geometry)] * len(jobs)))
    with ProcessPoolExecutor(args.workers * 2) as pool:
        rows = list(pool.map(process, [(p, x, str(args.geometry), str(args.output)) for p, x in jobs]))
    with (args.output / 'report.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    total = lambda k: sum(int(r[k]) for r in rows)
    print(f"{len(rows)} pages: {total('notes_changed')} notes set to half-flat; "
          f"{total('key_half_flat_staves')} staves with half-flat key signatures; "
          f"{total('inline_half_flats_matched')}/{total('inline_half_flats_found')} inline half-flats matched to notes; "
          f"{sum(bool(r['staff_mismatch']) for r in rows)} pages with key signatures only (homr dropped staves). "
          f"Report: {args.output / 'report.csv'}")
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
