#!/usr/bin/env python3
"""Score saved OMR predictions against a dataset_builder.py dataset.

Compares musical content, not XML text or pixels. Each reference score group (all pages of one
piece under one condition) is compared with the model's page predictions joined in page order.

Scope of this version
  Monophonic pitched notes of the first part, in written order. Repeats are not expanded.
  Rests, grace notes, extra chord tones, notes in secondary voices and additional parts are
  excluded from scoring and counted in the parse flags of every result. Tied notes are merged
  into one note with the summed duration.

Pitch identity
  (step, octave, alter). The alter is normalised: within 0.1 of a whole number it is that number;
  between -0.75 and -0.25 it is -0.5 (half-flat; MuseScore writes the book's flat-with-a-bar sign
  as -0.44); between 0.25 and 0.75 it is +0.5 (half-sharp). Other values are kept, rounded to two
  decimals, and flagged as unusual. The raw alter and the printed accidental symbol are kept
  separately in details.json.

Alignment
  Levenshtein edit distance with unit costs: match 0 (pitch and duration equal), substitution 1,
  deletion 1, insertion 1. Among alignments of equal cost, the one with fewest substitutions
  between different note letters/octaves is chosen (so a mis-accidentalled note is paired with
  its own note rather than a neighbour); remaining ties are resolved in the backtrace by
  preferring, from the end of both sequences: substitution/match, then deletion, then insertion.

Formats
  MusicXML (.musicxml, .xml). Other formats (**kern, ABC) are reported as an unsupported_format
  failure; they need their own parser producing the same note representation.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import sys
import xml.etree.ElementTree as ET

import numpy as np

EVALUATOR_VERSION = '1.0.0'
SUPPORTED_SUFFIXES = ('.musicxml', '.xml')

# ---------- note events ----------

@dataclass(frozen=True)
class Note:
    step: str
    octave: int
    alter: Fraction          # normalised effective alteration, compared
    duration: Fraction       # quarter-note lengths
    alter_raw: float = 0.    # as written in the file
    accidental: str | None = None  # printed accidental symbol, if the file names one
    measure: str | None = None
    page: int | None = None
    position: int = 0        # 1-based index in the scored note sequence

    @property
    def pitch(self) -> tuple[str, int, Fraction]:
        return self.step, self.octave, self.alter

    @property
    def microtonal(self) -> bool:
        return self.alter.denominator != 1

    def to_json(self) -> dict:
        return {'step': self.step, 'octave': self.octave, 'alter': float(self.alter), 'duration': str(self.duration),
                'alter_raw': self.alter_raw, 'accidental': self.accidental, 'measure': self.measure,
                'page': self.page, 'position': self.position}

class InvalidMusicXML(ValueError):
    pass

def normalise_alter(raw: float) -> tuple[Fraction, bool]:
    """Returns (alter used for comparison, whether the value is unusual)."""
    if abs(raw - round(raw)) <= .1:
        return Fraction(round(raw)), False
    if -.75 < raw < -.25:
        return Fraction(-1, 2), False
    if .25 < raw < .75:
        return Fraction(1, 2), False
    return Fraction(round(raw, 2)).limit_denominator(100), True

def local(element) -> str:
    return element.tag.split('}')[-1]

def child(element, name):
    return next((c for c in element if local(c) == name), None)

def parse_musicxml(source: Path | str | bytes, page: int | None = None) -> tuple[list[Note], Counter]:
    """Note events of the first part's main voice, and counts of everything not scored."""
    flags = Counter()
    try:
        root = ET.fromstring(source) if isinstance(source, bytes) else ET.parse(source).getroot()
    except (ET.ParseError, OSError) as exc:
        raise InvalidMusicXML(f'unreadable XML: {exc}') from None
    if local(root) not in ('score-partwise', 'score-timewise'):
        raise InvalidMusicXML(f'not MusicXML (root element <{local(root)}>)')
    if local(root) == 'score-timewise':
        raise InvalidMusicXML('score-timewise MusicXML is not supported')
    parts = [e for e in root if local(e) == 'part']
    if not parts:
        return [], flags
    flags['additional_parts_excluded'] = len(parts) - 1
    measures = [m for m in parts[0] if local(m) == 'measure']
    voices = Counter((child(n, 'voice').text if child(n, 'voice') is not None else '1')
                     for m in measures for n in m if local(n) == 'note' and child(n, 'pitch') is not None)
    main_voice = voices.most_common(1)[0][0] if voices else '1'
    notes: list[Note] = []
    divisions = 1
    for measure in measures:
        for element in measure:
            if local(element) == 'attributes' and child(element, 'divisions') is not None:
                divisions = int(float(child(element, 'divisions').text))
            if local(element) != 'note':
                continue
            if child(element, 'grace') is not None:
                flags['grace_notes_excluded'] += 1; continue
            if child(element, 'rest') is not None:
                flags['rests_excluded'] += 1; continue
            pitch = child(element, 'pitch')
            if pitch is None:
                flags['unpitched_notes_excluded'] += 1; continue
            voice = child(element, 'voice').text if child(element, 'voice') is not None else '1'
            if voice != main_voice:
                flags['other_voice_notes_excluded'] += 1; continue
            if child(element, 'chord') is not None:
                flags['chord_notes_excluded'] += 1; continue
            duration = child(element, 'duration')
            if duration is None:
                flags['notes_without_duration_excluded'] += 1; continue
            alter_element = child(pitch, 'alter')
            raw = float(alter_element.text) if alter_element is not None else 0.
            alter, unusual = normalise_alter(raw)
            flags['unusual_alter_values'] += unusual
            symbol = child(element, 'accidental')
            note = Note(child(pitch, 'step').text.strip(), int(child(pitch, 'octave').text), alter,
                        Fraction(int(float(duration.text)), divisions), raw,
                        symbol.text.strip() if symbol is not None and symbol.text else None,
                        measure.get('number'), page)
            ties = {t.get('type') for t in element if local(t) == 'tie'}
            if 'stop' in ties and notes and notes[-1].pitch == note.pitch:
                last = notes[-1]
                notes[-1] = Note(last.step, last.octave, last.alter, last.duration + note.duration, last.alter_raw,
                                 last.accidental, last.measure, last.page)
                flags['tied_notes_merged'] += 1
            else:
                notes.append(note)
    return notes, +flags

def parse_file(path: Path, page: int | None = None) -> tuple[list[Note], Counter]:
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise InvalidMusicXML(f'unsupported_format: {path.suffix} (only MusicXML is implemented)')
    return parse_musicxml(path, page)

def numbered(notes: list[Note]) -> list[Note]:
    return [Note(n.step, n.octave, n.alter, n.duration, n.alter_raw, n.accidental, n.measure, n.page, i)
            for i, n in enumerate(notes, 1)]

# ---------- alignment and counting ----------

def align(ref: list[Note], pred: list[Note]) -> list[tuple[int | None, int | None]]:
    """Minimum-edit-distance alignment as (reference index, prediction index) pairs; None = absent side."""
    n, m = len(ref), len(pred)
    if not n or not m:
        return [(i, None) for i in range(n)] + [(None, j) for j in range(m)]
    # Cost = edits * W + substitutions between different letters/octaves (tie-break), W > any tie-break sum.
    w = n + m + 1
    def codes(key):
        table = {}
        return (np.array([table.setdefault(key(x), len(table)) for x in ref]),
                np.array([table.setdefault(key(x), len(table)) for x in pred]))
    (rn, pn), (rl, pl) = codes(lambda x: (x.pitch, x.duration)), codes(lambda x: (x.step, x.octave))
    exact = rn[:, None] == pn[None, :]
    letter = rl[:, None] != pl[None, :]
    sub = np.where(exact, 0, w + letter.astype(np.int64))
    cost = np.zeros((n + 1, m + 1), np.int64)
    cost[0] = np.arange(m + 1) * w; cost[:, 0] = np.arange(n + 1) * w
    steps = np.arange(m + 1) * w
    for i in range(1, n + 1):
        row = np.empty(m + 1, np.int64)
        row[0] = cost[i - 1, 0] + w
        row[1:] = np.minimum(cost[i - 1, :-1] + sub[i - 1], cost[i - 1, 1:] + w)
        cost[i] = np.minimum.accumulate(row - steps) + steps  # insertions along the row
    pairs, i, j = [], n, m
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + sub[i - 1, j - 1]:
            pairs.append((i - 1, j - 1)); i, j = i - 1, j - 1
        elif i and cost[i, j] == cost[i - 1, j] + w:
            pairs.append((i - 1, None)); i -= 1
        else:
            pairs.append((None, j - 1)); j -= 1
    return pairs[::-1]

COUNT_FIELDS = ('N', 'M', 'C', 'S', 'D', 'I', 'pitch_mismatches', 'duration_mismatches',
                'both_pitch_and_duration_mismatches', 'alteration_mismatches',
                'microtonal_reference_notes', 'microtonal_pitch_correct', 'microtonal_duration_correct',
                'microtonal_complete_correct', 'microtonal_substitutions', 'microtonal_deletions')

def ratio(part: int, whole: int) -> float | None:
    return part / whole if whole else None

def metrics(c: dict) -> dict:
    return {'complete_note_recall': ratio(c['C'], c['N']), 'complete_note_precision': ratio(c['C'], c['M']),
            'NER': ratio(c['S'] + c['D'] + c['I'], c['N'])}

def compare(ref: list[Note], pred: list[Note]) -> dict:
    """Counts, metrics, errors and full alignment for one reference/prediction pair."""
    ref, pred = numbered(ref), numbered(pred)
    c = Counter({k: 0 for k in COUNT_FIELDS}); c['N'], c['M'] = len(ref), len(pred)
    read_as = Counter(); alignment = []; errors = []
    for i, j in align(ref, pred):
        r = ref[i] if i is not None else None; p = pred[j] if j is not None else None
        entry = {'reference_position': r.position if r else None, 'prediction_position': p.position if p else None,
                 'reference': r.to_json() if r else None, 'prediction': p.to_json() if p else None}
        if r and p:
            pitch_error = r.pitch != p.pitch; duration_error = r.duration != p.duration
            alteration_error = r.alter != p.alter
            entry.update(operation='substitution' if pitch_error or duration_error else 'match',
                         pitch_error=pitch_error, duration_error=duration_error, alteration_error=alteration_error)
            c['C' if entry['operation'] == 'match' else 'S'] += 1
            c['pitch_mismatches'] += pitch_error; c['duration_mismatches'] += duration_error
            c['both_pitch_and_duration_mismatches'] += pitch_error and duration_error
            c['alteration_mismatches'] += alteration_error
            if r.microtonal:
                c['microtonal_pitch_correct'] += not pitch_error
                c['microtonal_duration_correct'] += not duration_error
                c['microtonal_complete_correct'] += not (pitch_error or duration_error)
                c['microtonal_substitutions'] += pitch_error or duration_error
                read_as[f'alter {float(p.alter):g}' if (p.step, p.octave) == (r.step, r.octave) else 'other note'] += 1
        elif r:
            entry.update(operation='deletion'); c['D'] += 1
            if r.microtonal:
                c['microtonal_deletions'] += 1; read_as['missing'] += 1
        else:
            entry.update(operation='insertion'); c['I'] += 1
        c['microtonal_reference_notes'] += bool(r and r.microtonal)
        alignment.append(entry)
        if entry['operation'] != 'match':
            errors.append(entry)
    assert c['N'] == c['C'] + c['S'] + c['D'] and c['M'] == c['C'] + c['S'] + c['I']
    return {'counts': dict(c), 'metrics': metrics(c), 'microtonal_read_as': dict(read_as),
            'errors': errors, 'alignment': alignment}

# ---------- batch evaluation over a dataset ----------

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def page_log(predictions: Path) -> dict[str, dict]:
    """run_homr.py's per-page status, to explain missing predictions."""
    log = predictions.parent / f'{predictions.name}_runs' / 'summary.csv'
    if not log.is_file():
        return {}
    with log.open(encoding='utf-8') as f:
        return {row['page']: row for row in csv.DictReader(f)}

def evaluate_group(group: dict, dataset: Path, predictions: Path, log: dict, model_id: str, run_id: str) -> dict:
    variant, score = group['variant'], group['score_id']
    reference_path = dataset / group['reference']
    page_paths = [predictions / variant / score / f"page_{p['page']:03d}.musicxml" for p in group['pages']]
    row = {'run_id': run_id, 'model_id': model_id, 'example_id': f'{score}/{variant}', 'source_score_id': score,
           'condition': group.get('condition', variant), 'severity': group.get('severity', ''), 'variant': variant,
           'reference_path': str(reference_path), 'prediction_path': ';'.join(str(p) for p in page_paths),
           'pages': len(page_paths), 'status': 'ok', 'failure_reason': ''}
    detail = {'example_id': row['example_id'], 'condition': row['condition'], 'severity': row['severity']}
    try:
        ref, ref_flags = parse_file(reference_path)
    except InvalidMusicXML as exc:
        row.update(status='reference_invalid', failure_reason=str(exc))
        return {'row': row, 'detail': {**detail, 'status': row['status'], 'failure_reason': row['failure_reason']}}
    pred, pred_flags, problems = [], Counter(), []
    for number, path in enumerate(page_paths, 1):
        if not path.is_file():
            entry = log.get(f'{variant}/{score}/page_{number:03d}')
            problems.append(f'page {number}: no prediction' + (f" (run status: {entry['status']})" if entry else ''))
            continue
        try:
            notes, flags = parse_file(path, number)
        except InvalidMusicXML as exc:
            problems.append(f'page {number}: {exc}'); continue
        pred += notes; pred_flags.update(flags)
    if problems:
        usable = len(page_paths) - len(problems)
        row['status'] = 'prediction_partial' if usable else (
            'prediction_unreadable' if any('no prediction' not in p for p in problems) else 'prediction_missing')
        row['failure_reason'] = '; '.join(problems)
    result = compare(ref, pred)
    row.update(result['counts']); row.update(result['metrics'])
    row['microtonal_read_as'] = json.dumps(result['microtonal_read_as'], sort_keys=True)
    row['reference_flags'] = json.dumps(dict(ref_flags), sort_keys=True)
    row['prediction_flags'] = json.dumps(dict(pred_flags), sort_keys=True)
    detail.update(status=row['status'], failure_reason=row['failure_reason'], counts=result['counts'],
                  metrics=result['metrics'], microtonal_read_as=result['microtonal_read_as'],
                  reference_flags=dict(ref_flags), prediction_flags=dict(pred_flags),
                  errors=result['errors'], alignment=result['alignment'])
    return {'row': row, 'detail': detail}

def summarise(rows: list[dict]) -> list[dict]:
    """Summed counts per model, condition and severity: end-to-end and successful-only."""
    out = []
    keys = sorted({(r['model_id'], r['condition'], r['severity']) for r in rows},
                  key=lambda k: (k[0], k[1] != 'clean', k[1], k[2]))
    for model, condition, severity in keys:
        group = [r for r in rows if (r['model_id'], r['condition'], r['severity']) == (model, condition, severity)]
        valid = [r for r in group if r['status'] != 'reference_invalid']
        ok = [r for r in valid if r['status'] == 'ok']
        for scope, members in (('end_to_end', valid), ('successful_only', ok)):
            c = {k: sum(int(r[k]) for r in members) for k in COUNT_FIELDS}
            read_as = Counter()
            for r in members:
                read_as.update(json.loads(r['microtonal_read_as']))
            out.append({'model_id': model, 'condition': condition, 'severity': severity, 'scope': scope,
                        'attempted': len(group), 'successful': len(ok), 'failed': len(valid) - len(ok),
                        'reference_invalid': len(group) - len(valid), 'evaluated': len(members),
                        'coverage': ratio(len(members), len(valid)), **c, **metrics(c),
                        'microtonal_pitch_correct_ratio': ratio(c['microtonal_pitch_correct'], c['microtonal_reference_notes']),
                        'microtonal_read_as': json.dumps(dict(read_as), sort_keys=True)})
    return out

def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval='')
        writer.writeheader()
        writer.writerows({k: ('' if v is None else v) for k, v in r.items()} for r in rows)

def software() -> dict:
    out = {'python': platform.python_version(), 'platform': platform.platform()}
    for package in ('numpy', 'homr', 'onnxruntime-gpu', 'onnxruntime', 'music21', 'Pillow'):
        try:
            out[package] = version(package)
        except PackageNotFoundError:
            pass
    return out

def model_identity(model_id: str) -> dict:
    info = {'model_id': model_id}
    if model_id.startswith('homr'):
        try:
            import homr
            folder = Path(homr.__file__).parent
            info['homr_version'] = version('homr')
            info['checkpoints'] = sorted(p.name for p in folder.rglob('*.onnx'))
        except (ImportError, PackageNotFoundError):
            info['homr_version'] = 'not importable in this environment'
    return info

POLICIES = {
    'scope': 'monophonic pitched notes of the first part, main voice, written order; repeats not expanded',
    'excluded_and_flagged': 'rests, grace notes, extra chord tones, secondary voices, additional parts, '
                            'unpitched notes, notes without duration',
    'ties': 'tied notes of equal pitch merged into one note with summed duration',
    'alter_normalisation': 'within 0.1 of an integer -> integer; (-0.75,-0.25) -> -0.5; (0.25,0.75) -> +0.5; '
                           'else rounded to 2 decimals and flagged unusual. MuseScore writes the book half-flat '
                           '(slash-flat) as -0.44, which becomes -0.5',
    'match': 'step, octave, normalised alter and exact duration (quarter-note fractions) all equal',
    'alignment': 'Levenshtein, unit costs (substitution, deletion, insertion = 1, match = 0); equal-cost '
                 'alignments: fewest substitutions between different letters/octaves, then backtrace '
                 'preference substitution/match > deletion > insertion',
    'pages': 'page predictions joined in page order and compared with the complete-score reference',
    'failures': 'missing or unreadable page predictions contribute no notes (end-to-end: their reference notes '
                'are deletions); successful_only summaries use groups with every page predicted and readable',
    'denominators': 'complete_note_recall = C/N; complete_note_precision = C/M; NER = (S+D+I)/N; '
                    'microtonal_pitch_correct_ratio = microtonal_pitch_correct/microtonal_reference_notes; '
                    'null when the denominator is 0',
}

def run(dataset: Path, predictions: Path, output: Path, model_id: str, run_id: str,
        variants: list[str] | None, with_alignment: bool = True) -> dict:
    manifest = dataset / 'manifest.jsonl'
    groups = [json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines() if line.strip()]
    if variants:
        groups = [g for g in groups if g['variant'] in variants]
    log = page_log(predictions)
    evaluated = [evaluate_group(g, dataset, predictions, log, model_id, run_id) for g in groups]
    rows = [e['row'] for e in evaluated]
    folder = output / run_id; folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / 'results.csv', rows)
    summary = summarise(rows)
    write_csv(folder / 'summary.csv', summary)
    details = [e['detail'] if with_alignment else {k: v for k, v in e['detail'].items() if k != 'alignment'}
               for e in evaluated]
    (folder / 'details.json').write_text(json.dumps(details, ensure_ascii=False), encoding='utf-8')
    dataset_settings = dataset / 'dataset.json'
    metadata = {'run_id': run_id, 'timestamp_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                'evaluator_version': EVALUATOR_VERSION, 'model': model_identity(model_id),
                'dataset': {'path': str(dataset.resolve()), 'manifest_sha256': sha256(manifest),
                            'settings': json.loads(dataset_settings.read_text()) if dataset_settings.is_file() else None},
                'predictions': str(predictions.resolve()), 'variants': variants or 'all',
                'groups_evaluated': len(rows), 'with_alignment': with_alignment,
                'policies': POLICIES, 'software': software()}
    (folder / 'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return {'folder': folder, 'rows': rows, 'summary': summary}

def pct(value) -> str:
    return '-' if value in (None, '') else f'{100 * float(value):.1f}%'

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, default=Path('dataset_arabic'))
    parser.add_argument('--predictions', type=Path, default=Path('predictions_arabic/homr'),
                        help='<variant>/<score_id>/page_NNN.musicxml, as written by run_homr.py --manifest')
    parser.add_argument('--output', type=Path, default=Path('evaluation'))
    parser.add_argument('--model-id', default='homr')
    parser.add_argument('--run-id', default=None, help='Default: <model-id>_<UTC timestamp>')
    parser.add_argument('--variants', nargs='+', help='Only these variants (e.g. clean blur_mild)')
    parser.add_argument('--no-alignment', action='store_true', help='Leave full alignments out of details.json')
    args = parser.parse_args(argv)
    run_id = args.run_id or f"{args.model_id}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    if not (args.dataset / 'manifest.jsonl').is_file():
        print(f'ERROR: {args.dataset / "manifest.jsonl"} not found', file=sys.stderr); return 2
    result = run(args.dataset, args.predictions, args.output, args.model_id, run_id, args.variants,
                 not args.no_alignment)
    shown = [r for r in result['summary'] if r['scope'] == 'end_to_end']
    print(f"{'condition':<14}{'severity':<10}{'groups ok/all':>14}{'recall':>9}{'precision':>11}{'NER':>8}"
          f"{'half-flats':>11}{'pitch ok':>10}")
    for r in shown:
        print(f"{r['condition']:<14}{r['severity']:<10}{str(r['successful']) + '/' + str(r['attempted']):>14}"
              f"{pct(r['complete_note_recall']):>9}{pct(r['complete_note_precision']):>11}{pct(r['NER']):>8}"
              f"{r['microtonal_reference_notes']:>11}{pct(r['microtonal_pitch_correct_ratio']):>10}")
    print('End-to-end scores (failed groups count their missing notes as deletions). '
          'successful_only rows are in summary.csv.')
    print(f"Reports: {result['folder']}")
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
