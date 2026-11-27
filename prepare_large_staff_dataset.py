#!/usr/bin/env python3
"""Render clean, single-system examples from a completed dataset_builder output.

Writes an explicit exception report: multi-staff systems, reflow, unsupported tokens,
and rendering failures are not valid training examples. Does not make data splits.
"""
import argparse
import csv
import json
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from staff_dataset import crop_staff, staff_score, visible_signs
from staff_tokens import staff_tokens
from training.transformer.training_vocabulary import token_lines_to_str
from restore_arabic_accidentals import child, local


def systems_with_context(path):
    root = ET.parse(path).getroot()
    part = next(root.iter('part'))
    groups = [[]]
    for measure in part.findall('measure'):
        printed = child(measure, 'print')
        if printed is not None and (printed.get('new-system') == 'yes' or printed.get('new-page') == 'yes') and groups[-1]:
            groups.append([])
        groups[-1].append(measure)
    state = {'divisions': None, 'key': None, 'time': None, 'clef': None}
    for measures in groups:
        start = dict(state)
        for measure in measures:
            for attributes in (a for a in measure if local(a) == 'attributes'):
                for name in state:
                    element = child(attributes, name)
                    if element is not None:
                        state[name] = element
        yield {'measures': measures, 'context': start}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=Path('dataset_arabic/half_sharp_rendered'))
    p.add_argument('--output', type=Path, default=Path('staff_dataset_arabic_large'))
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for name in ('inputs', 'images', 'labels', 'tokens', 'render'):
        (out / name).mkdir()
    entries = [json.loads(line) for line in (args.dataset / 'manifest.jsonl').open()]
    entries = [x for x in entries if x['variant'] == 'clean']
    jobs, rows = [], []
    for entry in entries:
        for i, system in enumerate(systems_with_context(args.dataset / entry['reference']), 1):
            sid = f"{entry['score_id']}_system_{i:03d}"
            row = {'id': sid, 'score_id': entry['score_id'], 'system': i, 'status': 'pending', 'reason': ''}
            rows.append(row)
            if any(e.text and e.text.strip() != '1' for m in system['measures'] for e in m.iter('staff')) or any(
                    True for m in system['measures'] for _ in m.iter('staves')):
                row.update(status='excluded', reason='multi-staff system requires separation')
                continue
            src = out / 'inputs' / f'{sid}.musicxml'
            ET.ElementTree(staff_score(system)).write(src, encoding='utf-8', xml_declaration=True)
            jobs.append({'in': str(src), 'out': [str(out / 'render' / f'{sid}.png'),
                                                  str(out / 'labels' / f'{sid}.musicxml')]})
    jobfile = out / 'jobs.json'; jobfile.write_text(json.dumps(jobs))
    result = subprocess.run(['mscore', '-r', '300', '-j', str(jobfile)],
                            env={**os.environ, 'QT_QPA_PLATFORM': 'offscreen'},
                            stdout=subprocess.DEVNULL, stderr=(out / 'renderer.log').open('w'))
    for row in rows:
        if row['status'] != 'pending':
            continue
        sid = row['id']; label = out / 'labels' / f'{sid}.musicxml'
        pages = sorted((out / 'render').glob(f'{sid}-*.png'))
        if not label.is_file() or len(pages) != 1:
            row.update(status='excluded', reason=f'missing output or {len(pages)} rendered pages')
            continue
        try:
            count, _ = crop_staff(pages[0], out / 'images' / f'{sid}.png')
            if count != 1:
                raise ValueError(f'rendered {count} staff lines')
            before = sum(1 for n in ET.parse(out / 'inputs' / f'{sid}.musicxml').iter('note') if n.find('pitch') is not None)
            after = sum(1 for n in ET.parse(label).iter('note') if n.find('pitch') is not None)
            if before != after:
                raise ValueError(f'note count changed on rendering: {before} -> {after}')
            row.update(visible_signs(ET.parse(label).getroot()))
            symbols = staff_tokens(label)
            xml_notes = [n for n in ET.parse(label).iter('note') if n.find('pitch') is not None and n.find('grace') is None]
            token_notes = [s for s in symbols if s.rhythm.startswith('note')]
            for token, lower, upper in [('hb', -1, 0), ('h#', 0, 1)]:
                expected = sum(1 for n in xml_notes if n.findtext('pitch/alter') is not None and
                               lower < float(n.findtext('pitch/alter')) < upper)
                actual = sum(s.lift == token for s in token_notes)
                if actual != expected:
                    raise ValueError(f'{token} note count differs: XML {expected}, tokens {actual}')
            (out / 'tokens' / f'{sid}.tokens').write_text(token_lines_to_str(symbols), encoding='utf-8')
            row['status'] = 'ready'
        except Exception as exc:
            row.update(status='excluded', reason=f'{type(exc).__name__}: {exc}')
    fields = ['id', 'score_id', 'system', 'status', 'reason', 'notes', 'half_flat', 'half_sharp', 'ordinary']
    with (out / 'staffs.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)
    ready = [r for r in rows if r['status'] == 'ready']
    (out / 'all_ready.txt').write_text(''.join(f"{out}/images/{r['id']}.png,{out}/tokens/{r['id']}.tokens\n" for r in ready))
    report = {'source_scores': len(entries), 'systems': len(rows), 'ready': len(ready),
              'excluded': len(rows) - len(ready), 'renderer_exit_code': result.returncode,
              'scope': 'clean systems only; not split; source scores retain unreviewed pseudo-labels'}
    (out / 'summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return int(result.returncode != 0)


if __name__ == '__main__':
    raise SystemExit(main())
