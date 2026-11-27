#!/usr/bin/env python3
"""Exclude staff examples whose microtonal note counts disagree with their XML."""
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from staff_tokens import HOMR_SOURCE  # sets the modified homr checkout on sys.path
from training.transformer.training_vocabulary import read_tokens


def main():
    out = Path('staff_dataset_arabic_large').resolve()
    with (out / 'staffs.csv').open(newline='') as f:
        reader = csv.DictReader(f); fields = reader.fieldnames; rows = list(reader)
    for row in rows:
        if row['status'] != 'ready':
            continue
        label = out / 'labels' / (row['id'] + '.musicxml')
        notes = [n for n in ET.parse(label).iter('note') if n.find('pitch') is not None and n.find('grace') is None]
        tokens = [s for s in read_tokens(out / 'tokens' / (row['id'] + '.tokens')) if s.rhythm.startswith('note')]
        for symbol, lo, hi in [('hb', -1, 0), ('h#', 0, 1)]:
            expected = sum(1 for n in notes if n.findtext('pitch/alter') is not None and lo < float(n.findtext('pitch/alter')) < hi)
            actual = sum(s.lift == symbol for s in tokens)
            if expected != actual:
                row.update(status='excluded', reason=f'{symbol} note count differs: XML {expected}, tokens {actual}')
                break
    with (out / 'staffs.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    ready = [r for r in rows if r['status'] == 'ready']
    (out / 'all_ready.txt').write_text(''.join(f"{out}/images/{r['id']}.png,{out}/tokens/{r['id']}.tokens\n" for r in ready))
    report = json.loads((out / 'summary.json').read_text())
    report.update(ready=len(ready), excluded=len(rows) - len(ready), microtonal_note_count_audited=True)
    (out / 'summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
