#!/usr/bin/env python3
"""Turn staff_dataset labels (MusicXML) into homr's training format: one .tokens file per staff image,
plus train.txt / validation.txt / test.txt / tiny_check.txt index files ("image,tokens" per line).

Uses the modified homr in homr_source/ (half-flat "hb" and half-sharp "h#" tokens), not the homr
installed in .venv. Follows homr's own conventions (as in its Lieder converter): natural signs are
stripped, and a note's lift is its sounding accidental, so a half-flat inherited from earlier in the
measure is also "hb". Any symbol homr's vocabulary cannot hold stops the conversion instead of
being dropped.
"""
from __future__ import annotations
import argparse
import csv
from collections import Counter
from pathlib import Path
import sys

HOMR_SOURCE = Path(__file__).resolve().parent / 'homr_source'
sys.path.insert(0, str(HOMR_SOURCE))

import homr  # noqa: E402
from homr.circle_of_fifths import strip_naturals  # noqa: E402
from homr.transformer.vocabulary import Vocabulary  # noqa: E402
from training.omr_datasets.music_xml_parser import music_xml_file_to_tokens  # noqa: E402
from training.transformer.training_vocabulary import check_token_lines, token_lines_to_str  # noqa: E402

def staff_tokens(label: Path) -> list:
    voices = music_xml_file_to_tokens(str(label))
    if len(voices) != 1:
        raise ValueError(f'{label}: expected one part, found {len(voices)}')
    symbols = [symbol for measure in voices[0] for symbol in measure]
    symbols = strip_naturals(symbols)
    check_token_lines(symbols)  # raises on anything outside the vocabulary
    return symbols

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, default=Path('staff_dataset'))
    args = parser.parse_args(argv)
    if Path(homr.__file__).resolve().parents[1] != HOMR_SOURCE:
        raise SystemExit(f'ERROR: using homr from {homr.__file__}, not the modified copy in {HOMR_SOURCE}')
    if 'hb' not in Vocabulary().lift or 'h#' not in Vocabulary().lift:
        raise SystemExit('ERROR: the vocabulary has no half-flat/half-sharp tokens')
    root = args.dataset.resolve()
    rows = list(csv.DictReader((root / 'staffs.csv').open(encoding='utf-8')))
    index = {s: [] for s in ('train', 'validation', 'test', 'tiny_check')}
    lifts = {s: Counter() for s in index}
    for row in rows:
        folder = root / row['split']
        symbols = staff_tokens(folder / f"{row['id']}.musicxml")
        tokens = folder / f"{row['id']}.tokens"
        tokens.write_text(token_lines_to_str(symbols), encoding='utf-8')
        line = f"{folder / (row['id'] + '.png')},{tokens}\n"
        targets = [row['split']] + (['tiny_check'] if row['tiny_check'] else [])
        for s in targets:
            index[s].append(line)
            lifts[s].update(sym.lift for sym in symbols if sym.lift in ('hb', 'h#', 'b', '#', 'bb', '##'))
    for s, lines in index.items():
        (root / f'{s}.txt').write_text(''.join(lines), encoding='utf-8')
        c = lifts[s]
        print(f"{s:10} {len(lines):2} staves -> notes labelled: half-flat hb {c['hb']:3}  half-sharp h# {c['h#']:3}"
              f"  flat b {c['b']:3}  sharp # {c['#']:3}")
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
