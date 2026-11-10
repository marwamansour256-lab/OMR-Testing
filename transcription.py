#!/usr/bin/env python3
"""Turn a hand transcription (plain text) into MusicXML.

Format, one item per line ('#' at the start of a line or after a space starts a comment):
  title  Sama'i Hijazkar Kurdi (continued)
  key    -4                     traditional key, fifths
  key    B:-0.5 E:-0.5          or explicit steps; -0.5 = half-flat (drawn as the book's flat-with-a-bar)
  time   7/8
  m      F5:e Eb5:e Db5:e  C5:s Db5:s ...    one measure
  m:|    ...                    measure ending with a repeat sign;  |:m  starting one
  staff                          the book's line break (kept so the drawing follows the page)

A note is <step><accidental><octave>:<duration>, with '~' at the end to tie it to the next note. The accidental is the note's real pitch, whatever
the key: b flat, # sharp, n or nothing natural, d half-flat (-0.5), bb, ##. Durations: w h q e s t
(whole .. 32nd), '.' per dot, '3' for a triplet member. 'r:<duration>' is a rest.
"""
from __future__ import annotations
import argparse
from fractions import Fraction
from pathlib import Path
import re
import xml.etree.ElementTree as ET

DIVISIONS = 24
BASE = {'w': Fraction(4), 'h': Fraction(2), 'q': Fraction(1), 'e': Fraction(1, 2), 's': Fraction(1, 4), 't': Fraction(1, 8)}
TYPE = {'w': 'whole', 'h': 'half', 'q': 'quarter', 'e': 'eighth', 's': '16th', 't': '32nd'}
ALTER = {'': 0, 'n': 0, 'b': -1, '#': 1, 'd': -.5, 'bb': -2, '##': 2}
# MuseScore draws the book's half-flat (flat with a bar) from these values; see restore_arabic_accidentals.py
HALF_FLAT_WRITTEN, HALF_FLAT_SYMBOL = -0.44, 'slash-flat'
NOTE = re.compile(r'^(?P<step>[A-G])(?P<acc>bb|##|b|#|n|d)?(?P<octave>\d)$')

def duration(code: str) -> tuple[Fraction, str, int, bool]:
    m = re.fullmatch(r'([whqest])(\.*)(3?)', code)
    if not m:
        raise ValueError(f'bad duration {code!r}')
    base, dots, triplet = BASE[m[1]], len(m[2]), bool(m[3])
    value = base * (2 - Fraction(1, 2 ** dots))
    return (value * Fraction(2, 3) if triplet else value), TYPE[m[1]], dots, triplet

def parse(text: str) -> dict:
    piece = {'title': '', 'measures': []}
    key, time, new_system = None, None, False
    for number, raw in enumerate(text.splitlines(), 1):
        line = re.sub(r'(^|\s)#.*', '', raw).strip()  # comments; '#' inside a note (F#4) is a sharp
        if not line:
            continue
        word, _, rest = line.partition(' ')
        try:
            if word == 'title':
                piece['title'] = rest.strip()
            elif word == 'key':
                key = int(rest) if re.fullmatch(r'\s*-?\d+\s*', rest) else [
                    (s, float(a)) for s, a in (item.split(':') for item in rest.split())]
            elif word == 'time':
                time = tuple(int(x) for x in rest.split('/'))
            elif word == 'staff':
                new_system = True
            elif word in ('m', 'm:|', '|:m', '|:m:|'):
                notes = []
                for token in rest.split():
                    pitch, _, code = token.partition(':')
                    tie = code.endswith('~')
                    value, kind, dots, triplet = duration(code.rstrip('~'))
                    if pitch == 'r':
                        notes.append({'rest': True, 'duration': value, 'type': kind, 'dots': dots, 'triplet': triplet})
                        continue
                    m = NOTE.match(pitch)
                    if not m:
                        raise ValueError(f'bad note {pitch!r}')
                    notes.append({'rest': False, 'step': m['step'], 'octave': int(m['octave']),
                                  'alter': ALTER[m['acc'] or ''], 'duration': value, 'type': kind,
                                  'dots': dots, 'triplet': triplet, 'tie': tie})
                piece['measures'].append({'notes': notes, 'key': key, 'time': time, 'new_system': new_system,
                                          'repeat_start': word.startswith('|:'), 'repeat_end': word.endswith(':|')})
                key = time = None; new_system = False
            else:
                raise ValueError(f'unknown line type {word!r}')
        except ValueError as exc:
            raise ValueError(f'line {number}: {exc}') from None
    return piece

def to_musicxml(piece: dict) -> bytes:
    root = ET.Element('score-partwise', version='4.0')
    if piece['title']:
        ET.SubElement(ET.SubElement(root, 'work'), 'work-title').text = piece['title']
    part_list = ET.SubElement(root, 'part-list')
    ET.SubElement(ET.SubElement(part_list, 'score-part', id='P1'), 'part-name').text = 'Voice'
    part = ET.SubElement(root, 'part', id='P1')
    tied = False  # the previous note was tied to this one
    for index, measure in enumerate(piece['measures'], 1):
        m = ET.SubElement(part, 'measure', number=str(index))
        if measure['new_system'] and index > 1:
            ET.SubElement(m, 'print', {'new-system': 'yes'})
        if measure['repeat_start']:
            ET.SubElement(ET.SubElement(m, 'barline', location='left'), 'repeat', direction='forward')
        if index == 1 or measure['key'] is not None or measure['time']:
            attributes = ET.SubElement(m, 'attributes')
            if index == 1:
                ET.SubElement(attributes, 'divisions').text = str(DIVISIONS)
            key = measure['key']
            if key is not None:
                k = ET.SubElement(attributes, 'key')
                if isinstance(key, int):
                    ET.SubElement(k, 'fifths').text = str(key)
                else:
                    for step, alter in key:
                        half = -1 < alter < 0
                        ET.SubElement(k, 'key-step').text = step
                        ET.SubElement(k, 'key-alter').text = f'{HALF_FLAT_WRITTEN if half else alter:g}'
                        ET.SubElement(k, 'key-accidental').text = HALF_FLAT_SYMBOL if half else {-1: 'flat', 1: 'sharp'}[int(alter)]
            if measure['time']:
                t = ET.SubElement(attributes, 'time')
                ET.SubElement(t, 'beats').text = str(measure['time'][0])
                ET.SubElement(t, 'beat-type').text = str(measure['time'][1])
            if index == 1:
                clef = ET.SubElement(attributes, 'clef')
                ET.SubElement(clef, 'sign').text = 'G'; ET.SubElement(clef, 'line').text = '2'
        for n in measure['notes']:
            note = ET.SubElement(m, 'note')
            if n['rest']:
                ET.SubElement(note, 'rest')
            else:
                pitch = ET.SubElement(note, 'pitch')
                ET.SubElement(pitch, 'step').text = n['step']
                if n['alter']:
                    ET.SubElement(pitch, 'alter').text = f"{HALF_FLAT_WRITTEN if n['alter'] == -.5 else n['alter']:g}"
                ET.SubElement(pitch, 'octave').text = str(n['octave'])
            units = n['duration'] * DIVISIONS
            if units.denominator != 1:
                raise ValueError(f"duration {n['duration']} not representable with {DIVISIONS} divisions")
            ET.SubElement(note, 'duration').text = str(units.numerator)
            ties = [t for t, on in (('stop', tied and not n['rest']), ('start', n.get('tie'))) if on]
            for t in ties:
                ET.SubElement(note, 'tie', type=t)
            ET.SubElement(note, 'voice').text = '1'
            ET.SubElement(note, 'type').text = n['type']
            for _ in range(n['dots']):
                ET.SubElement(note, 'dot')
            if n['triplet']:
                tm = ET.SubElement(note, 'time-modification')
                ET.SubElement(tm, 'actual-notes').text = '3'; ET.SubElement(tm, 'normal-notes').text = '2'
            if ties:
                notations = ET.SubElement(note, 'notations')
                for t in ties:
                    ET.SubElement(notations, 'tied', type=t)
            tied = bool(n.get('tie'))
        if measure['repeat_end']:
            ET.SubElement(ET.SubElement(m, 'barline', location='right'), 'repeat', direction='backward')
    ET.indent(root)
    return ET.tostring(root, encoding='utf-8', xml_declaration=True)

def measure_lengths(piece: dict) -> list[tuple[int, Fraction, Fraction | None]]:
    """(measure number, notated length, length the time signature asks for) for every measure."""
    out, time = [], None
    for index, m in enumerate(piece['measures'], 1):
        time = m['time'] or time
        out.append((index, sum((n['duration'] for n in m['notes']), Fraction(0)),
                    Fraction(4 * time[0], time[1]) if time else None))
    return out

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('transcription', type=Path)
    parser.add_argument('--output', type=Path, help='Default: the transcription path with .musicxml')
    args = parser.parse_args(argv)
    piece = parse(args.transcription.read_text(encoding='utf-8'))
    output = args.output or args.transcription.with_suffix('.musicxml')
    output.write_bytes(to_musicxml(piece))
    notes = sum(not n['rest'] for m in piece['measures'] for n in m['notes'])
    odd = [(i, got, want) for i, got, want in measure_lengths(piece) if want is not None and got != want]
    print(f'{output}: {len(piece["measures"])} measures, {notes} notes')
    for i, got, want in odd:
        print(f'  measure {i}: {got} quarters, time signature asks for {want} (pickup or split measure?)')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
