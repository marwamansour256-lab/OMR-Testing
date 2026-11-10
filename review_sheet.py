#!/usr/bin/env python3
"""Review sheet for a hand transcription: each staff of the real scan with MuseScore's drawing of the
transcribed staff underneath, so differences can be spotted by eye."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageOps

import transcription as tr

def staff_images(scan: Path, geometry: Path) -> list[Image.Image]:
    """The scanned page cut into its staves, using homr's staff detection for that page."""
    page = ImageOps.grayscale(Image.open(scan)); data = json.loads(geometry.read_text())
    scale = page.width / data['shape'][1]; out = []
    for staff in data['staffs']:
        xs = [p[0] for p in staff['grid']]; ys = [y for p in staff['grid'] for y in p[1:]]; u = staff['unit']
        box = (max(0, (min(xs) - 4 * u) * scale), max(0, (min(ys) - 4.5 * u) * scale),
               min(page.width, (max(xs) + u) * scale), min(page.height, (max(ys) + 4 * u) * scale))
        out.append(page.crop(tuple(int(v) for v in box)))
    return out

def render_staves(piece: dict, musescore: str) -> list[Image.Image]:
    """MuseScore drawing of each transcribed staff, rendered on its own."""
    staves, current = [], []
    for measure in piece['measures']:
        if measure['new_system'] and current:
            staves.append(current); current = []
        current.append(measure)
    staves.append(current)
    images, key, time = [], None, None
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen')
    with tempfile.TemporaryDirectory() as tmp:
        for i, measures in enumerate(staves):
            first = dict(measures[0], key=measures[0]['key'] if measures[0]['key'] is not None else key,
                         time=measures[0]['time'] or time, new_system=False)
            for m in measures:
                key = m['key'] if m['key'] is not None else key; time = m['time'] or time
            xml = Path(tmp) / f'staff{i}.musicxml'
            xml.write_bytes(tr.to_musicxml({'title': '', 'measures': [first] + measures[1:]}))
            png = Path(tmp) / f'staff{i}.png'
            subprocess.run([musescore, '-r', '150', '-o', str(png), str(xml)], env=env, capture_output=True, check=True)
            drawing = ImageOps.grayscale(Image.open(Path(tmp) / f'staff{i}-1.png').convert('RGB'))
            box = ImageOps.invert(drawing).getbbox()
            images.append(drawing.crop(box) if box else drawing)
    return images

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('transcription', type=Path)
    parser.add_argument('scan', type=Path, help='The scanned page image')
    parser.add_argument('--geometry', type=Path, help="homr's staff detection for the page (restore_arabic_accidentals.py "
                        'caches it in homr_runs/geometry/). Default: found by the scan file name')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--musescore', default=str(Path.home() / '.local/bin/mscore'))
    args = parser.parse_args(argv)
    piece = tr.parse(args.transcription.read_text(encoding='utf-8'))
    drawn = render_staves(piece, args.musescore)
    geometry = args.geometry or Path('homr_runs/geometry') / f'{args.scan.stem}.json'
    scanned = staff_images(args.scan, geometry)
    width = 1800; blocks = []
    for i, (scan, draw) in enumerate(zip(scanned, drawn), 1):
        scan = scan.resize((width, round(width * scan.height / scan.width)))
        draw = draw.resize((min(width, round(draw.width * 1.0)), round(min(width, draw.width) * draw.height / draw.width)))
        block = Image.new('L', (width, scan.height + draw.height + 70), 255); d = ImageDraw.Draw(block)
        d.text((10, 5), f'Staff {i}: scan (top) / transcription drawn by MuseScore (bottom)', fill=0)
        block.paste(scan, (0, 25)); block.paste(draw, (0, scan.height + 45))
        d.line((0, block.height - 3, width, block.height - 3), fill=0, width=3)
        blocks.append(block)
    sheet = Image.new('L', (width, sum(b.height for b in blocks)), 255); y = 0
    for b in blocks:
        sheet.paste(b, (0, y)); y += b.height
    output = args.output or args.transcription.with_name(args.transcription.stem + '_review.jpg')
    sheet.save(output, quality=88)
    print(f'{output}: {len(blocks)} staves')
    if len(scanned) != len(drawn):
        print(f'  WARNING: {len(scanned)} staves found on the scan, {len(drawn)} in the transcription')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
