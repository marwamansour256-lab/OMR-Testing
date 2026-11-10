#!/usr/bin/env python3
"""Split two-page book spreads into single pages at the book fold."""
from __future__ import annotations
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

PROFILE_WIDTH = 1000
SEARCH = (.38, .62)       # the fold is searched for in this part of the width
MIN_SHADOW_DEPTH = 15     # weaker than this, the shadow cue is not trusted
MIN_BLANK_WIDTH = 20      # profile columns of blank margin needed for the fallback

def fold_position(image: Image.Image) -> tuple[float, str, float]:
    """Return (x as a fraction of width, method, strength).

    The fold is a vertical shadow running the full page height, so its column
    stays dark even in its brighter pixels (85th percentile). A column of
    stacked clefs beside the fold is dark in many rows but still has bright
    paper between staves. When that cue is weak, the column darkest in the
    median row is tried. Some folds are bright instead of dark: then use the
    middle of the blank margin between the two pages.
    """
    gray = image.convert('L')
    gray = gray.resize((PROFILE_WIDTH, max(1, round(gray.height * PROFILE_WIDTH / gray.width))))
    pixels = np.asarray(gray, dtype=np.float32)
    height = pixels.shape[0]
    pixels = pixels[int(height * .05):int(height * .95)]
    lo, hi = int(PROFILE_WIDTH * SEARCH[0]), int(PROFILE_WIDTH * SEARCH[1])

    pad = 25
    for method, profile in (('shadow_p85', np.percentile(pixels, 85, axis=0)),
                            ('shadow_median', np.median(pixels, axis=0))):
        baseline = np.array([np.median(profile[max(0, x - pad):x + pad + 1]) for x in range(PROFILE_WIDTH)])
        depth = baseline - profile
        x = lo + int(np.argmax(depth[lo:hi]))
        if depth[x] >= MIN_SHADOW_DEPTH:
            return x / PROFILE_WIDTH, method, float(depth[x])

    ink = np.convolve((pixels < 110).mean(0), np.ones(15) / 15, 'same')[lo:hi] < .002
    best, start = (0, 0), None
    for i, blank in enumerate([*ink, False]):
        if blank and start is None:
            start = i
        elif not blank and start is not None:
            best = max(best, (i - start, start)); start = None
    width, start = best
    if width >= MIN_BLANK_WIDTH:
        return (lo + start + width / 2) / PROFILE_WIDTH, 'blank_margin', float(width)
    return .5, 'center_guess', 0.

def split_one(job: tuple[Path, Path]) -> dict:
    source, out_dir = job
    with Image.open(source) as image:
        image.load()
        fraction, method, strength = fold_position(image)
        x = round(fraction * image.width)
        dpi = image.info.get('dpi')
        row = {'source': source.name, 'width': image.width, 'height': image.height, 'fold_x': x,
               'fold_fraction': round(fraction, 4), 'method': method, 'strength': round(strength, 1),
               'needs_review': not method.startswith('shadow')}
        for side, box in (('L', (0, 0, x, image.height)), ('R', (x, 0, image.width, image.height))):
            path = out_dir / f'{source.stem}_{side}.png'
            temporary = path.with_name(path.name + '.tmp')
            image.crop(box).save(temporary, format='PNG', **({'dpi': dpi} if dpi else {}))
            temporary.replace(path)
            row[f'page_{side}'] = path.name
    return row

def contact_sheet(rows: list[dict], in_dir: Path, path: Path, cols: int = 6, tile: int = 300) -> None:
    """One thumbnail per spread with the cut drawn in red, for a quick visual check."""
    tile_h = round(tile * .78)
    sheet = Image.new('RGB', (cols * tile, ((len(rows) + cols - 1) // cols) * (tile_h + 16)), 'white')
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(rows):
        with Image.open(in_dir / row['source']) as image:
            image.draft('RGB', (tile * 2, tile_h * 2))
            thumb = image.convert('RGB'); thumb.thumbnail((tile - 6, tile_h))
        x0, y0 = (index % cols) * tile, (index // cols) * (tile_h + 16)
        sheet.paste(thumb, (x0 + 3, y0 + 14))
        cut = x0 + 3 + round(row['fold_fraction'] * thumb.width)
        draw.line((cut, y0 + 14, cut, y0 + 14 + thumb.height), fill='red', width=2)
        label = row['source'].rsplit('-', 1)[-1] + ('  CHECK' if row['needs_review'] else '')
        draw.text((x0 + 4, y0 + 1), label, fill='red' if row['needs_review'] else 'black')
    sheet.save(path, quality=85)

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('raw_scans'))
    parser.add_argument('--output', type=Path, default=Path('pages'))
    parser.add_argument('--pattern', default='*.png',
                        help='Which scans to split. The JPGs in raw_scans duplicate the PNGs, so only PNGs by default.')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    sources = sorted(args.input.glob(args.pattern))
    if not sources:
        print(f'ERROR: no files matching {args.pattern} in {args.input}', file=sys.stderr); return 2
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(split_one, [(s, args.output) for s in sources]):
            rows.append(row)
            print(f"{'CHECK' if row['needs_review'] else 'OK   '} {row['source']}: fold at {row['fold_fraction']:.3f} ({row['method']})", flush=True)
    with (args.output / 'split_log.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    contact_sheet(rows, args.input, args.output / 'split_preview.jpg')
    review = [r['source'] for r in rows if r['needs_review']]
    print(f'{len(rows)} spreads -> {2 * len(rows)} pages in {args.output}/; {len(review)} to check: {review}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
