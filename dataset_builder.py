#!/usr/bin/env python3
"""Build reproducible score-image / MusicXML pairs. No OMR model is bundled."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from importlib.metadata import version

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

TOOL_VERSION = '1.1.0'

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)

def stable_seed(seed: int, score_id: str, page: int, condition: str, severity: str) -> int:
    text = f'{seed}|{score_id}|{page}|{condition}|{severity}'
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big')

def musicxml_bytes(path: Path) -> bytes:
    """Read XML or the root MusicXML document from an MXL without extracting paths."""
    if path.suffix.lower() == '.mxl':
        with zipfile.ZipFile(path) as archive:
            container = ET.fromstring(archive.read('META-INF/container.xml'))
            rootfile = next((e for e in container.iter() if e.tag.split('}')[-1] == 'rootfile'), None)
            if rootfile is None:
                raise ValueError('MXL has no rootfile')
            data = archive.read(rootfile.attrib['full-path'])
    else:
        data = path.read_bytes()
    root = ET.fromstring(data)
    if root.tag.split('}')[-1] not in ('score-partwise', 'score-timewise'):
        raise ValueError('This XML is not MusicXML (image metadata XML is not accepted)')
    return data

def clean_musicxml(data: bytes) -> tuple[bytes, list[str]]:
    """Remove notes that make MuseScore refuse the whole file. Returns the input unchanged if none.

    OMR output can contain notes with neither pitch nor rest, rests inside chords,
    and notes chorded onto a rest. These have no valid musical reading.
    """
    root = ET.fromstring(data)
    local = lambda e: e.tag.split('}')[-1]
    changes = []
    for part in (e for e in root.iter() if local(e) == 'part'):
        for measure in (e for e in part if local(e) == 'measure'):
            where = f"part {part.get('id')} measure {measure.get('number')}"
            head_is_rest = None  # the note a following <chord/> note attaches to
            for element in list(measure):
                if local(element) in ('backup', 'forward'):
                    head_is_rest = None
                if local(element) != 'note':
                    continue
                children = {local(c) for c in element}
                if not children & {'pitch', 'rest', 'unpitched'}:
                    measure.remove(element); changes.append(f'{where}: removed note without pitch or rest'); continue
                if 'chord' in children:
                    if 'rest' in children:
                        measure.remove(element); changes.append(f'{where}: removed rest inside a chord'); continue
                    if head_is_rest is not False:
                        measure.remove(element); changes.append(f'{where}: removed note chorded onto a rest'); continue
                else:
                    head_is_rest = 'rest' in children
    if not changes:
        return data, []
    return ET.tostring(root, encoding='utf-8', xml_declaration=True), changes

def events(path: Path) -> list:
    """Pitch spelling, microtonal alter, onset and duration, in written score order.

    Ties are merged. Repeats are not unfolded. Layout and XML formatting are ignored.
    This checks importer preservation, not the correctness of a rendered glyph.
    """
    from music21 import converter
    # music21 knows quarter tones only as -0.5 / quarter-flat; MuseScore writes the book's
    # half-flat (flat with a bar) as -0.44 / slash-flat. Compare both as a half-flat.
    text = path.read_text(encoding='utf-8')
    text = re.sub(r'<(key-)?alter>-0\.4\d*</(key-)?alter>', lambda m: m[0].replace(m[0][m[0].index('>') + 1:m[0].rindex('<')], '-0.5'), text)
    text = text.replace('slash-flat', 'quarter-flat')
    score = converter.parse(text, format='musicxml').stripTies(inPlace=False, matchByPitch=True)
    parts = list(score.parts) or [score]
    result = []
    for part_index, part in enumerate(parts):
        for event in part.flatten().notesAndRests:
            if event.isRest:
                pitches = ['rest']
            else:
                pitches = sorted((p.step, p.octave, str(p.accidental.alter if p.accidental else 0),
                                  str(p.microtone.cents)) for p in event.pitches)
            result.append([part_index, str(event.offset), str(event.duration.quarterLength),
                           bool(event.duration.isGrace), pitches])
    return sorted(result, key=lambda x: json.dumps(x, sort_keys=True))

def microtone_count(event_list: list) -> int:
    return sum(1 for e in event_list if e[-1] != ['rest'] for _, _, alter, cents in e[-1]
               if float(alter) % 1 or float(cents))

def to_rgb(image: Image.Image) -> Image.Image:
    if 'A' in image.getbands() or 'transparency' in image.info:
        rgba = image.convert('RGBA')
        background = Image.new('RGBA', rgba.size, 'white')
        return Image.alpha_composite(background, rgba).convert('RGB')
    return image.convert('RGB')

# Strengths are calibrated on the 172 music pages of "The Collection of Classical Music in
# the Arab World", measured at 300 DPI against clean MuseScore pages (see README). 'mild' is
# about a typical book page, 'moderate' about the worst 10% or beyond. Pixel sizes are for
# 300 DPI and scale with --dpi.
LEVELS = {
    'rotation': {'mild': (.5, 1.5), 'moderate': (1.5, 3.)},        # degrees; book: 0.9 typical, 2.5 worst 10%
    'warp': {'mild': 1.5, 'moderate': 3.5},                        # stave slope at the fold, degrees
    'blur': {'mild': 1.25, 'moderate': 2.},                        # radius px; book scans are about 0.6
    'shadow': {'mild': (.30, .05, .05), 'moderate': (.50, .09, .08)},  # fold darkening, fold width, page gradient
    'noise': {'mild': (6., 6., 1e-5), 'moderate': (10., 10., 3e-5)},  # grain sigma, paper blotch sigma, specks
                                                                   # per pixel; book grain is 2.5, raised to be visible
    'fading': {'mild': (229, 65), 'moderate': (215, 100)},         # paper and ink grey levels; book: 229 and 65
    'ink_bleed': {'mild': 3, 'moderate': 5},                       # px grown; staff lines: book 4-7 px, MuseScore 2
    'show_through': {'mild': .09, 'moderate': .16},                # opacity of the reverse side; book: 17-21 levels
    'text': {'mild': (2, 6), 'moderate': (5, 25)},                 # section labels, groups of digits above staves
    'jpeg': {'mild': 30, 'moderate': 10},                          # quality; the book's own JPGs are near lossless
}
CONDITIONS = (*LEVELS, 'book_scan')

# Text printed in the book around the music. homr does not read it, so rendered pages have none.
BOOK_TITLES = ('سماعي نهاوند', 'سماعي بيات', 'سماعي لامي', 'سماعي سلطاني يكاه', 'سماعي عشاق', 'سماعي نو أثر',
               'سماعي حجازكار كردي', 'بشرف ماهور', 'بشرف نهاوند', 'بشرف سوزناك', 'لونجة حجازكار كردي', 'لونجة نهاوند')
BOOK_COMPOSERS = ('إبراهيم العريان', 'يوسف باشا', 'أحمد باقر', 'محيي الدين حيدر', 'حاجي عارف بك',
                  'توفيق الصباغ', 'نديم الدرويش', 'جميل بك', 'رؤوف بك')
BOOK_LABELS = ('الخانة الأولى', 'الخانة الثانية', 'الخانة الثالثة', 'الخانة الرابعة', 'التسليم', 'Fin')
TEXT_FONTS = {'title': 'NotoNaskhArabic-Bold.ttf', 'arabic': 'NotoNaskhArabic-Regular.ttf', 'digits': 'DejaVuSans.ttf'}

def _font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(TEXT_FONTS[kind], size)
    except OSError:
        raise ValueError(f'Font {TEXT_FONTS[kind]} not found; install fonts-noto and fonts-dejavu') from None

def _add_text(clean: Image.Image, labels: int, digit_groups: int, rng, scale: float) -> tuple[Image.Image, dict]:
    """Write a title, composer, section labels, digits above staves and a page number in empty space."""
    out = clean.copy()
    draw = ImageDraw.Draw(out)
    ink = np.asarray(clean.convert('L')) < 160
    integral = np.pad(ink.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    width, height = clean.size
    pad = round(6 * scale)
    taken = []

    def free(box):
        x0, y0, x1, y1 = (int(v) for v in (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad))
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            return False
        if integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]:
            return False
        return not any(x0 < b[2] and b[0] < x1 and y0 < b[3] and b[1] < y1 for b in taken)

    def place(kind, text, size, positions):
        font = _font('digits' if text.isascii() else kind, round(size * scale))  # Arabic fonts lack Latin
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        for x, y in positions:
            box = (x, y, x + right - left, y + bottom - top)
            if free(box):
                draw.text((x - left, y - top), text, font=font, fill=(20, 20, 20))
                taken.append(box)
                return {'kind': kind, 'text': text, 'box': [int(v) for v in box]}
        return None

    # Staff lines are rows that are mostly ink; a staff's top line follows a gap of more than a staff height.
    line_rows = np.where(ink.mean(1) > .35)[0]
    staff_tops = [int(r) for i, r in enumerate(line_rows) if i == 0 or r - line_rows[i - 1] > 60 * scale]
    staff_left = int(np.argmax(ink[line_rows].any(0))) if len(line_rows) else 0
    first_top = staff_tops[0] if staff_tops else height // 4

    def spread(n, x_range, y_range):
        return zip(rng.integers(*x_range, n), rng.integers(*y_range, n))

    placed = []
    title_y = (round(.02 * height), max(round(.02 * height) + 1, first_top - round(120 * scale)))
    placed.append(place('title', str(rng.choice(BOOK_TITLES)), 64,
                        spread(30, (width // 3, width // 2), title_y)))
    placed.append(place('arabic', str(rng.choice(BOOK_COMPOSERS)), 40,
                        spread(30, (width // 2, int(width * .75)), title_y)))
    for index in range(labels):
        if index % len(BOOK_LABELS) == 0:
            label_order = rng.permutation(BOOK_LABELS)  # different labels on a page, as in the book
        top = int(rng.choice(staff_tops)) if staff_tops else first_top
        placed.append(place('arabic', str(label_order[index % len(BOOK_LABELS)]), 38,
                            spread(20, (staff_left, staff_left + width // 3), (top - round(70 * scale), top - round(40 * scale)))))
    for _ in range(digit_groups):
        top = int(rng.choice(staff_tops)) if staff_tops else first_top
        digits = ' '.join(str(d) for d in rng.integers(0, 5, int(rng.integers(2, 7))))
        placed.append(place('digits', digits, 22,
                            spread(20, (staff_left, int(width * .85)), (top - round(45 * scale), top - round(22 * scale)))))
    placed.append(place('digits', str(int(rng.integers(10, 200))), 34,
                        spread(10, (width // 2 - round(40 * scale), width // 2), (int(height * .94), int(height * .96)))))
    return out, {'section_labels': labels, 'digit_groups': digit_groups, 'placed': [p for p in placed if p]}

def _pixels(image) -> np.ndarray:
    return np.asarray(image, dtype=np.float32)

def _image(pixels: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(pixels, 0, 255).astype('uint8'))

def _distort(clean: Image.Image, condition: str, level, rng, scale: float) -> tuple[Image.Image, dict]:
    """One distortion of one image. scale converts 300 DPI pixel sizes to the page's DPI."""
    if condition == 'rotation':
        angle = float(rng.choice([-1, 1]) * rng.uniform(*level))
        # Expand the canvas so corner notes are not cropped.
        return clean.rotate(angle, Image.Resampling.BICUBIC, expand=True, fillcolor='white'), {'angle_degrees': angle}
    if condition == 'warp':
        # Pages curl toward the book fold: staves bend increasingly over the half nearest the fold.
        fold_right, bend_down = bool(rng.integers(0, 2)), bool(rng.integers(0, 2))
        width, height = clean.size
        u = np.clip((np.linspace(0, 1, width) if fold_right else np.linspace(1, 0, width)) * 2 - 1, 0, None)
        amplitude = np.tan(np.radians(level)) * width / 4  # slope 2A/(W/2) at the fold
        shift = amplitude * u ** 2 * (1 if bend_down else -1)
        pixels = _pixels(clean)
        rows = np.arange(height, dtype=np.float32)[:, None] - shift[None, :]
        low = np.floor(rows).astype(int); frac = (rows - low)[..., None]
        cols = np.arange(width)[None, :]
        def sample(r):
            inside = ((r >= 0) & (r < height))[..., None]
            return np.where(inside, pixels[np.clip(r, 0, height - 1), cols], 255)
        out = sample(low) * (1 - frac) + sample(low + 1) * frac
        return _image(out), {'fold_slope_degrees': level, 'max_shift_pixels': float(amplitude),
                             'fold_side': 'right' if fold_right else 'left', 'bend': 'down' if bend_down else 'up'}
    if condition == 'blur':
        radius = level * scale
        return clean.filter(ImageFilter.GaussianBlur(radius)), {'radius_pixels': radius}
    if condition == 'shadow':
        depth, fold_width, gradient = level
        fold_right = bool(rng.integers(0, 2))
        x = np.linspace(0, 1, clean.width, dtype=np.float32)
        distance = 1 - x if fold_right else x
        darkening = depth * np.exp(-distance / fold_width) + gradient * (1 - distance)
        return _image(_pixels(clean) * (1 - darkening)[None, :, None]), {
            'fold_darkening': depth, 'fold_width_fraction': fold_width, 'page_gradient': gradient,
            'fold_side': 'right' if fold_right else 'left'}
    if condition == 'noise':
        # Fine grain, blotchy paper texture and dust specks. Shared luminance avoids colored speckles.
        grain, blotch, speck_rate = level
        height, width = clean.height, clean.width
        noise = rng.normal(0, grain, (height, width)).astype(np.float32)
        coarse = rng.normal(0, 1, (max(1, height // 12), max(1, width // 12))).astype(np.float32)
        texture = np.asarray(Image.fromarray(coarse).resize((width, height), Image.Resampling.BICUBIC))
        noise += texture / max(float(texture.std()), 1e-6) * blotch
        out = _pixels(clean) + noise[..., None]
        specks = int(speck_rate * width * height)
        radius = max(1, round(1.5 * scale))
        for y, x in zip(rng.integers(0, height, specks), rng.integers(0, width, specks)):
            out[max(0, y - radius):y + radius, max(0, x - radius):x + radius] *= .35
        return _image(out), {'grain_sigma': grain, 'blotch_sigma': blotch, 'specks': specks}
    if condition == 'fading':
        # Scans have grey paper and grey ink: map white..black onto paper..ink.
        paper, ink = level
        return _image(ink + _pixels(clean) * (paper - ink) / 255), {'paper_level': paper, 'ink_level': ink}
    if condition == 'ink_bleed':
        size = 2 * max(1, round((level - 1) / 2 * scale)) + 1  # odd filter size; grows strokes by size - 1
        return clean.filter(ImageFilter.MinFilter(size)).filter(ImageFilter.GaussianBlur(.5 * scale)), {
            'filter_pixels': size}
    if condition == 'show_through':
        # The reverse side, mirrored and offset, faintly visible through the paper.
        dx, dy = (int(v) for v in rng.integers(-60, 61, 2) * scale)
        ghost = ImageOps.mirror(clean).transform(clean.size, Image.Transform.AFFINE, (1, 0, dx, 0, 1, dy),
                                                 fillcolor='white').filter(ImageFilter.GaussianBlur(2 * scale))
        out = _pixels(clean) * (1 - level * (1 - _pixels(ghost) / 255))
        return _image(out), {'opacity': level, 'offset_pixels': [dx, dy]}
    if condition == 'text':
        return _add_text(clean, *level, rng, scale)
    if condition == 'jpeg':
        buffer = io.BytesIO()
        clean.save(buffer, format='JPEG', quality=level, subsampling=0)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.convert('RGB').copy(), {'jpeg_quality': level}
    raise ValueError(f'Unknown distortion: {condition}')

# A real book scan has all of these at once, applied in the order they happen physically.
BOOK_SCAN_STEPS = ('text', 'ink_bleed', 'show_through', 'fading', 'shadow', 'blur', 'noise', 'warp', 'rotation')
BOOK_SCAN_TYPICAL = {'blur': .6, 'noise': (2.5, 4., 1e-5)}  # measured on the book; the visible defaults are stronger

def transform(clean: Image.Image, condition: str, severity: str, seed: int, dpi: int):
    """Every condition starts from clean. Only 'book_scan' deliberately combines distortions."""
    out = to_rgb(clean)
    rng = np.random.default_rng(seed)
    scale = dpi / 300
    params = {'condition': condition, 'severity': severity, 'seed': seed, 'dpi': dpi}
    if condition == 'book_scan':
        params['steps'] = []
        for step in BOOK_SCAN_STEPS:
            level = BOOK_SCAN_TYPICAL[step] if severity == 'mild' and step in BOOK_SCAN_TYPICAL else LEVELS[step][severity]
            out, step_params = _distort(out, step, level, rng, scale)
            params['steps'].append({'condition': step, **step_params})
    else:
        if condition not in LEVELS:
            raise ValueError(f'Unknown distortion: {condition}')
        out, step_params = _distort(out, condition, LEVELS[condition][severity], rng, scale)
        params.update(step_params)
    return out, params

def find_musescore(explicit: str | None) -> str:
    if explicit:
        candidate = Path(explicit).expanduser()
        found = str(candidate.resolve()) if candidate.is_file() else shutil.which(explicit)
        if not found:
            raise ValueError(f'MuseScore executable not found: {explicit}')
        return found
    for name in ['MuseScore4', 'mscore', 'musescore', 'mscore4portable', 'MuseScore4.exe']:
        found = shutil.which(name)
        if found:
            return found
    raise ValueError('MuseScore is not installed or not on PATH. Use --musescore with its executable path. '
                     'Optional alternate renderer: --renderer verovio (different benchmark domain).')

def render_musescore(reference: Path, dest: Path, executable: str, dpi: int,
                     timeout: int, headless: bool) -> tuple[list[Path], dict, Path]:
    """Use a single import to export both pages and a MusicXML of what was drawn.

    MuseScore fits invalid measures to its rules on import, so the drawn notes can
    differ from the input. The re-export comes from the same import as the pages,
    so it is returned as the reference; the differences are reported, not hidden.
    """
    dest.mkdir(parents=True, exist_ok=True)
    checked = dest / 'import_check.musicxml'
    job = dest / 'job.json'
    write_json(job, [{'in': str(reference.resolve()),
                      'out': [str(checked.resolve()), str((dest / 'score.png').resolve())]}])
    env = os.environ.copy()
    if headless:
        env['QT_QPA_PLATFORM'] = 'offscreen'
    result = subprocess.run([executable, '-r', str(dpi), '-j', str(job.resolve())],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, timeout=timeout, check=False)
    (dest / 'renderer.log').write_text(result.stdout + '\n' + result.stderr, encoding='utf-8')
    if result.returncode:
        raise RuntimeError(f'MuseScore exited with {result.returncode}; see renderer.log')
    if not checked.is_file():
        raise RuntimeError('MuseScore did not export import_check.musicxml; see renderer.log')
    before, after = events(reference), events(checked)
    if not after or all(e[-1] == ['rest'] for e in after):
        raise ValueError('MuseScore export contains no pitched notes')
    lost = Counter(json.dumps(e) for e in before) - Counter(json.dumps(e) for e in after)
    added = Counter(json.dumps(e) for e in after) - Counter(json.dumps(e) for e in before)
    report = {'status': 'unchanged' if before == after else 'changed_by_musescore',
              'reference': 'musescore_reexport', 'input_events': len(before), 'reference_events': len(after),
              'input_events_not_in_reference': sum(lost.values()), 'reference_events_not_in_input': sum(added.values()),
              'microtones_in_input': microtone_count(before), 'microtones_in_reference': microtone_count(after),
              'features': ['pitch spelling', 'microtonal alter', 'onset', 'duration', 'rests'],
              'ties': 'merged', 'repeats': 'not unfolded', 'glyphs': 'manual review still required'}
    if before != after:
        write_json(dest / 'import_difference.json', {'input_events': before, 'reference_events': after})
    paths = list(dest.glob('score-*.png'))
    if paths:
        numbered = []
        for path in paths:
            match = re.fullmatch(r'score-(\d+)\.png', path.name)
            if match:
                numbered.append((int(match[1]), path))
        numbered.sort()
        if [n for n, _ in numbered] != list(range(1, len(numbered) + 1)):
            raise ValueError('Missing or unexpected page numbers from MuseScore')
        paths = [p for _, p in numbered]
    elif (dest / 'score.png').is_file():
        paths = [dest / 'score.png']
    if not paths:
        raise ValueError('MuseScore produced no page images')
    return paths, report, checked

def render_verovio(reference: Path, dest: Path, dpi: int) -> tuple[list[Path], dict, None]:
    """Optional renderer for a smoke test or a separate rendering domain."""
    import verovio
    import cairosvg
    dest.mkdir(parents=True, exist_ok=True)
    renderer = verovio.toolkit()
    renderer.setOptions({'pageWidth': 2100, 'pageHeight': 2970, 'scale': 100,
                         'breaks': 'auto', 'footer': 'none'})
    if not renderer.loadFile(str(reference)):
        raise ValueError('Verovio could not import the reference')
    paths = []
    for page in range(1, renderer.getPageCount() + 1):
        svg = renderer.renderToSVG(page)
        path = dest / f'score-{page}.png'
        # At scale 100 Verovio uses 1 px per unit, 2100 units = 210 mm.
        cairosvg.svg2png(bytestring=svg.encode(), write_to=str(path), scale=dpi / 254,
                        background_color='white')
        paths.append(path)
    if not paths:
        raise ValueError('Verovio produced no pages')
    return paths, {'status': 'not_available', 'reason': 'Verovio has no MusicXML re-export in this adapter',
                   'reference': 'render_input', 'glyphs': 'manual review required'}, None

def save_page(image: Image.Image, path: Path, dpi: int) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = to_rgb(image)
    temporary = path.with_name(path.name + '.tmp')
    image.save(temporary, format='PNG', dpi=(dpi, dpi))
    temporary.replace(path)
    return {'width': image.width, 'height': image.height, 'sha256': file_sha(path)}

def generate_variants(root: Path, record: dict, conditions: list[str], severities: list[str], seed: int) -> None:
    score_dir = root / 'scores' / record['score_id']
    variants = [{'name': 'clean', 'condition': 'clean', 'severity': 'none', 'pages': record['clean_pages']}]
    for condition in conditions:
        for severity in severities:
            name = f'{condition}_{severity}'
            pages = []
            for clean_page in record['clean_pages']:
                page_no = clean_page['page']
                page_seed = stable_seed(seed, record['score_id'], page_no, condition, severity)
                with Image.open(root / clean_page['image']) as clean:
                    distorted, params = transform(clean, condition, severity, page_seed, record['dpi'])
                path = score_dir / 'images' / name / f'page_{page_no:03d}.png'
                info = save_page(distorted, path, record['dpi'])
                pages.append({'page': page_no, 'image': path.relative_to(root).as_posix(),
                              'parameters': params, **info})
            variants.append({'name': name, 'condition': condition, 'severity': severity, 'pages': pages})
    record['variants'] = variants
    record['augmentation'] = {'seed': seed, 'conditions': conditions, 'severities': severities,
                              'pillow': version('Pillow'), 'numpy': version('numpy')}
    write_json(score_dir / 'score.json', record)

def check_record(root: Path, record: dict) -> None:
    if file_sha(root / record['reference']) != record['reference_sha256']:
        raise ValueError(f"Reference changed: {record['score_id']}")
    variants = record.get('variants') or [{'pages': record['clean_pages']}]
    for variant in variants:
        if len(variant['pages']) != record['page_count']:
            raise ValueError('Incomplete score page group')
        for page in variant['pages']:
            path = root / page['image']
            if file_sha(path) != page['sha256']:
                raise ValueError(f'Image changed: {path}')
            with Image.open(path) as im:
                im.verify()

def rebuild_manifest(root: Path) -> dict:
    entries = []
    page_rows = []
    records = []
    for path in sorted((root / 'scores').glob('*/score.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        check_record(root, record)
        records.append(record)
        for variant in record['variants']:
            entry = {k: record[k] for k in ['score_id', 'reference', 'reference_sha256', 'page_count',
                                            'renderer', 'reference_status', 'reference_origin']}
            entry.update(reference_scope='complete_score', group_id=record['score_id'],
                         variant=variant['name'], condition=variant['condition'], severity=variant['severity'],
                         pages=variant['pages'])
            entries.append(entry)
            for page in variant['pages']:
                page_rows.append({'score_id': record['score_id'], 'group_id': record['score_id'],
                                  'variant': variant['name'], 'page': page['page'], 'image': page['image'],
                                  'reference': record['reference'], 'reference_scope': 'complete_score',
                                  'page_count': record['page_count']})
    text = ''.join(json.dumps(e, ensure_ascii=False) + '\n' for e in entries)
    (root / 'manifest.jsonl').write_text(text, encoding='utf-8')
    with (root / 'manifest.csv').open('w', newline='', encoding='utf-8') as f:
        fields = ['score_id', 'group_id', 'variant', 'page', 'image', 'reference', 'reference_scope', 'page_count']
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(page_rows)
    summary = {'unique_scores': len(records), 'clean_pages': sum(r['page_count'] for r in records),
               'score_condition_groups': len(entries), 'total_images': len(page_rows),
               'automatic_ground_truth_claim': False}
    write_json(root / 'summary.json', summary)
    return summary

def build(args) -> int:
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    executable = find_musescore(args.musescore) if args.renderer == 'musescore' else None
    renderer_identity = ({'binary_sha256': file_sha(Path(executable)), 'executable': executable}
                         if executable else {'verovio': version('verovio'), 'cairosvg': version('CairoSVG')})
    config = {'tool_version': TOOL_VERSION, 'renderer': args.renderer, 'dpi': args.dpi,
              'reference_origin': args.reference_origin, 'renderer_identity': renderer_identity}
    previous = root / 'dataset.json'
    if previous.exists():
        if not args.resume:
            raise ValueError('Output already exists. Use --resume or choose a new output folder.')
        old = json.loads(previous.read_text(encoding='utf-8'))
        if old['settings'] != config:
            raise ValueError('Rendering settings changed. Choose a NEW output folder.')
    elif any(root.iterdir()):
        raise ValueError('Choose an empty output folder')
    else:
        write_json(previous, {'settings': config, 'python': platform.python_version(),
                              'pillow': version('Pillow'), 'numpy': version('numpy')})
    source = args.input.resolve()
    inputs = ([source] if source.is_file() else sorted(p for p in source.rglob('*')
              if p.suffix.lower() in ('.xml', '.musicxml', '.mxl')))
    if not inputs:
        raise ValueError('No .xml, .musicxml or .mxl files found')
    failures = []; seen = set(); duplicates = []
    for path in inputs:
        try:
            data = musicxml_bytes(path); digest = sha(data)
            if digest in seen:
                duplicates.append(str(path)); continue
            seen.add(digest)
            slug = re.sub(r'[^A-Za-z0-9_-]+', '_', path.stem).strip('_')[:60] or 'score'
            score_id = f'{slug}_{digest[:12]}'
            score_dir = root / 'scores' / score_id
            state = score_dir / 'score.json'
            if state.exists():
                record = json.loads(state.read_text(encoding='utf-8')); check_record(root, record)
                if record['source_sha256'] != digest:
                    raise ValueError('Resume reference mismatch')
                desired = {'seed': args.seed, 'conditions': args.conditions, 'severities': args.severity,
                           'pillow': version('Pillow'), 'numpy': version('numpy')}
                if record['augmentation'] != desired:
                    raise ValueError('Augmentation settings differ. Run augment explicitly or use the original settings.')
                print(f'SKIP {score_id}', flush=True); continue
            score_dir.mkdir(parents=True, exist_ok=True)
            source_copy = score_dir / 'source.musicxml'; source_copy.write_bytes(data)
            cleaned, cleanup = clean_musicxml(data)
            render_input = score_dir / 'render_input.musicxml'; render_input.write_bytes(cleaned)
            if not events(render_input):
                raise ValueError('MusicXML contains no musical events')
            render_dir = score_dir / 'render'
            # Remove only this unfinished score's prior renderer outputs before retrying.
            if render_dir.exists():
                shutil.rmtree(render_dir)
            if executable:
                pages, import_check, exported = render_musescore(render_input, render_dir, executable, args.dpi,
                                                                 args.timeout, args.headless)
            else:
                pages, import_check, exported = render_verovio(render_input, render_dir, args.dpi)
            # The reference must describe the drawn image: MuseScore's re-export when available.
            reference_data = (exported or render_input).read_bytes()
            reference = score_dir / 'reference.musicxml'; reference.write_bytes(reference_data)
            record = {'score_id': score_id, 'source_name': path.name, 'source': source_copy.relative_to(root).as_posix(),
                      'source_sha256': digest, 'cleanup': cleanup,
                      'reference': reference.relative_to(root).as_posix(),
                      'reference_sha256': sha(reference_data), 'reference_origin': args.reference_origin,
                      'reference_status': 'unreviewed_generated_pair', 'renderer': args.renderer,
                      'renderer_identity': renderer_identity, 'renderer_executable': executable, 'dpi': args.dpi, 'page_count': len(pages),
                      'import_check': import_check, 'clean_pages': []}
            for page_no, png in enumerate(pages, 1):
                dest = score_dir / 'images' / 'clean' / f'page_{page_no:03d}.png'
                with Image.open(png) as im:
                    info = save_page(im, dest, args.dpi)
                record['clean_pages'].append({'page': page_no, 'image': dest.relative_to(root).as_posix(),
                                              'parameters': {'condition': 'clean'}, **info})
            generate_variants(root, record, args.conditions, args.severity, args.seed)
            print(f'OK {score_id}: {len(pages)} page(s)', flush=True)
        except Exception as exc:
            failures.append({'input': str(path), 'error': str(exc)})
            print(f'FAILED {path.name}: {exc}', file=sys.stderr, flush=True)
    summary = rebuild_manifest(root)
    write_json(root / 'last_run.json', {'failures': failures, 'duplicate_inputs_skipped': duplicates, 'summary': summary})
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0

def augment_score(root: Path, state: Path, conditions: list[str], severities: list[str], seed: int) -> str:
    record = json.loads(state.read_text(encoding='utf-8')); check_record(root, record)
    generate_variants(root, record, conditions, severities, seed)
    return record['score_id']

def augment(args) -> int:
    root = args.output.resolve()
    states = sorted((root / 'scores').glob('*/score.json'))
    if not states:
        raise ValueError('No completed score records found')
    # Scores are independent and each writes only its own folder, so they can run in parallel.
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(augment_score, root, state, args.conditions, args.severity, args.seed)
                   for state in states]
        for index, future in enumerate(as_completed(futures), 1):
            print(f'[{index}/{len(states)}] {future.result()}', flush=True)
    print(json.dumps(rebuild_manifest(root), indent=2)); return 0

def preview(args) -> int:
    root = args.output.resolve()
    records = sorted((root / 'scores').glob('*/score.json'))
    if not records:
        raise ValueError('No completed scores to preview')
    record = json.loads(records[0].read_text(encoding='utf-8'))
    cards = record['variants']
    width, height, cols = 600, 280, 2
    with Image.open(root / record['clean_pages'][0]['image']) as clean:
        clean = to_rgb(clean)
        clean_size = clean.size
        ink = Image.fromarray((np.asarray(clean.convert('L')) < 180).astype('uint8') * 255)
        bounds = ink.getbbox() or (0, 0, clean.width, clean.height)
    contact = Image.new('RGB', (width * cols, height * ((len(cards) + cols - 1)//cols)), '#dddddd')
    draw = ImageDraw.Draw(contact)
    for index, variant in enumerate(cards):
        x, y = (index % cols) * width, (index // cols) * height
        with Image.open(root / variant['pages'][0]['image']) as im:
            im = to_rgb(im)
            dx, dy = (im.width-clean_size[0])//2, (im.height-clean_size[1])//2
            pad = 60
            box = (max(0,bounds[0]+dx-pad), max(0,bounds[1]+dy-pad),
                   min(im.width,bounds[2]+dx+pad), min(im.height,bounds[3]+dy+pad))
            thumbnail = ImageOps.contain(im.crop(box), (width - 20, height - 45))
        contact.paste(thumbnail, (x + (width-thumbnail.width)//2, y+35))
        draw.text((x+10, y+10), variant['name'], fill='black')
    path = root / 'preview.png'; contact.save(path)
    print(path); return 0

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build', help='MusicXML -> clean pages -> independent distortions')
    b.add_argument('--input', type=Path, required=True)
    b.add_argument('--output', type=Path, required=True)
    b.add_argument('--renderer', choices=['musescore','verovio'], default='musescore')
    b.add_argument('--musescore', help='Path to the installed MuseScore executable')
    b.add_argument('--dpi', type=int, default=300)
    b.add_argument('--timeout', type=int, default=180)
    b.add_argument('--headless', action='store_true', help='Use Qt offscreen mode for MuseScore on Linux')
    b.add_argument('--resume', action='store_true')
    b.add_argument('--reference-origin', choices=['homr_pseudo_label','human_authored','other'], default='homr_pseudo_label')
    a = sub.add_parser('augment', help='Rebuild variants from saved clean pages, without rerendering')
    a.add_argument('--output', type=Path, required=True)
    a.add_argument('--workers', type=int, default=min(12, os.cpu_count() or 1), help='Scores processed at once')
    for cmd in (b,a):
        cmd.add_argument('--seed', type=int, default=42)
        cmd.add_argument('--severity', nargs='+', choices=['mild','moderate'], default=['mild'])
        cmd.add_argument('--conditions', nargs='*', choices=CONDITIONS, default=list(CONDITIONS),
                         help='Distortions to make. Give the flag with no names for clean pages only.')
    p = sub.add_parser('preview', help='Create a contact sheet for visual review')
    p.add_argument('--output', type=Path, required=True)
    v = sub.add_parser('validate', help='Check manifest source records, page groups and file hashes')
    v.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if getattr(args, 'dpi', 300) < 72 or getattr(args, 'dpi', 300) > 600:
        parser.error('--dpi must be between 72 and 600')
    if hasattr(args, 'severity'):
        args.severity = list(dict.fromkeys(args.severity)); args.conditions = list(dict.fromkeys(args.conditions))
    try:
        if args.command == 'build':
            source, dest = args.input.resolve(), args.output.resolve()
            if not source.exists():
                raise ValueError('Input path does not exist')
            if source.is_dir() and (source == dest or source in dest.parents or dest in source.parents):
                raise ValueError('Input and output directories must be separate, not nested')
            return build(args)
        if args.command == 'augment':return augment(args)
        if args.command == 'preview':return preview(args)
        root = args.output.resolve()
        if not (root / 'dataset.json').is_file() or not list((root / 'scores').glob('*/score.json')):
            raise ValueError('No completed dataset to validate')
        print(json.dumps(rebuild_manifest(root), indent=2)); return 0
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr); return 2

if __name__ == '__main__':
    raise SystemExit(main())
