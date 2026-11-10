#!/usr/bin/env python3
"""Run homr on page images, several pages at once, and collect the MusicXML.

Two modes:
  pages (default): every image in --input (the split book pages) -> input_xml/ for dataset_builder.py
  --manifest:      every page of a built dataset -> predictions/homr/<variant>/<score>/page_NNN.musicxml
"""
from __future__ import annotations
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

def homr_executable() -> str:
    beside_python = Path(sys.executable).parent / 'homr'
    found = str(beside_python) if beside_python.is_file() else shutil.which('homr')
    if not found:
        raise SystemExit('ERROR: homr is not installed in this environment (pip install -r requirements.txt)')
    return found

def note_count(path: Path) -> int:
    root = ET.parse(path).getroot()
    return sum(1 for e in root.iter() if e.tag.split('}')[-1] == 'note'
               and any(c.tag.split('}')[-1] == 'pitch' for c in e))

def run_page(job_id: str, image: Path, destination: Path, work_root: Path, homr: str, timeout: int,
             keep_empty: bool, keep_teaser: bool) -> dict:
    """homr writes next to its input, so each page runs in its own work folder."""
    work = work_root / job_id.replace('/', '__')
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    (work / image.name).symlink_to(image.resolve())
    started = time.monotonic()
    try:
        result = subprocess.run([homr, image.name], cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=timeout, check=False)
        log, code = result.stdout, result.returncode
    except subprocess.TimeoutExpired as exc:
        log, code = (exc.stdout or b'').decode(errors='replace') + f'\nTIMEOUT after {timeout} s', 'timeout'
    seconds = round(time.monotonic() - started, 1)
    (work / 'homr.log').write_text(log, encoding='utf-8')
    (work / image.name).unlink()
    if not keep_teaser:
        for teaser in work.glob('*_teaser.png'):
            teaser.unlink()
    staffs = re.findall(r'Found (\d+) staffs', log)
    row = {'page': job_id, 'status': '', 'seconds': seconds, 'exit_code': code,
           'staffs': int(staffs[-1]) if staffs else 0, 'pitched_notes': 0, 'musicxml': ''}
    produced = work / f'{image.stem}.musicxml'
    if code != 0 or not produced.is_file():
        row['status'] = 'no_music' if 'No staffs found' in log else 'failed'  # photo, text or index page
        return row
    row['pitched_notes'] = note_count(produced)
    row['status'] = 'ok' if row['pitched_notes'] else 'no_notes'  # no_notes: e.g. a photo or text page
    if row['status'] == 'no_notes' and not keep_empty:
        return row
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.tmp')
    shutil.copyfile(produced, temporary); temporary.replace(destination)
    row['musicxml'] = str(destination)
    return row

def page_jobs(args) -> list[tuple[str, Path, Path]]:
    pages = sorted(args.input.glob(args.pattern))
    return [(page.name, page, args.output / f'{page.stem}.musicxml') for page in pages]

def manifest_jobs(args) -> list[tuple[str, Path, Path]]:
    """One job per page of every score/variant group in a dataset_builder.py manifest."""
    root = args.manifest.resolve().parent
    jobs = []
    for line in args.manifest.read_text(encoding='utf-8').splitlines():
        group = json.loads(line)
        if args.variants and group['variant'] not in args.variants:
            continue
        for page in group['pages']:
            # Variant first, so each condition's predictions form their own set for scoring.
            job_id = f"{group['variant']}/{group['score_id']}/page_{page['page']:03d}"
            jobs.append((job_id, root / page['image'], args.output / f'{job_id}.musicxml'))
    missing = [str(image) for _, image, _ in jobs if not image.is_file()]
    if missing:
        raise SystemExit(f'ERROR: {len(missing)} images in the manifest do not exist, e.g. {missing[0]}')
    # One complete set at a time, clean first, so finished sets can be scored before the run ends.
    return sorted(jobs, key=lambda job: (not job[0].startswith('clean/'), job[0]))

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('pages'))
    parser.add_argument('--manifest', type=Path, help='Run on a built dataset instead, e.g. dataset/manifest.jsonl')
    parser.add_argument('--variants', nargs='+', help='With --manifest: only these variants, e.g. clean blur_mild')
    parser.add_argument('--output', type=Path, help='Default: input_xml, or predictions/homr with --manifest')
    parser.add_argument('--logs', type=Path, help='Per-page logs. Default: homr_runs, or predictions/homr_runs')
    parser.add_argument('--pattern', default='*.png')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--timeout', type=int, default=900, help='Seconds per page')
    parser.add_argument('--limit', type=int, help='Only process the first N pages (for a trial run)')
    args = parser.parse_args(argv)
    homr = homr_executable()
    dataset_mode = args.manifest is not None
    args.output = args.output or Path('predictions/homr' if dataset_mode else 'input_xml')
    args.logs = args.logs or Path('predictions/homr_runs' if dataset_mode else 'homr_runs')
    jobs = (manifest_jobs(args) if dataset_mode else page_jobs(args))[:args.limit]
    if not jobs:
        print('ERROR: no pages found', file=sys.stderr); return 2
    args.output.mkdir(parents=True, exist_ok=True); args.logs.mkdir(parents=True, exist_ok=True)

    summary_path = args.logs / 'summary.csv'
    done = {}
    if summary_path.exists():
        with summary_path.open(encoding='utf-8') as f:
            done = {r['page']: r for r in csv.DictReader(f)}
    # A page is finished if it produced MusicXML, or was run and had no music.
    # 'excluded' is set by hand in summary.csv for pages checked visually and found not to be music.
    finished = {p for p, r in done.items() if r['status'] in ('no_music', 'no_notes', 'excluded')
                or (r['musicxml'] and (Path(r['musicxml']).is_file() or (args.output / r['musicxml']).is_file()))}
    todo = [job for job in jobs if job[0] not in finished]
    print(f'{len(jobs)} pages, {len(jobs) - len(todo)} already done, {len(todo)} to run with {args.workers} workers', flush=True)

    started = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        # Book pages without notes are left out of input_xml; dataset predictions are always kept.
        futures = [pool.submit(run_page, *job, args.logs, homr, args.timeout, dataset_mode, not dataset_mode)
                   for job in todo]
        for index, future in enumerate(as_completed(futures), 1):
            row = future.result(); done[row['page']] = row
            print(f"[{index}/{len(todo)}] {row['status']:8} {row['page']}: {row['staffs']} staffs, "
                  f"{row['pitched_notes']} notes, {row['seconds']} s", flush=True)
            with summary_path.with_name(summary_path.name + '.tmp').open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(row)); writer.writeheader()
                writer.writerows(done[p] for p in sorted(done))
            summary_path.with_name(summary_path.name + '.tmp').replace(summary_path)

    counts = {}
    for row in done.values():
        counts[row['status']] = counts.get(row['status'], 0) + 1
    print(f'Finished in {round((time.monotonic() - started) / 60, 1)} min: {counts}. Summary: {summary_path}')
    return 1 if counts.get('failed') else 0

if __name__ == '__main__':
    raise SystemExit(main())
