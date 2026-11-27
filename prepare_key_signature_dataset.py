#!/usr/bin/env python3
"""Version 2 clean staff data with supported microtonal keys and source-based splits."""
import os
import argparse
os.environ['HOMR_MICROTONAL_KEYS'] = '1'
import csv
import json
import random
import re
import shutil
import subprocess
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

from staff_tokens import staff_tokens
from staff_dataset import crop_staff
from split_and_balance_staff import note_signature
from training.transformer.training_vocabulary import token_lines_to_str, max_ledger_lines

SRC = Path('staff_dataset_arabic_large').resolve()
OUT = Path('staff_dataset_arabic_large_2').resolve()
SEED = 833


def micro_sequence(path):
    result = []
    for note in ET.parse(path).iter('note'):
        if note.find('pitch') is None or note.find('grace') is not None:
            continue
        value = float(note.findtext('pitch/alter') or 0)
        if -1 < value < 0 or 0 < value < 1:
            result.append((note.findtext('pitch/step') + note.findtext('pitch/octave'), 'hb' if value < 0 else 'h#'))
    return result


def check_label(path):
    symbols = staff_tokens(path)
    if max_ledger_lines(symbols) > 5:
        raise ValueError('ledger-line limit exceeded')
    micro = [(s.pitch, s.lift) for s in symbols if s.rhythm.startswith('note') and s.lift in ('hb', 'h#')]
    if micro != micro_sequence(path):
        raise ValueError('microtonal pitch/class sequence disagrees with XML')
    return symbols


def key_candidate(row, step):
    root = ET.parse(SRC / 'labels' / (row['id'] + '.musicxml')).getroot()
    keys = root.findall('.//key')
    if len(keys) != 1 or keys[0].findtext('fifths') != '0':
        return None
    target = [n for n in root.findall('.//note') if n.findtext('pitch/step') == step]
    if not target or any(n.find('accidental') is not None or float(n.findtext('pitch/alter') or 0) != 0
                         or n.find('tie') is not None or n.find('notations/tied') is not None for n in target):
        return None
    key = keys[0]; key.clear()
    ET.SubElement(key, 'key-step').text = step
    ET.SubElement(key, 'key-alter').text = '0.5'
    ET.SubElement(key, 'key-accidental').text = 'quarter-sharp'
    for note in target:
        pitch = note.find('pitch')
        alter = pitch.find('alter')
        if alter is None:
            alter = ET.Element('alter'); pitch.insert(1, alter)
        alter.text = '0.5'
    return root


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=args.resume)
    rows, failures = [], []
    source = list(csv.DictReader((SRC / 'staffs.csv').open()))
    for row in source:
        if row['status'] != 'ready' and 'Key signature without' not in row['reason']:
            continue
        try:
            path = SRC / 'labels' / (row['id'] + '.musicxml')
            symbols = check_label(path)
            lifts = Counter(s.lift for s in symbols if s.rhythm.startswith('note'))
            match = re.search(r'(\d{5})_([LR])', row['score_id'])
            row.update(page=int(match[1])*2 + (match[2] == 'R'), hf=lifts['hb'], hs=lifts['h#'])
            row['block'] = row['page'] // 12
            row['keys'] = [s.rhythm for s in symbols if s.rhythm.startswith('keySignature')]
            row['recovered_key_staff'] = row['status'] != 'ready'
            row['synthetic_key'] = False
            rows.append(row)
        except Exception as exc:
            failures.append({'id': row['id'], 'reason': str(exc)})
    by_page = defaultdict(list)
    for row in rows:
        by_page[row['page']].append(row)
    blocks = sorted({r['block'] for r in rows})
    page_counts = {p: (len(rs),sum(r['hf'] for r in rs),sum(r['hs'] for r in rs)) for p,rs in by_page.items()}
    key_blocks = defaultdict(set)
    for r in rows:
        for key in r['keys']:
            if 'hb' in key: key_blocks[key].add(r['block'])
    rng = random.Random(SEED)
    best = None
    for _ in range(30000):
        order = rng.sample(blocks,len(blocks))
        assignment = {b:'test' if i<3 else 'validation' if i<5 else 'train' for i,b in enumerate(order)}
        held = {p for p in by_page if assignment[p//12] != 'train'}
        c = defaultdict(Counter)
        for p, counts in page_counts.items():
            split = assignment[p//12]
            if split == 'train' and any(p+d in held for d in (-1,0,1)): split='buffer'
            c[split].update(dict(zip(('staves','hf','hs'),counts)))
        if min(c['test']['hf'],c['test']['hs']) < 100: continue
        if min(c['validation']['hf'],c['validation']['hs']) < 70: continue
        missing = sum(not any(assignment[b]=='train' for b in bs) for bs in key_blocks.values())
        total = sum(c[s]['staves'] for s in ('train','validation','test'))
        cost = sum(abs(c[s]['staves']/total-t) for s,t in [('train',.7),('validation',.15),('test',.15)])
        cost += missing * 100 + c['buffer']['staves']/len(rows)
        if best is None or cost < best[0]: best=(cost,assignment,held)
    if best is None: raise ValueError('No source-grouped split meets the class count requirements')
    assignment,held=best[1:]
    for row in rows:
        s=assignment[row['block']]
        row['split']='buffer' if s=='train' and any(row['page']+d in held for d in (-1,0,1)) else s
    for s in ('train','validation','test'):
        (OUT/s).mkdir(exist_ok=args.resume)
    for row in rows:
        if row['split']=='buffer':continue
        for name,ext in [('images','png'),('labels','musicxml')]:
            shutil.copy2(SRC/name/(row['id']+'.'+ext), OUT/row['split']/(row['id']+'.'+ext))
    work=OUT/'_render';work.mkdir(exist_ok=args.resume)
    jobs=[];new_rows=[]
    for split,amount in [('train',8),('validation',2),('test',3)]:
        mine=[r for r in rows if r['split']==split];rng.shuffle(mine)
        for step in 'CDEFGAB':
            n=0
            for original in mine:
                root=key_candidate(original,step)
                if root is None:continue
                sid=original['id']+'_key_'+step+'halfsharp'
                path=work/(sid+'.musicxml');ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)
                jobs.append({'in':str(path),'out':[str(work/(sid+'.png')),str(work/(sid+'.export.musicxml'))]})
                row=dict(original);row.update(id=sid,synthetic_key=True,parent=original['id']);new_rows.append(row)
                n+=1
                if n>=amount:break
    (work/'jobs.json').write_text(json.dumps(jobs))
    if args.resume and all((work/(row['id']+'.export.musicxml')).exists() for row in new_rows):
        render=subprocess.CompletedProcess([],0)
    else:
        with (work/'renderer.log').open('w') as log:
            render=subprocess.run(['mscore','-r','300','-j',str(work/'jobs.json')],env={**os.environ,'QT_QPA_PLATFORM':'offscreen'},stdout=log,stderr=log)
    accepted=[]
    for row in new_rows:
        sid=row['id'];label=work/(sid+'.export.musicxml');pages=list(work.glob(sid+'-*.png'))
        try:
            if len(pages)!=1 or not label.exists():raise ValueError('incomplete render')
            if micro_sequence(work/(sid+'.musicxml')) != micro_sequence(label):raise ValueError('render changed microtonal notes')
            if note_signature(work/(sid+'.musicxml')) != note_signature(label):raise ValueError('render changed other notes or durations')
            symbols=check_label(label)
            if not any(s.rhythm=='keySignature_'+sid.split('_key_')[-1][0]+'h#' for s in symbols):raise ValueError('render changed the key')
            image=OUT/row['split']/(sid+'.png')
            if crop_staff(pages[0],image)[0]!=1:raise ValueError('not one staff')
            shutil.copy2(label,OUT/row['split']/(sid+'.musicxml'));accepted.append(row)
        except Exception as exc:failures.append({'id':sid,'reason':str(exc)})
    rows+=accepted
    # Duplicate rendered fragments can originate from unrelated book pages.
    # Prefer their training copy and remove held-out copies; never leak exact images.
    hash_rows=defaultdict(list)
    for row in rows:
        if row['split'] in ('train','validation','test'):
            path=OUT/row['split']/(row['id']+'.png')
            hash_rows[hashlib.sha256(path.read_bytes()).hexdigest()].append(row)
    dropped=[]
    for members in hash_rows.values():
        splits={r['split'] for r in members}
        if len(splits)<=1:continue
        keep=next(s for s in ('train','validation','test') if s in splits)
        for row in members:
            if row['split']==keep:continue
            dropped.append({'id':row['id'],'split':row['split'],'reason':'identical image in '+keep})
            for ext in ('png','musicxml','tokens'):
                (OUT/row['split']/(row['id']+'.'+ext)).unlink(missing_ok=True)
            row['split']='duplicate'
    summary={'seed':SEED,'rule':'blocks of 12 source-book pages; training pages adjacent to held-out pages buffered',
             'composition_boundaries_verified':False,'source_eligible_staffs':len(rows)-len(accepted),
             'original_exclusions_retained':len(source)-1868,'preparation_failures':failures,
             'block_assignments':assignment,'synthetic_half_sharp_key_staffs':len(accepted),
             'renderer_exit_code':render.returncode,'splits':{},'buffer_staffs':sum(r['split']=='buffer' for r in rows)}
    summary['heldout_duplicates_removed']=dropped
    for split in ('train','validation','test'):
        counts=Counter();keys=Counter();lines=[];mine=[r for r in rows if r['split']==split]
        for row in mine:
            folder=OUT/split;label=folder/(row['id']+'.musicxml');syms=check_label(label)
            (folder/(row['id']+'.tokens')).write_text(token_lines_to_str(syms),encoding='utf-8')
            counts.update(s.lift for s in syms if s.rhythm.startswith('note'));keys.update(s.rhythm for s in syms if s.rhythm.startswith('keySignature'))
            lines.append(f'{folder/(row["id"]+".png")},{folder/(row["id"]+".tokens")}\n')
        (OUT/(split+'.txt')).write_text(''.join(lines))
        summary['splits'][split]={'staffs':len(mine),'half_flat_notes':counts['hb'],'half_sharp_notes':counts['h#'],
                                  'recovered_half_flat_key_staffs':sum(r['recovered_key_staff'] for r in mine if not r['synthetic_key']),
                                  'key_signatures':dict(keys)}
    if min(summary['splits']['test']['half_flat_notes'],summary['splits']['test']['half_sharp_notes'])<100:
        raise ValueError('Test class-count requirement failed')
    pages={s:{r['page'] for r in rows if r['split']==s} for s in ('train','validation','test')}
    assert not (pages['train'] & pages['test'] or pages['train'] & pages['validation'] or pages['test'] & pages['validation'])
    assert not any(abs(a-b)<=1 for a in pages['train'] for b in pages['test']|pages['validation'])
    hashes=defaultdict(set)
    for s in ('train','validation','test'):
        for image in (OUT/s).glob('*.png'):hashes[hashlib.sha256(image.read_bytes()).hexdigest()].add(s)
    collisions=sum(len(s)>1 for s in hashes.values())
    summary['cross_split_identical_images']=collisions
    if collisions:raise ValueError('Identical images cross splits')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (OUT/'staffs.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
