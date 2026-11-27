#!/usr/bin/env python3
"""Expand experiment-3 splits with clean, source-linked MusicXML variants.

Counts are images containing each category, not note occurrences. Existing files
are copied to a new dataset, never edited in place. Changes to ambiguous source
images add explicit cancellation signs and re-render, retaining their pitches.
"""
import os
os.environ['HOMR_MICROTONAL_KEYS']='1'
import argparse,copy,hashlib,json,random,shutil,subprocess
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import xml.etree.ElementTree as ET
from staff_tokens import staff_tokens
from staff_dataset import crop_staff
from split_and_balance_staff import note_signature
from training.transformer.training_vocabulary import token_lines_to_str,max_ledger_lines
from homr.microtonal_keys import key_entries,key_token
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'staff_dataset_arabic_large_2';OUT=ROOT/'staff_dataset_arabic_large_3'
WORK=OUT/'_render';EXP=ROOT/'exp 4';SEED=20261128
HF=['Bhb_Ehb','Bb_Ehb','Bhb','Bhb_Eb','Ehb','Bb_Ehb_Ab','Ehb_Fhb','Bhb_Ehb_Ab','Bhb_Ghb_Fhb']
HS=[s+'h#' for s in 'CDEFGAB']
TARGETS={'train':1700,'validation':250,'test':500}
SIGN={-.44:'slash-flat',.5:'quarter-sharp',-1:'flat',1:'sharp',0:'natural'}

def save(path,data):
 path.write_text(json.dumps(data,indent=2)+'\n')

def set_alter(note,value):
 pitch=note.find('pitch');old=pitch.find('alter')
 if old is not None:pitch.remove(old)
 if value:
  alter=ET.Element('alter');alter.text=str(value);pitch.insert(1,alter)

def set_sign(note,value):
 for old in note.findall('accidental'):note.remove(old)
 sign=ET.Element('accidental');sign.text=SIGN[value]
 if value==0:sign.set('cautionary','yes');sign.set('parentheses','no')
 after=[i for i,e in enumerate(note) if e.tag in ('type','dot')]
 note.insert(after[-1]+1 if after else len(note),sign)

def keys_in(root):
 result=[]
 for key in root.findall('.//key'):
  if key.find('fifths') is not None:result.append('keySignature_'+key.findtext('fifths'))
  else:result.append(key_token(zip([e.text for e in key.findall('key-step')],[e.text for e in key.findall('key-alter')])))
 return result

def key_map(key):
 if key.find('fifths') is not None:
  f=int(key.findtext('fifths'));return {s:1 if f>0 else -1 for s in ('FCGDAEB' if f>0 else 'BEADGCF')[:abs(f)]}
 return dict(zip([e.text for e in key.findall('key-step')],[float(e.text) for e in key.findall('key-alter')]))

def explicit_cancellations(root):
 """Preserve recorded absolute pitches; make inconsistent implicit signs visible."""
 changed=[]
 for part in root.findall('part'):
  active={}
  for measure in part.findall('measure'):
   state={}
   for node in measure:
    if node.tag=='attributes':
     for key in node.findall('key'):active=key_map(key)
    elif node.tag=='note' and node.find('pitch') is not None and node.find('grace') is None:
     step=node.findtext('pitch/step');octave=node.findtext('pitch/octave');pos=(step,octave)
     value=float(node.findtext('pitch/alter') or 0);expected=state.get(pos,active.get(step,0))
     if node.find('accidental') is not None:state[pos]=value
     elif not any(t.get('type')=='stop' for t in node.findall('tie')) and value!=expected and (0<abs(value)<1 or 0<abs(expected)<1):
      if value not in SIGN:raise ValueError('Unsupported implicit alteration')
      set_sign(node,value);state[pos]=value
      changed.append({'measure':measure.get('number'),'pitch':step+octave,'preserved_alter':value,'context_alter':expected})
 return changed

def canonical_root(path):
 root=ET.parse(path).getroot()
 for measure in root.findall('.//measure'):
  for p in measure.findall('print'):measure.remove(p)
 return root

def counts(symbols):
 note=[s for s in symbols if s.rhythm.startswith('note')]
 keys=[s.rhythm for s in symbols if s.rhythm.startswith('keySignature')]
 return {'half_flat_note_images':int(any(s.lift=='hb' for s in note)),
         'half_sharp_note_images':int(any(s.lift=='h#' for s in note)),
         'half_flat_key_images':int(any('hb' in k for k in keys)),
         'half_sharp_key_images':int(any('h#' in k for k in keys)),
         'half_flat_notes':sum(s.lift=='hb' for s in note),
         'half_sharp_notes':sum(s.lift=='h#' for s in note)}

def eligible(root):
 notes=root.findall('.//note');pitched=[n for n in notes if n.find('pitch') is not None]
 return (8<=len(pitched)<=48 and len(root.findall('part'))==1 and
         not any(n.find(tag) is not None for n in notes for tag in ['tie','grace','chord']) and
         len({n.findtext('voice') or '1' for n in notes})==1 and
         len(root.findall('.//key'))==1)

def move_step(note,step):
 pitch=note.find('pitch');oldstep=pitch.findtext('step');octave=int(pitch.findtext('octave'))
 old=octave*7+'CDEFGAB'.index(oldstep)
 target=min([(o*7+'CDEFGAB'.index(step),o) for o in [octave-1,octave,octave+1]],key=lambda x:abs(x[0]-old))
 pitch.find('step').text=step;pitch.find('octave').text=str(target[1])

def variant(path,key,seed):
 root=canonical_root(path);rng=random.Random(seed);entries=key_entries('keySignature_'+key);km={s:v for s,v,_ in entries}
 for attributes in root.findall('.//attributes'):
  for old in attributes.findall('key'):attributes.remove(old)
 first=root.find('part/measure');attributes=first.find('attributes')
 if attributes is None:attributes=ET.Element('attributes');first.insert(0,attributes)
 new=ET.Element('key')
 for step,value,sign in entries:
  ET.SubElement(new,'key-step').text=step;ET.SubElement(new,'key-alter').text=str(value);ET.SubElement(new,'key-accidental').text=sign
 attributes.insert(1 if attributes.find('divisions') is not None else 0,new)
 notes=[n for n in root.findall('.//note') if n.find('pitch') is not None]
 for n in notes:
  for a in n.findall('accidental'):n.remove(a)
 slots=rng.sample(range(len(notes)),6)
 microsteps=[s for s,v,_ in entries if -1<v<0 or 0<v<1]
 move_step(notes[slots[0]],rng.choice(microsteps))
 # Explicit signs cover both microtonal classes and ordinary confusable signs.
 explicit={slots[1]:-.44,slots[2]:.5,slots[3]:-1,slots[4]:1,slots[5]:0}
 for measure in root.findall('part/measure'):
  state={}
  for n in measure.findall('note'):
   if n.find('pitch') is None:continue
   idx=next(i for i,p in enumerate(notes) if p is n)
   step=n.findtext('pitch/step');octave=n.findtext('pitch/octave');pos=(step,octave)
   value=explicit.get(idx,state.get(pos,km.get(step,0)))
   set_alter(n,value)
   if idx in explicit:set_sign(n,value);state[pos]=value
 # Tiny source-layout variation is clean engraving, not pixel distortion.
 for measure in root.findall('.//measure'):
  measure.attrib.pop('width',None)
  for n in measure.findall('note'):
   n.attrib.pop('default-x',None);n.attrib.pop('default-y',None)
 return root

def render_record(record):
 sid=record['id'];folder=WORK/sid;folder.mkdir(exist_ok=True)
 input_path=folder/'source.musicxml';export=folder/'reference.musicxml'
 if not input_path.exists():
  if record['kind']=='original_repair':root=canonical_root(Path(record['parent_xml']));explicit_cancellations(root)
  else:root=variant(Path(record['parent_xml']),record['key'],record['seed'])
  ET.ElementTree(root).write(input_path,encoding='utf-8',xml_declaration=True)
 job=folder/'job.json';save(job,[{'in':str(input_path),'out':[str(folder/'page.png'),str(export)]}])
 pages=list(folder.glob('page-*.png'))
 if not pages or not export.exists():
  with (folder/'renderer.log').open('w') as log:
   r=subprocess.run(['mscore','-r','180','-j',str(job)],env={**os.environ,'QT_QPA_PLATFORM':'offscreen','XDG_CONFIG_HOME':str(folder/'qt_config')},stdout=log,stderr=subprocess.STDOUT,timeout=120)
  pages=list(folder.glob('page-*.png'))
 if len(pages)!=1 or not export.exists():raise ValueError('Expected exactly one rendered page and one XML reference')
 if note_signature(input_path)!=note_signature(export):raise ValueError('Renderer changed recorded pitches or durations')
 syms=staff_tokens(export)
 if max_ledger_lines(syms)>5:raise ValueError('Ledger-line limit')
 if record['kind']=='generated':
  c=counts(syms)
  if not all(c[k] for k in ['half_flat_note_images','half_sharp_note_images']):raise ValueError('Both microtonal note classes required')
  if keys_in(ET.parse(export).getroot())!=['keySignature_'+record['key']]:raise ValueError('Key signature changed during export')
 corrected=explicit_cancellations(copy.deepcopy(ET.parse(export).getroot()))
 if corrected:raise ValueError('Export has unexplained accidental context: '+str(corrected[:2]))
 target=OUT/record['split'];image=target/(sid+'.png')
 if crop_staff(pages[0],image)[0]!=1:raise ValueError('Not a single staff')
 shutil.copy2(export,target/(sid+'.musicxml'));(target/(sid+'.tokens')).write_text(token_lines_to_str(syms)+'\n')
 return {**record,'counts':counts(syms),'image_sha256':hashlib.sha256(image.read_bytes()).hexdigest(),'status':'ready'}

def render_batch(records):
    jobs=[]
    for record in records:
        folder=WORK/record['id'];folder.mkdir(exist_ok=True)
        source=folder/'source.musicxml';export=folder/'reference.musicxml'
        if export.exists() and list(folder.glob('page-*.png')):continue
        if not source.exists():
            if record['kind']=='original_repair':
                root=canonical_root(Path(record['parent_xml']));explicit_cancellations(root)
            else:root=variant(Path(record['parent_xml']),record['key'],record['seed'])
            ET.ElementTree(root).write(source,encoding='utf-8',xml_declaration=True)
        jobs.append({'in':str(source),'out':[str(folder/'page.png'),str(export)]})
    if jobs:
        batch=WORK/('_batch_'+records[0]['id']);batch.mkdir(exist_ok=True)
        job=batch/'jobs.json';save(job,jobs)
        with (batch/'renderer.log').open('w') as log:
            subprocess.run(['mscore','-r','180','-j',str(job)],env={**os.environ,'QT_QPA_PLATFORM':'offscreen','XDG_CONFIG_HOME':str(batch/'qt_config')},stdout=log,stderr=subprocess.STDOUT,timeout=1200)
    result=[]
    for record in records:
        try:result.append((render_record(record),None))
        except Exception as error:result.append((record,str(error)))
    return result

def plan():
 OUT.mkdir(exist_ok=True);WORK.mkdir(exist_ok=True);records=[];templates=defaultdict(list)
 for split,target in TARGETS.items():
  folder=OUT/split;folder.mkdir(exist_ok=True);key_counts=Counter();image_counts=Counter()
  for line in (SRC/(split+'.txt')).read_text().splitlines():
   image,tokens=line.split(',');sid=Path(image).stem;xml=Path(tokens).with_suffix('.musicxml');root=ET.parse(xml).getroot();symbols=staff_tokens(xml)
   cc=counts(symbols);image_counts.update(cc);key_counts.update(k.removeprefix('keySignature_') for k in keys_in(root))
   fixes=explicit_cancellations(copy.deepcopy(root))
   rec={'id':sid,'split':split,'parent':sid,'parent_xml':str(xml),'kind':'original_repair' if fixes else 'original','repairs':fixes}
   if not fixes:
    for ext in ['png','tokens','musicxml']:shutil.copy2(Path(image).with_suffix('.'+ext),folder/(sid+'.'+ext))
    rec.update(status='ready',counts=cc,image_sha256=hashlib.sha256((folder/(sid+'.png')).read_bytes()).hexdigest())
   records.append(rec)
   if eligible(root):templates[split].append((sid,str(xml)))
  if not templates[split]:raise ValueError('No eligible source templates for '+split)
  random.Random(SEED+target).shuffle(templates[split]);j=0
  for marker,keys,column in [('hf',HF,'half_flat_key_images'),('hs',HS,'half_sharp_key_images')]:
   amount=max(0,target-image_counts[column])
   for i in range(amount):
    key=min(keys,key=lambda k:(key_counts[k],k));key_counts[key]+=1
    parent,xml=templates[split][j%len(templates[split])];j+=1
    sid=f'{parent}_final_{marker}_{i:04d}'
    records.append({'id':sid,'split':split,'parent':parent,'parent_xml':xml,'kind':'generated','key':key,'seed':SEED+target*100000+j,'status':'planned'})
 save(OUT/'plan.json',{'targets_images_per_category':TARGETS,'seed':SEED,'records':records,'validation_rationale':'250 images per category gives a substantial validation denominator while reserving 500 per category for the final comparison; original source assignments are retained.','notes':'Synthetic variants share original source content and are not independent new musical works.'})
 print('Planned:',dict(Counter((r['split'],r['kind']) for r in records)),flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['plan','pilot','render','verify'],required=True);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
 if args.stage=='plan':
  if (OUT/'plan.json').exists():raise ValueError('Plan already exists; will not overwrite')
  plan();return
 document=json.loads((OUT/'plan.json').read_text());records=document['records'];cache=OUT/'accepted.jsonl';accepted={}
 if cache.exists():
  for line in cache.read_text().splitlines():
   if line.strip():r=json.loads(line);accepted[r['id']]=r
 records=[accepted.get(r['id'],r) for r in records]
 for r in records:r.setdefault('status','planned')
 if args.stage in ['pilot','render']:
  pending=[r for r in records if r['status']!='ready']
  if args.stage=='pilot':
   selected={}
   for r in pending:
    group=(r['kind'],r.get('key','repair'))
    if group not in selected:selected[group]=r
   pending=list(selected.values())
  failures=[]
  def safe(r):
   try:return render_record(r),None
   except Exception as e:return r,str(e)
  from itertools import chain
  with ThreadPoolExecutor(max_workers=args.workers) as pool,cache.open('a') as f:
   if args.stage=='render':
    batches=[pending[i:i+48] for i in range(0,len(pending),48)]
    outputs=chain.from_iterable(pool.map(render_batch,batches))
   else:outputs=pool.map(safe,pending)
   for i,(r,error) in enumerate(outputs,1):
    if error:failures.append({'id':r['id'],'reason':error})
    else:f.write(json.dumps(r)+'\n');f.flush()
    if i%25==0 or i==len(pending):print(f'Rendered {i}/{len(pending)}; failures {len(failures)}',flush=True)
  save(OUT/('pilot_failures.json' if args.stage=='pilot' else 'render_failures.json'),failures)
  if failures:print('Failures:',failures[:4],flush=True);raise SystemExit(1)
  return
 # Final verification is intentionally independent of the renderer acceptance path.
 summary={'targets_images_per_category':TARGETS,'splits':{},'original_source_splits_preserved':True,'source_composition_independence_verified':False,'generated_variants_are_independent_sources':False,'clean_images_only':True}
 hashes={};sources=defaultdict(set);pages=defaultdict(set);within_split_duplicates=[]
 for split,target in TARGETS.items():
  cc=Counter();keys=Counter();lines=[];mine=[r for r in records if r['split']==split]
  for r in mine:
   if r['status']!='ready':raise ValueError('Unfinished image '+r['id'])
   folder=OUT/split;xml=folder/(r['id']+'.musicxml');syms=staff_tokens(xml);token=folder/(r['id']+'.tokens');image=folder/(r['id']+'.png')
   assert token.read_text().strip()==token_lines_to_str(syms).strip()
   assert max_ledger_lines(syms)<=5
   cc.update(counts(syms));keys.update(s.rhythm for s in syms if s.rhythm.startswith('keySignature'))
   h=hashlib.sha256(image.read_bytes()).hexdigest()
   if h in hashes and hashes[h]!=split:raise ValueError('Cross-split exact duplicate: '+r['id'])
   if h in hashes:within_split_duplicates.append({'split':split,'id':r['id'],'generated':r['kind']=='generated'})
   hashes[h]=split;sources[r['parent']].add(split)
   import re
   match=re.search(r'-(\d{5})_([LR])',r['parent']);pages[split].add(match[1]+match[2])
   lines.append(str(image)+','+str(token)+'\n')
  for k in ['half_flat_note_images','half_sharp_note_images','half_flat_key_images','half_sharp_key_images']:
   assert cc[k]>=target,(split,k,cc[k],target)
  (OUT/(split+'.txt')).write_text(''.join(lines))
  summary['splits'][split]={'images':len(mine),**dict(cc),'key_signature_occurrences':dict(keys),'generated_images':sum(r['kind']=='generated' for r in mine),'repaired_original_images':sum(r['kind']=='original_repair' for r in mine)}
 assert all(len(s)==1 for s in sources.values())
 assert not (pages['train'] & pages['test'] or pages['train'] & pages['validation'] or pages['test'] & pages['validation'])
 assert not any(r['generated'] for r in within_split_duplicates),within_split_duplicates
 summary['within_split_duplicate_originals_retained']=within_split_duplicates
 summary['source_page_overlap']=0
 summary['total_images']=sum(s['images'] for s in summary['splits'].values());summary['cross_split_identical_images']=0
 save(OUT/'summary.json',summary);save(OUT/'staffs.json',records)
 print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
