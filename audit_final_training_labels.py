#!/usr/bin/env python3
"""Check stratified existing references before preparing continued fine-tuning."""
import os
os.environ['HOMR_MICROTONAL_KEYS']='1'
from pathlib import Path
import json,random
import xml.etree.ElementTree as ET
from collections import defaultdict,Counter
from staff_tokens import staff_tokens
from training.transformer.training_vocabulary import token_lines_to_str
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'exp 4';OUT.mkdir(exist_ok=True)
rows=defaultdict(list)
for split in ['train','validation','test']:
 for line in (ROOT/f'staff_dataset_arabic_large_2/{split}.txt').read_text().splitlines():
  image,tokens=line.split(',');keys=[l.split()[0] for l in Path(tokens).read_text().splitlines() if l.startswith('keySignature_')]
  for key in keys:
   if 'hb' in key or 'h#' in key:rows[(split,key)].append((image,tokens))
rng=random.Random(20261128);chosen={}
for (split,key),members in sorted(rows.items()):
 for image,tokens in rng.sample(members,min(2,len(members))):chosen[image]=(split,tokens)
results=[]
for image,(split,tokens) in chosen.items():
 xml=Path(tokens).with_suffix('.musicxml');root=ET.parse(xml).getroot();symbols=staff_tokens(xml)
 item={'image':image,'split':split,'label':str(xml),'token_roundtrip_equal':token_lines_to_str(symbols).strip()==Path(tokens).read_text().strip(),'key_context_checks':0,'issues':[]}
 for part in root.findall('part'):
  keymap={}
  for measure in part.findall('measure'):
   accidental_state={}
   for node in measure:
    if node.tag=='attributes':
     for key in node.findall('key'):
      keymap={}
      if key.find('fifths') is not None:
       fifths=int(key.findtext('fifths'));order='FCGDAEB' if fifths>0 else 'BEADGCF'
       keymap={step:(1 if fifths>0 else -1) for step in order[:abs(fifths)]}
      else:keymap=dict(zip([e.text for e in key.findall('key-step')],[float(e.text) for e in key.findall('key-alter')]))
    elif node.tag=='note' and node.find('pitch') is not None and node.find('grace') is None:
     pitch=node.find('pitch');step=pitch.findtext('step');octave=pitch.findtext('octave');value=float(pitch.findtext('alter') or 0)
     acc=node.find('accidental');position=(step,octave)
     if acc is not None:accidental_state[position]=value
     elif not any(t.get('type')=='stop' for t in node.findall('tie')):
      expected=accidental_state.get(position,keymap.get(step,0));item['key_context_checks']+=1
      # Various MusicXML producers encode quarter flats as -0.44 or -0.5.
      def category(x):return 'hb' if -1<x<0 else 'h#' if 0<x<1 else x
      if category(value)!=category(expected):item['issues'].append({'measure':measure.get('number'),'pitch':step+octave,'xml_alter':value,'key_or_measure_expected':expected})
 results.append(item)
summary={'sample_staffs':len(results),'token_roundtrip_failures':sum(not r['token_roundtrip_equal'] for r in results),'key_context_note_checks':sum(r['key_context_checks'] for r in results),'key_context_flags':sum(len(r['issues']) for r in results),'method':'At most two images per available microtonal key type and split; regenerate tokens from XML, then independently compare pitch alterations against key context and explicit within-measure accidentals. Tied continuations skipped. Context flags require review and can reflect courtesy/implicit cancellation or multi-voice conventions. This is not independent human ground truth.'}
(OUT/'source_label_audit.json').write_text(json.dumps({'summary':summary,'staffs':results},indent=2)+'\n')
# Prefix contact sheets retain actual image pixels for visual review.
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
preview=OUT/'label_review';preview.mkdir(exist_ok=True)
for batch in range(0,len(results),12):
 sheet=Image.new('RGB',(1200,4*180),'white');draw=ImageDraw.Draw(sheet)
 for i,item in enumerate(results[batch:batch+12]):
  x=i%3*400;y=i//3*180;image=Image.open(item['image']).convert('RGB');image=image.crop((0,0,min(image.width,480),image.height));image.thumbnail((385,130));sheet.paste(image,(x,y+43))
  keys=[l.split()[0].removeprefix('keySignature_') for l in Path(item['label']).with_suffix('.tokens').read_text().splitlines() if l.startswith('keySignature_')]
  draw.text((x+3,y+3),item['split']+' / '+','.join(keys),font=font,fill='black');draw.text((x+3,y+22),Path(item['image']).stem.split('system_')[-1],font=font,fill='black')
 sheet.save(preview/f'keys_{batch//12+1:02}.png')
print(json.dumps(summary,indent=2))
