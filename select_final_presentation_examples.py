#!/usr/bin/env python3
"""Save actual final test examples for a later presentation; no inference."""
from pathlib import Path
from difflib import SequenceMatcher
import json
ROOT=Path(__file__).resolve().parent;EXP=ROOT/'exp 4'
new=json.loads((EXP/'final_test/trained_model.json').read_text())['staffs']
old={s['image']:s for s in json.loads((EXP/'final_test/original_model.json').read_text())['staffs']}
examples={};errors=[]

def alignment(a,b,key=lambda x:x):
 mapping={}
 for block in SequenceMatcher(None,[key(x) for x in a],[key(x) for x in b],autojunk=False).get_matching_blocks():
  for j in range(block.size):mapping[block.a+j]=block.b+j
 return mapping

def pick(candidates):
 chosen=[];seen=set()
 for c in candidates:
  family=Path(c['image']).stem.split('_final_')[0].split('_key_')[0]
  if family in seen:continue
  chosen.append(c);seen.add(family)
  if len(chosen)==4:return chosen
 for c in candidates:
  if len(chosen)==4:break
  if c not in chosen:chosen.append(c)
 return chosen

for marker,name in [('hb','half_flat_notes'),('h#','half_sharp_notes')]:
 candidates=[]
 for s in new:
  if len(s['reference'])<8:continue
  ref=s['reference'];pred=s['predicted'];before=old[s['image']]['predicted'];matches=alignment(ref,pred);previous=alignment(ref,before,key=lambda n:tuple(n.split()[:2]))
  for ri,pi in matches.items():
   if ref[ri].split()[2]!=marker:continue
   original=before[previous[ri]] if ri in previous else None
   candidates.append({'image':s['image'],'reference_position':ri+1,'predicted_position':pi+1,'reference':ref[ri],'final_prediction':pred[pi],'starting_experiment_3_prediction':original,'improved_from_baseline':original!=ref[ri]})
   break
 candidates.sort(key=lambda c:(not c['improved_from_baseline'],Path(c['image']).name))
 examples[name]=pick(candidates)
for marker,name in [('hb','half_flat_keys'),('h#','half_sharp_keys')]:
 candidates=[]
 for s in new:
  if len(s['reference'])<8:continue
  if s['key_signature_exact'] and any(marker in k for k in s['reference_key_signatures']):candidates.append({'image':s['image'],'reference':s['reference_key_signatures'],'final_prediction':s['predicted_key_signatures'],'starting_experiment_3_prediction':old[s['image']]['predicted_key_signatures']})
 bytype={}
 for c in candidates:bytype.setdefault(tuple(c['reference']),c)
 diverse=list(bytype.values());selected=diverse[:4]
 for c in candidates:
  if len(selected)>=4:break
  if c not in selected:selected.append(c)
 examples[name]=selected
for s in new:
 if not s['key_signature_exact'] and any('hb' in k or 'h#' in k for k in s['reference_key_signatures']):errors.append({'image':s['image'],'reference_key':s['reference_key_signatures'],'predicted_key':s['predicted_key_signatures']})
diverse_errors=[];seen_errors=set()
for e in errors:
 signature=(tuple(e['reference_key']),tuple(e['predicted_key']))
 if signature not in seen_errors:diverse_errors.append(e);seen_errors.add(signature)
errors=diverse_errors+[e for e in errors if e not in diverse_errors]
assert all(len(v)==4 for v in examples.values()),{k:len(v) for k,v in examples.items()}
p=ROOT/'presentation/assets/experiment_4';p.mkdir(parents=True,exist_ok=True)
(p/'test_example_manifest.json').write_text(json.dumps({'scope':'Final expanded held-out test; examples selected after final checkpoint selection.','comparison_baseline':'Experiment-3 saved model, not original pretrained weights.','successes':examples,'key_failures':errors[:16],'note':'Correct selected notes or keys do not certify the entire staff.'},indent=2)+'\n')
print('Saved four successful test examples for each of the four variables, plus available key failures.')
