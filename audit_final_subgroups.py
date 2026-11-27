#!/usr/bin/env python3
"""Report retained source-image and generated-variant test performance separately."""
import json
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parent
EXP=ROOT/'exp 4'
meta={r['id']:r for r in json.loads((ROOT/'staff_dataset_arabic_large_3/staffs.json').read_text())}

def ratio(a,b):return a/b if b else None

def summarise(staffs):
 t=Counter();types=defaultdict(Counter)
 for s in staffs:
  t.update({k:s.get(k,0) for k in ['ref_notes','pred_notes','complete','hb_ref','hb_pred','hb_tp','h#_ref','h#_pred','h#_tp']})
  micro=[k for k in s['reference_key_signatures'] if 'hb' in k or 'h#' in k]
  if micro:t.update(micro_key_staffs=1,micro_key_exact=int(s['key_signature_exact']))
  for k in set(micro):types[k].update(staffs=1,exact=int(s['key_signature_exact']))
 result={'images':len(staffs),'complete_note_recall':ratio(t['complete'],t['ref_notes']),'complete_note_precision':ratio(t['complete'],t['pred_notes']),'microtonal_keys':{'staffs':t['micro_key_staffs'],'exact':t['micro_key_exact'],'accuracy':ratio(t['micro_key_exact'],t['micro_key_staffs']),'per_type':{k:{**dict(v),'accuracy':ratio(v['exact'],v['staffs'])} for k,v in sorted(types.items())}}}
 for marker in ['hb','h#']:result[marker]={'reference_notes':t[marker+'_ref'],'predicted_notes':t[marker+'_pred'],'correct':t[marker+'_tp'],'recall':ratio(t[marker+'_tp'],t[marker+'_ref']),'precision':ratio(t[marker+'_tp'],t[marker+'_pred'])}
 result['invalid_key_field_staffs']=sum(not s['predicted_key_symbols_valid'] for s in staffs)
 return result

result={'scope':'Expanded final test, separated by source-image versus generated-variant status','limitations':'Retained source images means retained experiment-3 images, including its 17 synthetic half-sharp-key test staves and re-rendered cancellation repairs. Generated variants share source melodies; neither group is a fresh independently collected music corpus.','groups':{}}
for name,path in [('starting_experiment_3','original_model.json'),('final_model','trained_model.json')]:
 rows=json.loads((EXP/'final_test'/path).read_text())['staffs']
 groups=defaultdict(list)
 for r in rows:
  group='generated_variants' if meta[Path(r['image']).stem]['kind']=='generated' else 'retained_source_images'
  groups[group].append(r)
 for group,staffs in groups.items():result['groups'].setdefault(group,{})[name]=summarise(staffs)
(EXP/'final_test/source_vs_generated.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
