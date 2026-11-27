"""Parallel independent single-image greedy evaluations; model decoding is unchanged."""
from pathlib import Path
from collections import Counter,defaultdict
from difflib import SequenceMatcher
from concurrent.futures import ProcessPoolExecutor
import multiprocessing,tempfile,json,csv


def summarize_staffs(staffs,label,index,checkpoint):
 from evaluate_final_model import ratio
 from staff_predict import compare
 totals=Counter();confusion=Counter();types=defaultdict(Counter)
 for s in staffs:
  ref=[tuple(n.split()) for n in s['reference']];pred=[tuple(n.split()) for n in s['predicted']]
  ref_keys=s['reference_key_signatures'];exact=s['key_signature_exact'];micro=[k for k in ref_keys if 'hb' in k or 'h#' in k]
  totals.update(key_staffs=1,key_exact=int(exact),micro_key_staffs=int(bool(micro)),micro_key_exact=int(bool(micro) and exact))
  for k in set(micro):types[k].update(staffs=1,exact=int(exact))
  for marker,prefix in [('hb','half_flat_key'),('h#','half_sharp_key')]:
   if any(marker in k for k in ref_keys):totals.update({prefix+'_staffs':1,prefix+'_exact':int(exact)})
  for field in ['ref_notes','pred_notes','complete','hb_ref','hb_pred','hb_tp','h#_ref','h#_pred','h#_tp']:totals[field]+=s.get(field,0)
  for r,p,_ in compare(ref,pred)['pairs']:confusion[(r,p)]+=1
  totals['ordinary_ref']+=sum(n[2] not in ['hb','h#'] for n in ref)
  for b in SequenceMatcher(None,ref,pred,autojunk=False).get_matching_blocks():totals['ordinary_complete']+=sum(ref[b.a+j][2] not in ['hb','h#'] for j in range(b.size))
 summary={'label':label,'checkpoint':checkpoint,'index':str(index),'staffs':len(staffs),'complete_note_recall':ratio(totals['complete'],totals['ref_notes']),'complete_note_precision':ratio(totals['complete'],totals['pred_notes']),'ordinary_complete_note_recall':ratio(totals['ordinary_complete'],totals['ordinary_ref'])}
 keys={'staffs':totals['key_staffs'],'exact':totals['key_exact'],'accuracy':ratio(totals['key_exact'],totals['key_staffs']),'microtonal_staffs':totals['micro_key_staffs'],'microtonal_exact':totals['micro_key_exact'],'microtonal_accuracy':ratio(totals['micro_key_exact'],totals['micro_key_staffs']),'per_type':{k:{**dict(v),'accuracy':ratio(v['exact'],v['staffs'])} for k,v in sorted(types.items())}}
 keys['microtonal_macro_accuracy']=sum(v['accuracy'] for v in keys['per_type'].values())/max(1,len(keys['per_type']))
 for prefix in ['half_flat_key','half_sharp_key']:keys[prefix]={'staffs':totals[prefix+'_staffs'],'exact':totals[prefix+'_exact'],'accuracy':ratio(totals[prefix+'_exact'],totals[prefix+'_staffs'])}
 summary['key_signatures']=keys
 for marker in ['hb','h#']:
  v={'reference_notes':totals[marker+'_ref'],'predicted_notes':totals[marker+'_pred'],'correct':totals[marker+'_tp'],'recall':ratio(totals[marker+'_tp'],totals[marker+'_ref']),'precision':ratio(totals[marker+'_tp'],totals[marker+'_pred'])};v['f1']=ratio(2*v['precision']*v['recall'],v['precision']+v['recall']);summary[marker]=v
 summary['accidental_confusion']={f'{r} -> {p}':n for (r,p),n in sorted(confusion.items()) if r!=p}
 summary['balanced_selection_score']=(summary['hb']['f1']+summary['h#']['f1']+keys['microtonal_macro_accuracy']+summary['complete_note_recall'])/4
 return summary


def worker(task):
 import torch
 from homr.transformer.configs import Config
 from training.architecture.transformer.tromr_arch import load_model
 from evaluate_final_model import evaluate_model
 index,out,checkpoint,label=task;torch.set_num_threads(4);config=Config();config.filepaths.checkpoint=checkpoint
 m=load_model(config);evaluate_model(m,index,out,label,checkpoint);return str(Path(out).with_suffix('.json'))


def parallel_evaluate(index,checkpoint,out,label,workers=2):
 import os
 os.environ.update(HOMR_MICROTONAL_KEYS='1',HF_HUB_OFFLINE='1')
 lines=Path(index).read_text().splitlines();staffs=[]
 with tempfile.TemporaryDirectory(prefix='omr_final_eval_') as tmp:
  tasks=[];size=(len(lines)+workers-1)//workers
  for n,offset in enumerate(range(0,len(lines),size)):
   part=Path(tmp)/f'part_{n}.txt';part.write_text('\n'.join(lines[offset:offset+size])+'\n')
   tasks.append((str(part),str(Path(tmp)/f'predictions_{n}'),checkpoint,label+f' [part {n+1}/{workers}]'))
  with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
   for file in pool.map(worker,tasks):staffs.extend(json.loads(Path(file).read_text())['staffs'])
 assert [s['image'] for s in staffs]==[l.split(',')[0] for l in lines]
 summary=summarize_staffs(staffs,label,index,checkpoint);out=Path(out);out.parent.mkdir(exist_ok=True,parents=True)
 out.with_suffix('.json').write_text(json.dumps({'summary':summary,'staffs':staffs},indent=1)+'\n')
 fields=['image','ref_notes','pred_notes','complete','hb_ref','hb_tp','hb_fp','h#_ref','h#_tp','h#_fp','reference_key_signatures','predicted_key_signatures','key_signature_exact']
 with out.with_suffix('.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(staffs)
 return summary
