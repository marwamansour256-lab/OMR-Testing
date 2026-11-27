"""Saved greedy recognition evaluation used for final-run selection and reporting."""
import csv,json,os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
from pathlib import Path
from collections import Counter,defaultdict
from difflib import SequenceMatcher
import torch
from staff_predict import notes,compare
from homr.staff_parsing import add_image_into_tr_omr_canvas
from training.transformer.image_utils import read_image_to_ndarray,prepare_for_tensor,ndarray_to_tensor,pad_to_3_dims
from training.transformer.training_vocabulary import read_tokens


def ratio(a,b):return a/b if b else 0.0

def evaluate_model(model,index,out=None,label='',checkpoint='',progress=100):
 was_training=model.training;model.eval();device=next(model.parameters()).device
 staffs=[];totals=Counter();confusion=Counter();key_types=defaultdict(Counter)
 lines=Path(index).read_text().splitlines()
 with torch.no_grad():
  for i,line in enumerate(lines,1):
   image,tokens=line.split(',');ref_symbols=read_tokens(tokens)
   img=add_image_into_tr_omr_canvas(read_image_to_ndarray(image))
   x=pad_to_3_dims(ndarray_to_tensor(prepare_for_tensor(img))).unsqueeze(0).to(device)
   predicted=model.generate(x)
   ref,pred=notes(ref_symbols),notes(predicted)
   ref_keys=[s.rhythm for s in ref_symbols if s.rhythm.startswith('keySignature')]
   pred_keys=[s.rhythm for s in predicted if s.rhythm.startswith('keySignature')]
   exact=ref_keys==pred_keys;micro=[k for k in ref_keys if 'hb' in k or 'h#' in k]
   totals.update(key_staffs=1,key_exact=int(exact),micro_key_staffs=int(bool(micro)),micro_key_exact=int(bool(micro) and exact))
   for key in set(micro):key_types[key].update(staffs=1,exact=int(exact))
   for marker,prefix in [('hb','half_flat_key'),('h#','half_sharp_key')]:
    if any(marker in k for k in ref_keys):totals.update({prefix+'_staffs':1,prefix+'_exact':int(exact)})
   comparison=compare(ref,pred);stats=Counter(ref_notes=len(ref),pred_notes=len(pred),complete=comparison['complete'])
   for r,p,_ in comparison['pairs']:
    confusion[(r,p)]+=1
    for t in ['hb','h#']:
     stats[t+'_tp']+=r==t and p==t;stats[t+'_fn']+=r==t and p!=t;stats[t+'_fp']+=r!=t and p==t
   for t in ['hb','h#']:
    stats[t+'_ref']=sum(n[2]==t for n in ref);stats[t+'_pred']=sum(n[2]==t for n in pred)
   totals['ordinary_ref']+=sum(n[2] not in ['hb','h#'] for n in ref)
   for block in SequenceMatcher(None,ref,pred,autojunk=False).get_matching_blocks():
    totals['ordinary_complete']+=sum(ref[block.a+k][2] not in ['hb','h#'] for k in range(block.size))
   totals.update(stats)
   key_symbols=[s for s in predicted if s.rhythm.startswith('keySignature')]
   staffs.append({'image':image,'tokens':tokens,**stats,'reference_key_signatures':ref_keys,'predicted_key_signatures':pred_keys,'predicted_key_symbols':[str(s) for s in key_symbols],'predicted_key_symbols_valid':all(s.is_valid() for s in key_symbols),'key_signature_exact':exact,'reference':[' '.join(n) for n in ref],'predicted':[' '.join(n) for n in pred],'accidental_pairs':[f'{p[2]}: {p[0]} -> {p[1]}' for p in comparison['pairs'] if p[0]!=p[1]]})
   if progress and (i%progress==0 or i==len(lines)):print(f'{label}: evaluated {i}/{len(lines)}',flush=True)
 summary={'label':label,'checkpoint':checkpoint,'index':str(index),'staffs':len(staffs),'complete_note_recall':ratio(totals['complete'],totals['ref_notes']),'complete_note_precision':ratio(totals['complete'],totals['pred_notes']),'ordinary_complete_note_recall':ratio(totals['ordinary_complete'],totals['ordinary_ref'])}
 keys={'staffs':totals['key_staffs'],'exact':totals['key_exact'],'accuracy':ratio(totals['key_exact'],totals['key_staffs']),'microtonal_staffs':totals['micro_key_staffs'],'microtonal_exact':totals['micro_key_exact'],'microtonal_accuracy':ratio(totals['micro_key_exact'],totals['micro_key_staffs']),'per_type':{k:{**dict(v),'accuracy':ratio(v['exact'],v['staffs'])} for k,v in sorted(key_types.items())}}
 keys['microtonal_macro_accuracy']=sum(v['accuracy'] for v in keys['per_type'].values())/max(1,len(keys['per_type']))
 for prefix in ['half_flat_key','half_sharp_key']:keys[prefix]={'staffs':totals[prefix+'_staffs'],'exact':totals[prefix+'_exact'],'accuracy':ratio(totals[prefix+'_exact'],totals[prefix+'_staffs'])}
 summary['key_signatures']=keys
 for t in ['hb','h#']:
  v={'reference_notes':totals[t+'_ref'],'predicted_notes':totals[t+'_pred'],'correct':totals[t+'_tp'],'recall':ratio(totals[t+'_tp'],totals[t+'_ref']),'precision':ratio(totals[t+'_tp'],totals[t+'_pred'])}
  v['f1']=ratio(2*v['precision']*v['recall'],v['precision']+v['recall']);summary[t]=v
 summary['accidental_confusion']={f'{r} -> {p}':n for (r,p),n in sorted(confusion.items()) if r!=p}
 summary['balanced_selection_score']=(summary['hb']['f1']+summary['h#']['f1']+keys['microtonal_macro_accuracy']+summary['complete_note_recall'])/4
 if out:
  out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);out.with_suffix('.json').write_text(json.dumps({'summary':summary,'staffs':staffs},indent=1)+'\n')
  fields=['image','ref_notes','pred_notes','complete','hb_ref','hb_tp','hb_fp','h#_ref','h#_tp','h#_fp','reference_key_signatures','predicted_key_signatures','key_signature_exact']
  with out.with_suffix('.csv').open('w',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(staffs)
 model.train(was_training)
 return summary

if __name__=='__main__':
 import argparse,os
 os.environ.update(HOMR_MICROTONAL_KEYS='1',HF_HUB_OFFLINE='1')
 from homr.transformer.configs import Config
 from training.architecture.transformer.tromr_arch import load_model
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--index',required=True);parser.add_argument('--checkpoint',required=True);parser.add_argument('--out',required=True);parser.add_argument('--label',default='')
 parser.add_argument('--workers',type=int,default=2)
 args=parser.parse_args();torch.set_num_threads(4);checkpoint=str(Path(args.checkpoint).resolve())
 if args.workers==1:
  config=Config();config.filepaths.checkpoint=checkpoint;model=load_model(config);summary=evaluate_model(model,args.index,args.out,args.label,checkpoint)
 else:
  from final_evaluation_parallel import parallel_evaluate
  summary=parallel_evaluate(args.index,checkpoint,args.out,args.label,args.workers)
 print(json.dumps(summary,indent=2),flush=True)
