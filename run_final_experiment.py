#!/usr/bin/env python3
"""Final approved continued fine-tuning and saved comparisons against experiment 3."""
from pathlib import Path
import json,subprocess,sys,os
ROOT=Path(__file__).resolve().parent;EXP=ROOT/'exp 4';DATA=ROOT/'staff_dataset_arabic_large_3'
ENV={**os.environ,'HOMR_MICROTONAL_KEYS':'1','HF_HUB_OFFLINE':'1','PYTHONPATH':str(ROOT/'homr_source')}

def status(**kwargs):
 p=EXP/'status.json';d=json.loads(p.read_text()) if p.exists() else {};d.update(kwargs);p.write_text(json.dumps(d,indent=2)+'\n')

def command(args,log):
 with Path(log).open('w') as f:
  result=subprocess.run([sys.executable,*args],cwd=ROOT,env=ENV,stdout=f,stderr=subprocess.STDOUT)
 if result.returncode:raise RuntimeError(f'Command failed ({result.returncode}); see {log}')

def main():
 try:
  summary=json.loads((DATA/'summary.json').read_text())
  if summary['total_images']<3500:raise ValueError('Expanded data not verified')
  status(status='starting_training',data_summary=summary,dataset_targets_resolved=True)
  command([str(ROOT/'train_final_continuation.py')],EXP/'train.log')
  for split in ['test','validation','train']:
   for trained in [False,True]:
    name=('final_test/trained_model' if trained else 'final_test/original_model') if split=='test' else ('02_train/after_'+split if trained else 'baseline/'+split)
    checkpoint=EXP/'run/best_model.pth' if trained else ROOT/'exp 3/run/best_model.pth'
    status(status='evaluating',current_evaluation=name)
    dest=EXP/name;dest.parent.mkdir(parents=True,exist_ok=True)
    command([str(ROOT/'evaluate_final_model.py'),'--index',str(DATA/(split+'.txt')),'--checkpoint',str(checkpoint),'--out',str(dest),'--label',split+': '+('final continued model' if trained else 'experiment 3 starting checkpoint')],dest.with_suffix('.log'))
  command([str(ROOT/'audit_test_duration.py'),'--experiment','exp 4'],EXP/'duration_audit.log')
  results={}
  for split,before,after in [('train','baseline/train','02_train/after_train'),('validation','baseline/validation','02_train/after_validation'),('test','final_test/original_model','final_test/trained_model')]:
   a=json.loads((EXP/(before+'.json')).read_text());b=json.loads((EXP/(after+'.json')).read_text())
   assert [(s['image'],s['reference']) for s in a['staffs']]==[(s['image'],s['reference']) for s in b['staffs']]
   results[split]={'starting_experiment_3':a['summary'],'final_model':b['summary']}
  selection=json.loads((EXP/'run/selected_checkpoint.json').read_text())
  result={'status':'complete','dataset':str(DATA),'data_summary':summary,'comparison':'Saved experiment-3 checkpoint versus continued final checkpoint on identical expanded references; final_test/original_model is the experiment-3 model, not the original pretrained model.','limitations':['Synthetic variants share source melodies and are not independent new scores.','Test material has informed prior method choices.','The final strategy changes data, training exposure and trainable layers together; individual causes cannot be isolated.','Some source images were re-rendered with explicit cancellations while retaining recorded pitches.'],'selected_checkpoint':selection,'results':results}
  (EXP/'results_summary.json').write_text(json.dumps(result,indent=2)+'\n')
  key_audit={'definition':'Exact equality of complete key-signature sequences per staff','baseline':results['test']['starting_experiment_3']['key_signatures'],'trained':results['test']['final_model']['key_signatures']}
  (EXP/'final_test/key_signature_audit.json').write_text(json.dumps(key_audit,indent=2)+'\n')
  notes=ROOT/'presentation/Dataset_Notes_For_Later.md'
  with notes.open('a') as f:
   f.write('\n### Final continuation experiment: completed results\n\n')
   f.write('Outputs are in `exp 4`. The starting comparison checkpoint is the saved experiment-3 model, not original pretrained weights. Both models were evaluated on the identical expanded split. Changes combine additional synthetic data, extra training and partial unfreezing; this is not a causal single-layer ablation.\n\n')
   f.write('| Set | Images | Half-flat note images | Half-sharp note images | Half-flat-key images | Half-sharp-key images |\n|---|---:|---:|---:|---:|---:|\n')
   for split,d in summary['splits'].items():f.write(f"| {split} | {d['images']} | {d['half_flat_note_images']} | {d['half_sharp_note_images']} | {d['half_flat_key_images']} | {d['half_sharp_key_images']} |\n")
   f.write('\n| Set | Starting note recall | Final note recall | Final half-flat recall / precision | Final half-sharp recall / precision | Final micro-key exact accuracy |\n|---|---:|---:|---:|---:|---:|\n')
   for split,row in results.items():
    a,b=row['starting_experiment_3'],row['final_model'];f.write(f"| {split} | {a['complete_note_recall']:.2%} | {b['complete_note_recall']:.2%} | {b['hb']['recall']:.2%} / {b['hb']['precision']:.2%} | {b['h#']['recall']:.2%} / {b['h#']['precision']:.2%} | {b['key_signatures']['microtonal_accuracy']:.2%} |\n")
   f.write('\nSelected checkpoint: '+json.dumps({k:v for k,v in selection.items() if k!='summary'})+'\n')
  status(status='complete',current_evaluation=None,results_summary='results_summary.json',selected_checkpoint=selection)
  print(json.dumps(result['results']['test'],indent=2),flush=True)
 except Exception as error:
  status(status='failed',error=str(error));raise

if __name__=='__main__':main()
