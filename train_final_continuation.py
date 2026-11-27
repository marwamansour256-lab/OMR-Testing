#!/usr/bin/env python3
"""Continue saved experiment-3 weights with selective encoder/decoder unfreezing."""
import os
os.environ.update(HOMR_MICROTONAL_KEYS='1',HF_HUB_OFFLINE='1')
import json,sys,shutil,random
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'homr_source'))
import torch
from transformers import TrainingArguments,EarlyStoppingCallback,set_seed
from homr.transformer.configs import Config
from training.architecture.transformer.tromr_arch import load_model
from training.transformer.data_loader import load_dataset,label_names
from training.transformer.metrics import HomrTrainer
from training.transformer.distribute import Distribute
from final_training_support import configure_final_layers,optimizer_groups
from evaluate_final_model import evaluate_model
EXP=ROOT/'exp 4';DATA=ROOT/'staff_dataset_arabic_large_3';CHECKPOINT=ROOT/'exp 3/run/best_model.pth'

def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def status(**fields):
 path=EXP/'status.json';d=json.loads(path.read_text()) if path.exists() else {};d.update(fields);save(path,d)

class FinalTrainer(HomrTrainer):
 def __init__(self,*args,baseline,selection_index,**kwargs):
  super().__init__(*args,**kwargs);self.baseline=baseline;self.selection_index=selection_index;self.best_score=baseline['balanced_selection_score'];self.selection_history=[]
 def create_optimizer(self):
  if self.optimizer is None:self.optimizer=torch.optim.AdamW(optimizer_groups(self.model),betas=(.9,.999),eps=1e-8)
  return self.optimizer
 def evaluation_loop(self,*args,metric_key_prefix='eval',**kwargs):
  output=super().evaluation_loop(*args,metric_key_prefix=metric_key_prefix,**kwargs)
  epoch=float(self.state.epoch or 0);print(f'Greedy validation selection at epoch {epoch:.2f}',flush=True)
  s=evaluate_model(self.model,self.selection_index,EXP/'selection'/f'epoch_{epoch:.2f}',label=f'validation selection epoch {epoch:.2f}',checkpoint=str(EXP/'run/best_model.pth'))
  safe=(s['complete_note_recall']>=self.baseline['complete_note_recall']-.02 and s['ordinary_complete_note_recall']>=self.baseline['ordinary_complete_note_recall']-.02)
  score=s['balanced_selection_score'] if safe else -1.0
  output.metrics[metric_key_prefix+'_selection_score']=score
  for name,value in [('half_flat_f1',s['hb']['f1']),('half_sharp_f1',s['h#']['f1']),('half_flat_recall',s['hb']['recall']),('half_sharp_precision',s['h#']['precision']),('micro_key_macro_accuracy',s['key_signatures']['microtonal_macro_accuracy']),('greedy_complete_note_recall',s['complete_note_recall'])]:output.metrics[metric_key_prefix+'_'+name]=value
  record={'epoch':epoch,'step':self.state.global_step,'ordinary_note_guard_passed':safe,'selection_score':score,'summary':s}
  self.selection_history.append(record);save(EXP/'run/selection_history.json',self.selection_history)
  if safe and score>self.best_score:
   self.best_score=score;torch.save(self.model.state_dict(),EXP/'run/best_model.pth');save(EXP/'run/selected_checkpoint.json',{'epoch':epoch,'step':self.state.global_step,'selection_score':score,'source':'continued training','summary':s})
   print(f'New best validation score: {score:.6f}',flush=True)
  status(status='training',epoch=epoch,step=self.state.global_step,best_validation_score=self.best_score)
  return output

def main():
 torch.set_num_threads(4);set_seed(20261128)
 summary=json.loads((DATA/'summary.json').read_text())
 run=EXP/'run';run.mkdir(exist_ok=False)
 status(status='loading_continuation',dataset=str(DATA),data_summary=summary,checkpoint_to_continue=str(CHECKPOINT),training_started=False)
 config=Config();config.filepaths.checkpoint=str(CHECKPOINT);model=load_model(config)
 layer_plan=configure_final_layers(model);save(EXP/'layer_plan.json',{**layer_plan,'learning_rates':{'heads':1e-4,'decoder':1e-5,'encoder':2e-6}})
 # Fixed, stratified validation subset only. Full validation is reported afterward.
 # Every supported microtonal type contributes up to 12 images, plus 48 ordinary-key images.
 groups={};ordinary=[]
 for line in (DATA/'validation.txt').read_text().splitlines():
  keys=[l.split()[0] for l in Path(line.split(',')[1]).read_text().splitlines() if l.startswith('keySignature_')]
  micro=[k for k in keys if 'hb' in k or 'h#' in k]
  if micro:groups.setdefault(tuple(micro),[]).append(line)
  else:ordinary.append(line)
 rng=random.Random(20261128);chosen=[]
 for key,members in sorted(groups.items()):chosen.extend(rng.sample(members,min(12,len(members))))
 chosen.extend(rng.sample(ordinary,min(48,len(ordinary))));chosen=sorted(set(chosen));selection=EXP/'validation_selection.txt';selection.write_text('\n'.join(chosen)+'\n')
 settings={'initialization':str(CHECKPOINT),'dataset':str(DATA),'epochs':25,'early_stopping_patience':5,'batch_size':4,'learning_rates':{'heads':1e-4,'decoder':1e-5,'encoder':2e-6},'selection_images':len(chosen),'selection_rule':'Mean of half-flat F1, half-sharp F1, per-signature macro key exact accuracy, and complete-note recall on a fixed stratified validation subset. Reject candidates losing more than 2 percentage points in overall or ordinary complete-note recall relative to the starting checkpoint on that same subset.','full_validation_reported_after_training':True,'seed':20261128,'preexisting_checkpoint_is_fallback':True,'layer_plan':layer_plan}
 save(run/'settings.json',settings)
 baseline=evaluate_model(model,selection,EXP/'selection/baseline',label='exp3 checkpoint: validation selection baseline',checkpoint=str(CHECKPOINT))
 shutil.copy2(CHECKPOINT,run/'best_model.pth');save(run/'selected_checkpoint.json',{'epoch':0,'step':0,'source':'unchanged experiment-3 fallback','selection_score':baseline['balanced_selection_score'],'summary':baseline})
 status(status='training',training_started=True,selection_baseline=baseline)
 train_lines=(DATA/'train.txt').read_text().splitlines();val_lines=(DATA/'validation.txt').read_text().splitlines()
 train=load_dataset(train_lines,config)['train'];val=load_dataset(val_lines,config,val_split=1.0)['validation']
 args=TrainingArguments(str(run/'checkpoints'),eval_strategy='epoch',save_strategy='epoch',save_total_limit=2,learning_rate=1e-4,per_device_train_batch_size=4,per_device_eval_batch_size=4,num_train_epochs=25,weight_decay=0.,warmup_ratio=.1,lr_scheduler_type='cosine',load_best_model_at_end=True,metric_for_best_model='eval_selection_score',greater_is_better=True,report_to=['tensorboard'],logging_dir=str(run/'logs'),logging_steps=25,label_names=label_names,bf16=True,dataloader_num_workers=4,seed=20261128)
 trainer=FinalTrainer(model,args,train_dataset=train,eval_dataset=val,callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],distribute=Distribute(),baseline=baseline,selection_index=selection)
 trainer.train();save(run/'log_history.json',trainer.state.log_history)
 # Do not overwrite our guarded best/fallback checkpoint with Trainer's final model.
 status(status='training_complete',training_started=True,selected_checkpoint=json.loads((run/'selected_checkpoint.json').read_text()),epoch=float(trainer.state.epoch or 0))
 print('Training finished; guarded checkpoint saved:',run/'best_model.pth',flush=True)

if __name__=='__main__':main()
