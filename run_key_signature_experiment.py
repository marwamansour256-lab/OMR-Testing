#!/usr/bin/env python3
"""Train and evaluate experiment 3 on the frozen version-2 clean data split."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
EXP=ROOT/'exp 3'
DATA=ROOT/'staff_dataset_arabic_large_2'
ENV={**os.environ,'HOMR_MICROTONAL_KEYS':'1','HF_HUB_OFFLINE':'1'}


def status(**fields):
    path=EXP/'status.json'
    data=json.loads(path.read_text()) if path.exists() else {}
    data.update(fields);path.write_text(json.dumps(data,indent=2)+'\n')


def main():
    EXP.mkdir(exist_ok=True)
    summary=json.loads((DATA/'summary.json').read_text())
    if min(summary['splits']['test']['half_flat_notes'],summary['splits']['test']['half_sharp_notes'])<100:
        raise ValueError('Test minimum not met')
    status(status='training',dataset=str(DATA),data_summary=summary,
           initialization='Original pretrained checkpoint 396, to avoid experiment-2 training data contaminating the new test split',
           trainable='Accidental and rhythm embeddings/output heads; encoder and transformer attention frozen',
           microtonal_keys=True)
    if (EXP/'run').exists():raise ValueError('Experiment run already exists; refusing to overwrite it')
    command=[sys.executable,'-m','training.transformer.train','--arabic',str(DATA/'train.txt'),
             str(DATA/'validation.txt'),str(EXP/'run'),'60','0.001']
    with (EXP/'train.log').open('w') as log:
        result=subprocess.run(command,cwd=ROOT/'homr_source',env=ENV,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode or not (EXP/'run/best_model.pth').exists():
        status(status='training_failed',exit_code=result.returncode);return result.returncode or 1
    tasks=[('test','final_test/original_model',False),('test','final_test/trained_model',True),
           ('validation','baseline/validation',False),('validation','02_train/after_validation',True),
           ('train','baseline/train',False),('train','02_train/after_train',True)]
    for split,name,trained in tasks:
        dest=EXP/name;dest.parent.mkdir(exist_ok=True,parents=True)
        status(status='evaluating',current_evaluation=name)
        command=[sys.executable,str(ROOT/'staff_predict.py'),'--index',str(DATA/(split+'.txt')),
                 '--out',str(dest),'--label',split+': '+('fine-tuned with key signatures' if trained else 'original model')]
        if trained:command+=['--checkpoint',str(EXP/'run/best_model.pth')]
        with (dest.parent/(dest.name+'.log')).open('w') as log:
            result=subprocess.run(command,cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            status(status='evaluation_failed',exit_code=result.returncode);return result.returncode
    with (EXP/'duration_audit.log').open('w') as log:
        result=subprocess.run([sys.executable,str(ROOT/'audit_test_duration.py'),'--experiment','exp 3'],
                              cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        status(status='duration_audit_failed',exit_code=result.returncode);return result.returncode
    status(status='complete',current_evaluation=None)
    return 0


if __name__=='__main__':raise SystemExit(main())
