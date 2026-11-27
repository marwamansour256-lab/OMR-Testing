#!/usr/bin/env python3
"""Wait for the large training run, then reproduce the pilot's JSON/CSV evaluations."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXP = ROOT / 'experiment 2'
DATA = ROOT / 'staff_dataset_arabic_large'


def update(**fields):
    path = EXP / 'status.json'
    data = json.loads(path.read_text())
    data.update(fields)
    path.write_text(json.dumps(data, indent=2) + '\n')


def process_running(pid):
    try:
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ')
        return b'training.transformer.train' in cmd
    except (OSError, ProcessLookupError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-pid', type=int, required=True)
    args = parser.parse_args()
    model = EXP / 'run' / 'best_model.pth'
    tasks = [
        ('test', 'final_test/original_model', False),
        ('validation', 'baseline/validation', False),
        ('train', 'baseline/train', False),
        ('test', 'final_test/trained_model', True),
        ('validation', '02_train/after_validation', True),
        ('train', '02_train/after_train', True),
    ]
    for split, output, trained in tasks:
        if trained:
            while process_running(args.wait_pid):
                time.sleep(10)
            if not model.is_file():
                update(status='training_failed_or_interrupted', remaining=['Inspect train.log; trained-model evaluation was not started.'])
                raise SystemExit('Training did not produce the selected model.')
        dest = EXP / output
        dest.parent.mkdir(parents=True, exist_ok=True)
        update(status='evaluating', evaluation_in_progress=output)
        command = [sys.executable, str(ROOT / 'staff_predict.py'), '--index', str(DATA / f'{split}.txt'),
                   '--out', str(dest), '--label', f'{split}: ' + ('fine-tuned model' if trained else 'original model')]
        if trained:
            command.extend(['--checkpoint', str(model)])
        with (dest.parent / (dest.name + '.log')).open('w') as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env={**os.environ})
        if result.returncode:
            update(status='evaluation_failed', evaluation_in_progress=output,
                   remaining=[f'Inspect {dest}.log and rerun the failed evaluation.'])
            raise SystemExit(result.returncode)
    update(status='complete', evaluation_in_progress=None, remaining=[])


if __name__ == '__main__':
    main()
