"""Export two actual validation predictions and matching inputs for MuseScore."""
import os
os.environ.update(HOMR_MICROTONAL_KEYS='1', HF_HUB_OFFLINE='1', NO_ALBUMENTATIONS_UPDATE='1')
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'homr_source'))
import torch
from homr.music_xml_generator import generate_xml, XmlGeneratorArguments
from homr.transformer.configs import Config
from training.architecture.transformer.tromr_arch import load_model
from training.transformer.image_utils import read_image_to_ndarray, prepare_for_tensor, ndarray_to_tensor, pad_to_3_dims
from homr.staff_parsing import add_image_into_tr_omr_canvas
from training.transformer.training_vocabulary import read_tokens
from staff_predict import notes


def main():
    torch.set_num_threads(4)
    exp = ROOT / 'exp 4'
    out = exp / 'musescore_examples'
    out.mkdir(exist_ok=True)
    selected_path = exp / 'run/selected_checkpoint.json'
    selected = json.loads(selected_path.read_text())
    epoch = selected['epoch']
    paths = [exp / 'selection' / f'epoch_{epoch:g}.json', exp / 'selection' / f'epoch_{epoch:.2f}.json']
    evaluation = json.loads(next(p for p in paths if p.exists()).read_text())
    examples = []
    for marker in ['hb', 'h#']:
        candidates = [s for s in evaluation['staffs'] if s['key_signature_exact']
                      and any(marker in k for k in s['reference_key_signatures'])
                      and 8 <= s['ref_notes'] <= 32]
        candidates.sort(key=lambda s: (s['complete'] != s['ref_notes'], s['ref_notes'], s['image']))
        examples.append(candidates[0])
    with tempfile.TemporaryDirectory(prefix='omr_xml_') as tmp:
        snapshot = Path(tmp) / 'model.pth'
        checkpoint = exp / 'run/best_model.pth'
        before = checkpoint.stat()
        shutil.copyfile(checkpoint, snapshot)
        after = checkpoint.stat()
        assert (before.st_mtime_ns, before.st_size) == (after.st_mtime_ns, after.st_size), 'Checkpoint changed during copy; retry export.'
        assert json.loads(selected_path.read_text()) == selected, 'Selection changed during copy; retry export.'
        config = Config()
        config.filepaths.checkpoint = str(snapshot)
        model = load_model(config)
        model.eval()
        device = next(model.parameters()).device
        records = []
        for number, row in enumerate(examples, 1):
            prefix = f'example_{number}_' + ('half_flat' if number == 1 else 'half_sharp')
            image = Path(row['image'])
            canvas = add_image_into_tr_omr_canvas(read_image_to_ndarray(str(image)))
            tensor = pad_to_3_dims(ndarray_to_tensor(prepare_for_tensor(canvas))).unsqueeze(0).to(device)
            with torch.no_grad():
                predicted = model.generate(tensor)
            assert [' '.join(n) for n in notes(predicted)] == row['predicted'], 'Prediction differs from selected checkpoint evaluation.'
            prediction_xml = out / f'{prefix}_model.musicxml'
            generate_xml(XmlGeneratorArguments(True), [predicted], '').write(str(prediction_xml))
            ET.parse(prediction_xml)
            (out / f'{prefix}_model.tokens').write_text('\n'.join(map(str, predicted)) + '\n')
            shutil.copyfile(image, out / f'{prefix}_input.png')
            reference_xml = Path(row['tokens']).with_suffix('.musicxml')
            if reference_xml.exists():
                shutil.copyfile(reference_xml, out / f'{prefix}_reference.musicxml')
            else:
                generate_xml(XmlGeneratorArguments(True), [read_tokens(row['tokens'])], '').write(str(out / f'{prefix}_reference.musicxml'))
            records.append({'prefix': prefix, 'source_image': str(image), 'split': 'validation',
                            'reference_keys': row['reference_key_signatures'],
                            'predicted_keys': row['predicted_key_signatures'],
                            'reference_notes': row['ref_notes'], 'exact_notes': row['complete']})
            print('Exported', prediction_xml, flush=True)
        metadata = {'checkpoint_epoch': epoch, 'checkpoint_sha256': hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                    'selected_checkpoint': selected, 'examples': records,
                    'selection_note': 'Two successful validation examples, selected for convenient visual comparison; not an unbiased performance sample.'}
        (out / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
        (out / 'README.txt').write_text(f'Model checkpoint: selected epoch {epoch:g}.\nOpen *_model.musicxml and *_reference.musicxml in MuseScore.\n*_input.png is the image read by the model.\nThe model files are actual greedy decoder outputs, exported by HOMR; references are separate.\nThese are two successful validation examples, not a representative test sample.\n')


if __name__ == '__main__':
    main()
