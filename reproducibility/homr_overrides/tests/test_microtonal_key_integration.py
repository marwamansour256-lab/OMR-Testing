import xml.etree.ElementTree as ET
from types import SimpleNamespace

import musicxml.xmlelement.xmlelement as mxl
import pytest
import torch

from homr.microtonal_keys import key_entries, key_token
from homr.music_xml_generator import build_key, generate_xml, XmlGeneratorArguments
from homr.transformer.vocabulary import MICROTONAL_KEY_SIGNATURES, EncodedSymbol, Vocabulary
from training.architecture.transformer.tromr_arch import RHYTHM_LAYERS, expand_key_layers
from training.omr_datasets.music_xml_parser import music_xml_string_to_tokens


@pytest.mark.parametrize('token', MICROTONAL_KEY_SIGNATURES)
def test_supported_key_xml_round_trip(token):
    attributes = mxl.XMLAttributes()
    build_key(EncodedSymbol(token), attributes)
    root = ET.fromstring(attributes.to_string())
    key = root.find('key')
    assert key_token([(s.text, a.text) for s, a in zip(key.findall('key-step'), key.findall('key-alter'))]) == token


def test_key_label_and_inherited_note_pitch(monkeypatch):
    monkeypatch.setenv('HOMR_MICROTONAL_KEYS', '1')
    import training.transformer.training_vocabulary as tv
    monkeypatch.setattr(tv, 'vocab', Vocabulary())
    xml = '''<score-partwise version="4.0"><part id="P1"><measure number="1">
    <attributes><divisions>1</divisions><key><key-step>B</key-step><key-alter>-0.44</key-alter>
    <key-accidental>slash-flat</key-accidental></key><clef><sign>G</sign><line>2</line></clef></attributes>
    <note><pitch><step>B</step><alter>-0.44</alter><octave>4</octave></pitch><duration>1</duration><type>quarter</type></note>
    </measure></part></score-partwise>'''
    tokens = [s for measure in music_xml_string_to_tokens(xml)[0] for s in measure]
    assert any(s.rhythm == 'keySignature_Bhb' for s in tokens)
    assert any(s.pitch == 'B4' and s.lift == 'hb' for s in tokens)


@pytest.mark.parametrize('token', MICROTONAL_KEY_SIGNATURES)
def test_generated_score_preserves_explicit_signature(token, monkeypatch):
    monkeypatch.setenv('HOMR_MICROTONAL_KEYS', '1')
    import training.transformer.training_vocabulary as tv
    monkeypatch.setattr(tv, 'vocab', Vocabulary())
    symbols = tv.read_token_lines([
        'clef_G2 . . . . upper', token + ' . . . . .', 'timeSignature/4 . . . . .',
        'note_4 B4 hb _ _ upper', 'note_4 F4 h# _ _ upper', 'barline . . . . .'])
    xml = generate_xml(XmlGeneratorArguments(), [symbols], '').to_string()
    parsed = [s for m in music_xml_string_to_tokens(xml)[0] for s in m]
    assert any(s.rhythm == token for s in parsed)
    assert [(s.pitch, s.lift) for s in parsed if s.rhythm.startswith('note')] == [('B4', 'hb'), ('F4', 'h#')]


def test_checkpoint_expansion_preserves_all_old_rows():
    base = Vocabulary(include_microtonal_keys=False).rhythm
    extended = Vocabulary(include_microtonal_keys=True).rhythm
    old = {name: torch.randn((len(base),) if name.endswith('.bias') else (len(base), 4)) for name in RHYTHM_LAYERS}
    originals = {name: value.clone() for name, value in old.items()}
    shapes = {name: torch.empty((len(extended),) if name.endswith('.bias') else (len(extended), 4)) for name in RHYTHM_LAYERS}
    old['decoder.note_mask'] = torch.ones(len(base))
    shapes['decoder.note_mask'] = torch.zeros(len(extended))
    expand_key_layers(old, SimpleNamespace(state_dict=lambda: shapes), extended)
    for name in RHYTHM_LAYERS:
        assert torch.equal(old[name][:len(base)], originals[name])
        assert old[name].shape == shapes[name].shape
        assert torch.isfinite(old[name]).all()
    row = extended['keySignature_Bhb']
    src = base['keySignature_-1']
    assert torch.equal(old[RHYTHM_LAYERS[0]][row], originals[RHYTHM_LAYERS[0]][src])
    assert torch.equal(old['decoder.note_mask'][:len(base)], torch.ones(len(base)))
    assert old['decoder.note_mask'][len(base):].sum() == 0
