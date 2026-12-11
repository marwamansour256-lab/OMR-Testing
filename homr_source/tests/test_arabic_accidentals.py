"""Checks for the Arabic half-flat ("hb") and half-sharp ("h#") tokens added for fine-tuning."""

import os

import pytest
import torch

from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.transformer.configs import Config
from homr.transformer.vocabulary import Vocabulary, empty, nonote
from training.architecture.transformer.tromr_arch import (
    LIFT_LAYERS,
    NEW_LIFT_BIAS_OFFSET,
    TrOMR,
    expand_lift_layers,
)
from training.omr_datasets.music_xml_parser import music_xml_string_to_tokens
from training.transformer.training_vocabulary import read_token_lines

# Lift (accidental) token ids before the change; the pretrained weights depend on them.
ORIGINAL_LIFTS = {nonote: 0, empty: 1, "#": 2, "##": 3, "N": 4, "b": 5, "bb": 6}


# ---------- 1. token ids ----------
def test_existing_lift_ids_unchanged() -> None:
    lift = Vocabulary().lift
    for token, original_id in ORIGINAL_LIFTS.items():
        assert lift[token] == original_id, token


def test_new_lift_tokens_added_at_the_end() -> None:
    lift = Vocabulary().lift
    assert lift["hb"] == 7
    assert lift["h#"] == 8
    assert len(lift) == 9


# ---------- 2. expanded layers keep the old weights ----------
def _old_checkpoint(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """A fake 'old' checkpoint: the model's own weights with the lift layers cut back to 7 rows."""
    state = {k: v.clone() for k, v in model.state_dict().items()}
    for name in LIFT_LAYERS:
        state[name] = torch.randn_like(state[name][:7])
    return state


def test_expand_keeps_old_rows_and_initialises_new_rows() -> None:
    config = Config()
    model = TrOMR(config)
    old = _old_checkpoint(model)
    originals = {name: old[name].clone() for name in LIFT_LAYERS}
    expanded = expand_lift_layers(old, model, config.lift_vocab)
    assert sorted(expanded) == sorted(LIFT_LAYERS)
    for name in LIFT_LAYERS:
        assert old[name].shape == model.state_dict()[name].shape
        assert torch.equal(old[name][:7], originals[name])  # old rows untouched
    for new, source in (("hb", "b"), ("h#", "#")):
        row, src = config.lift_vocab[new], config.lift_vocab[source]
        emb = "decoder.net.lift_emb.emb.weight"
        assert torch.equal(old[emb][row], originals[emb][src])
        bias = "decoder.net.to_logits_lift.bias"
        assert torch.allclose(old[bias][row], originals[bias][src] + NEW_LIFT_BIAS_OFFSET)
    model.load_state_dict(old, strict=True)  # every weight fits after expansion


def test_expand_refuses_a_shrinking_layer() -> None:
    config = Config()
    model = TrOMR(config)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    name = LIFT_LAYERS[0]
    state[name] = torch.randn(state[name].shape[0] + 1, *state[name].shape[1:])
    with pytest.raises(ValueError, match="cannot grow"):
        expand_lift_layers(state, model, config.lift_vocab)


@pytest.mark.skipif(not os.path.exists(Config().filepaths.checkpoint), reason="pretrained checkpoint not downloaded")
def test_real_checkpoint_loads_with_old_weights_kept() -> None:
    from training.architecture.transformer.tromr_arch import load_model  # noqa: PLC0415

    config = Config()
    original = torch.load(config.filepaths.checkpoint, map_location="cpu", weights_only=True)
    model = load_model(config)
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    for name, tensor in original.items():
        if name in LIFT_LAYERS:
            assert tensor.shape[0] == 7
            assert torch.equal(state[name][:7], tensor)
        else:
            assert torch.equal(state[name], tensor), name


# ---------- 3. training labels ----------
def _staff_xml(notes: str, key: str = "<fifths>0</fifths>") -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0"><part id="P1"><measure number="1">
<attributes><divisions>1</divisions><key>{key}</key><time><beats>4</beats><beat-type>4</beat-type></time>
<clef><sign>G</sign><line>2</line></clef></attributes>
{notes}
</measure></part></score-partwise>"""


def _note(step: str, octave: int, alter: str | None = None, accidental: str | None = None) -> str:
    a = f"<alter>{alter}</alter>" if alter is not None else ""
    acc = f"<accidental>{accidental}</accidental>" if accidental else ""
    return (
        f"<note><pitch><step>{step}</step>{a}<octave>{octave}</octave></pitch>"
        f"<duration>1</duration><voice>1</voice><type>quarter</type>{acc}</note>"
    )


def _lifts(xml: str) -> list[tuple[str, str]]:
    voices = music_xml_string_to_tokens(xml)
    return [(s.pitch, s.lift) for m in voices[0] for s in m if s.rhythm.startswith("note")]


def test_labels_for_half_flat_and_half_sharp() -> None:
    xml = _staff_xml(
        _note("B", 4, "-0.44", "slash-flat")  # the book's half-flat, as MuseScore stores it
        + _note("B", 4, "-0.44")  # same pitch later in the measure: inherits it, no sign drawn
        + _note("F", 4, "0.5", "quarter-sharp")  # half-sharp
        + _note("E", 4, "-0.5")  # standard MusicXML half-flat value
    )
    assert _lifts(xml) == [("B4", "hb"), ("B4", "hb"), ("F4", "h#"), ("E4", "hb")]


def test_ordinary_accidentals_unchanged() -> None:
    xml = _staff_xml(
        _note("F", 4, "1", "sharp") + _note("B", 4, "-1", "flat") + _note("B", 4, "-1") + _note("C", 5)
    )
    assert _lifts(xml) == [("F4", "#"), ("B4", "b"), ("B4", "b"), ("C5", empty)]


def test_unknown_sign_is_an_error_not_dropped() -> None:
    xml = _staff_xml(_note("F", 4, "0.5", "sharp-down"))
    with pytest.raises(ValueError, match="Unsupported accidental"):
        music_xml_string_to_tokens(xml)


def test_half_flat_key_signature_is_an_error_not_dropped() -> None:
    key = "<key-step>B</key-step><key-alter>-0.44</key-alter><key-accidental>slash-flat</key-accidental>"
    with pytest.raises(ValueError, match="fifths"):
        music_xml_string_to_tokens(_staff_xml(_note("C", 5), key=key))


# ---------- 4. MusicXML output keeps both microtonal accidentals ----------
def test_generated_musicxml_keeps_half_flat_and_half_sharp() -> None:
    tokens = read_token_lines(
        """clef_G2 . . . . upper
keySignature_0 . . . . .
timeSignature/4 . . . . .
note_4 B4 hb _ _ upper
note_4 F4 h# _ _ upper
note_4 C5 _ _ _ upper
note_4 E4 b _ _ upper
barline . . . . .""".splitlines()
    )
    xml = generate_xml(XmlGeneratorArguments(), [tokens], "").to_string()
    alters = [a.split("<alter>")[1] for a in xml.split("</alter>")[:-1]]
    assert [float(a) for a in alters] == [-0.5, 0.5, -1.0]
