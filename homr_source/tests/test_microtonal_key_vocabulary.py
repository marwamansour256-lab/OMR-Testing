"""The experimental key vocabulary must not renumber existing checkpoints."""
from homr.transformer.vocabulary import MICROTONAL_KEY_SIGNATURES, Vocabulary


def test_experimental_keys_are_opt_in_and_preserve_existing_ids() -> None:
    original = Vocabulary().rhythm
    extended = Vocabulary(include_microtonal_keys=True).rhythm
    assert all(extended[token] == index for token, index in original.items())
    assert all(token not in original for token in MICROTONAL_KEY_SIGNATURES)
    assert [extended[token] for token in MICROTONAL_KEY_SIGNATURES] == list(
        range(len(original), len(original) + len(MICROTONAL_KEY_SIGNATURES))
    )


def test_example_whole_signature_tokens_are_distinct() -> None:
    keys = Vocabulary(include_microtonal_keys=True).rhythm
    assert keys['keySignature_Bhb_Eb'] != keys['keySignature_Bb_Ehb']
    assert keys['keySignature_Fh#'] != keys['keySignature_Bh#']
