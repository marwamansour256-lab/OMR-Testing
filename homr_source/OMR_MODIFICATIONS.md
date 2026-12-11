# Modified HOMR source bundled for the Arabic OMR experiments

This is a modified source distribution of [HOMR by Christian Liebhardt and contributors](https://github.com/liebharc/homr), based on upstream commit `8b5dcf7d7bdd1a47911dc0c661c573b957271eab` (tag `v0.7.0`). Upstream attribution and the AGPL-3.0 license are retained in `LICENSE` and the original source files.

Modification snapshot bundled on 2026-12-11 for this project: half-flat/half-sharp accidental vocabulary, explicit microtonal key signatures, MusicXML parsing/export, checkpoint vocabulary expansion, training changes, and tests. Modified or added files relative to upstream:

- `homr/microtonal_keys.py`
- `homr/music_xml_generator.py`
- `homr/transformer/vocabulary.py`
- `tests/test_arabic_accidentals.py`
- `tests/test_microtonal_key_integration.py`
- `tests/test_microtonal_key_vocabulary.py`
- `training/architecture/transformer/tromr_arch.py`
- `training/omr_datasets/music_xml_parser.py`
- `training/transformer/train.py`

The parent repository contains the original modification snapshot and hashes in `reproducibility/homr_overrides/UPSTREAM.json`. Local upstream Git history, downloaded model binaries, and caches are not part of this source distribution. The final selected model is a separate release download.

See `../RUN_FINAL_MODEL.md` for testing the final experiment.
