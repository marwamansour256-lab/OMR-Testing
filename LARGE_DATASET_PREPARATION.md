# Larger Arabic dataset preparation

The original `dataset_arabic` score pairs are unchanged. `half_sharp_sources` contains copies of its clean reference scores with synthetic quarter-sharps added. The insertion report counts pitched notes, not distinct printed glyphs. `half_sharp_rendered` contains the corresponding new MuseScore image/reference pairs; its own manifest describes its completed variants.

`prepare_half_sharp_sources.py` uses seed 42. It selects notes with no explicit or key-implied alteration, without ties, chords or grace notes, and only where that pitch occurs once in the measure. The synthetic notes are not transcriptions from the original book. The upstream references are generated pseudo-labels, not independently verified annotations.

`prepare_large_staff_dataset.py` re-renders individual systems from the new clean score references. Its `staffs.csv` records failures and unsupported cases, and `all_ready.txt` includes only examples passing its checks. The result is not a complete conversion of every original distorted image: multi-staff systems need separation, half-flat key signatures cannot be tokenized by the current pilot parser, and isolated re-renderings are not crops of page distortions. Note-count and parser checks do not prove transcription or visual correctness. Do not train until the missing coverage, label fidelity, and split have been reviewed. In particular, keep related pages and all variants in the same split and preserve an independent held-out set.

No training or evaluation is performed by these preparation scripts.
