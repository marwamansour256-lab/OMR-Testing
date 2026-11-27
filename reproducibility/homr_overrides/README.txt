Reproducible HOMR override snapshot

The local homr_source clone is ignored in the parent repository. These files preserve all its current vocabulary, parser, model-loading, exporter and test changes.
Clone https://github.com/liebharc/homr at the exact commit in UPSTREAM.json, then copy each listed override file to its matching relative path. Enable HOMR_MICROTONAL_KEYS=1 for experiments 3 and 4.
pyproject.toml and LICENSE are retained from the local upstream checkout for dependency and licence context.
Large pretrained/fine-tuned weights and generated dataset images are stored locally; their hashes and preparation/result artefacts are preserved separately.
