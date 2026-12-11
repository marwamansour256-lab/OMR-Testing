Reproducible HOMR override snapshot

The complete modified HOMR source is now bundled under homr_source/ in the parent repository. These files also preserve its vocabulary, parser, model-loading, exporter and test changes as a separate snapshot.
Use the bundled homr_source/ directly; no manual patching is required. Alternatively, clone https://github.com/liebharc/homr at the exact commit in UPSTREAM.json, then copy each listed override file to its matching relative path. Enable HOMR_MICROTONAL_KEYS=1 for experiments 3 and 4.
pyproject.toml and LICENSE are retained from the local upstream checkout for dependency and licence context.
Large pretrained/fine-tuned weights and generated dataset images are stored locally; their hashes and preparation/result artefacts are preserved separately.
