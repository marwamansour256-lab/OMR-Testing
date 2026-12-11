# Run the final Experiment 4 model

The modified HOMR source is included in `homr_source/`. Project prediction scripts import this folder directly. Do not replace it with an unmodified upstream checkout or copy overrides manually.

## Dependencies

Use a Python environment with the project and HOMR transformer dependencies installed. `requirements.txt` covers the base project dependencies; transformer inference additionally requires the PyTorch/training stack described in `homr_source/Training.md` and `homr_source/pyproject.toml`. The exact environment used for Experiment 4 is recorded in `reproducibility/experiment_4_environment.txt` (including Python- and GPU-specific packages). Installing only `requirements.txt` is not a complete transformer environment setup.

The source-copy checks below were run with the existing project Python 3.14 environment. A fresh dependency installation on another machine has not been verified.

## Download the inputs

1. Download `experiment-4-best-model.pth` from the [final model release](https://github.com/marwamansour256-lab/OMR-Testing/releases/tag/final-model-v1). Create `exp 4/run/` if needed and save the file as `exp 4/run/best_model.pth`.
2. Download and extract the [final dataset](reproducibility/FINAL_DATASET.md) from the repository root. This creates `staff_dataset_arabic_large_3/` with portable split lists.
3. Verify each download against the checksum file provided in its release.

## Predict and score

Run from the repository root on Linux/bash:

```sh
export HOMR_MICROTONAL_KEYS=1
mkdir -p evaluation
head -n 1 staff_dataset_arabic_large_3/test.txt > evaluation/one_staff.txt
python staff_predict.py \
  --index evaluation/one_staff.txt \
  --checkpoint "exp 4/run/best_model.pth" \
  --out evaluation/one_staff \
  --label "final model demonstration"
```

This produces `evaluation/one_staff.json` and `.csv` with reference and predicted tokens and recognition metrics. The example is a functional check, not a representative accuracy estimate. To evaluate the complete test split, replace the index with `staff_dataset_arabic_large_3/test.txt` and choose a different output prefix. Runtime depends on hardware.

`HOMR_MICROTONAL_KEYS=1` enables the key-signature vocabulary required by the final checkpoint. Prediction may access the network while initializing the encoder; the existing-environment check completed despite blocked network requests. This has not been verified with an empty model cache.

## Checks performed before publishing the bundled source

- Copied all 152 upstream/project source files into a separate folder without nested Git metadata or downloaded model files.
- Passed all 36 tests in `test_microtonal_key_vocabulary.py` and `test_microtonal_key_integration.py` using that source copy.
- Loaded the final selected checkpoint and successfully predicted/scored one final-test image using the copied `staff_predict.py` and copied HOMR source.

Saved full-experiment results are in [`exp 4/results_summary.json`](exp%204/results_summary.json). Experimental limitations are documented in [`exp 4/README.md`](exp%204/README.md).
