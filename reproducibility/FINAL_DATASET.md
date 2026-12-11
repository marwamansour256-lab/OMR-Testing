# Final Experiment 4 dataset

[Download the dataset and checksum](https://github.com/marwamansour256-lab/OMR-Testing/releases/tag/final-dataset-v1).

This is `staff_dataset_arabic_large_3`, the dataset used for the final Experiment 4. It contains 6,249 clean staff images with paired MusicXML and token labels.

| Split | Images | Images with half-flat notes | Images with half-sharp notes | Half-flat key images | Half-sharp key images |
|---|---:|---:|---:|---:|---:|
| Training | 4,387 | 3,335 | 3,905 | 1,700 | 1,700 |
| Validation | 718 | 482 | 622 | 250 | 250 |
| Test | 1,144 | 968 | 1,032 | 500 | 500 |

Categories overlap: one image can contain both half-flat and half-sharp notes. There are 16,894 half-flat notes and 16,169 half-sharp notes across the three splits.

Download both release files. In their download folder, verify:

```sh
sha256sum -c SHA256SUMS.txt
```

Then extract from the repository root:

```sh
tar -xzf /path/to/experiment-4-dataset.tar.gz
```

This creates `staff_dataset_arabic_large_3/`. The archive includes `train/`, `validation/`, `test/`, split lists, category statistics, and provenance metadata. The split lists use repository-relative paths; the original absolute-path lists are preserved in `original_indices/`. Other metadata can retain original local source paths. Temporary `_render/` outputs, earlier datasets, and original full-page scans are excluded.

Generated variants are derived from existing source melodies, not independent compositions. Related variants retain their source split. No exact image hashes or source pages cross splits, but composition independence is not verified, and the test collection informed earlier method choices. Labels originate from the OMR/rendering pipeline and are not independently verified ground truth. The included dataset README and `summary.json` record further details.

- [Final selected model weights](https://github.com/marwamansour256-lab/OMR-Testing/releases/tag/final-model-v1)
- [Final paired results](../exp%204/results_summary.json)
- [Experiment setup and limitations](../exp%204/README.md)
