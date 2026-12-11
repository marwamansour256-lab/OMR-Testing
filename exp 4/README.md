# Final continued fine-tuning experiment

This run starts from `exp 3/run/best_model.pth`, as requested. It does not restart from original pretrained weights. Earlier experiments and datasets are preserved.

Dataset: [`staff_dataset_arabic_large_3`](../reproducibility/FINAL_DATASET.md) (6,249 clean single-staff images; download link, category counts, and extraction instructions). Training has at least 1,700 images per requested category; testing at least 500; validation at least 250. Both microtonal note categories can occur in the same image. See `summary.json` in the dataset for exact counts, and `source_diversity.json` for source-family counts. Generated variants remain in their source split. No source pages or exact image hashes cross splits. Existing test material has informed earlier method choices, and synthetic variants do not constitute independent musical works.

Trainable: the final active ConvNeXt residual block (`encoder.model.stages.2.blocks.8`), the final two complete decoder blocks (self-attention/cross-attention/feed-forward sublayers 18–23), and accidental/rhythm embeddings/output heads. Encoder stage 3 is unused and stays frozen. Learning rates: encoder 2e-6, decoder blocks 1e-5, embeddings/heads 1e-4. The original experiment-3 model is retained as a fallback.

Selection uses a fixed 240-image validation-only subset stratified across all supported microtonal types plus ordinary-key controls. Its score is the mean of half-flat F1, half-sharp F1, macro key-type exact accuracy and complete-note recall. A candidate must avoid more than a two-percentage-point drop from the starting model in overall or ordinary complete-note recall on that subset. Maximum 25 epochs, patience 5. Full validation and all other sets are evaluated after selection. Test data are not used for checkpoint selection.

File layout follows the earlier experiments:

- `run/best_model.pth`: selected continued checkpoint, or unchanged experiment-3 fallback if no candidate improves the guarded score.
- `run/selected_checkpoint.json`: which checkpoint was retained and why.
- `run/settings.json`, `selection_history.json`, `log_history.json`: settings and progress.
- `baseline/train.*`, `baseline/validation.*`: **experiment-3 model**, evaluated on the new dataset.
- `02_train/after_train.*`, `02_train/after_validation.*`: selected final model.
- `final_test/original_model.*`: **experiment-3 starting checkpoint**, despite the legacy filename; not original pretrained weights.
- `final_test/trained_model.*`: selected final model.
- `results_summary.json`: consolidated paired results when all evaluations finish.
- `status.json`: live state.

Some source staff images were re-rendered with explicit cancellation signs while preserving their recorded absolute pitches. Earlier labels/images were not changed. See `source_label_audit.json`, dataset metadata and render checks. Multiple changes (data, training exposure and unfrozen layers) mean this is a practical combined strategy, not an isolated causal ablation.

## Completed delivery

Training stopped at epoch 24; validation selected epoch 19. All six baseline/final train, validation and test evaluations are complete and their image orders/references match. The final weight audit finds 45 changed tensors, all approved, with the experiment-3 checkpoint preserved.

The `full example/` folder contains two actual model/reference MusicXML comparisons and MuseScore-rendered images. Test note recall is 98.63%; half-flat recall/precision 97.43%/97.12%, half-sharp 98.57%/96.37%; exact half-flat and half-sharp keys 96.60% and 95.60%. Consult the saved evaluation JSON/CSV files and audits for source/generated subgroup scores and duration checks. The source/generated split and combined-strategy limitations described above apply.
