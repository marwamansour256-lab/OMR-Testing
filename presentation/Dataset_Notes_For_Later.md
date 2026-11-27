# Clean Arabic dataset: notes for a later presentation

Counts below exclude distorted variants. These figures describe dataset preparation, not training results.

- The updated full-page dataset has 164 source scores and 302 clean rendered page images. Its clean exported references have 2,164 half-flat notes and 2,164 synthetically inserted half-sharp notes.
- The separate clean single-staff dataset was re-rendered from those updated score references. The preparation found 1,943 score systems. Of these, 1,372 passed the current checks and are listed in `staff_dataset_arabic_large/all_ready.txt`; 571 were excluded.
- In the 1,372 usable single-staff examples, the MusicXML labels contain **177 half-flat notes** and **1,499 synthetic half-sharp notes**. Half-flat notes appear in 70 staff examples and half-sharp notes in 838. These are counts of pitched, non-grace notes, not independent scores or necessarily counts of printed symbols.
- The same staff labels list 55 visible half-flat signs and 1,499 visible half-sharp signs beside notes. A sign may apply to more than one note in its measure; the note and sign counts therefore differ.
- The 571 excluded systems comprise 496 with unsupported half-flat key signatures, 49 multi-staff systems, 16 with microtonal note-count mismatches, and 10 with other parsing issues. The current training data do not cover half-flat key signatures. No half-sharps were inserted into key signatures.
- Labels originate from the OMR pipeline and are not independently verified. Current checks include microtonal note counts and a pitch/class sequence comparison; they do not prove full musical or visual fidelity.

## Later split and training-only additions

- The 1,372 examples were then split by blocks of 12 consecutive source-book pages, with training pages adjacent to held-out pages excluded as a buffer. The groups are 1,070 training, 137 validation, 146 test and 19 buffer examples. Composition boundaries are not verified, so this reduces but does not eliminate possible musical overlap.
- The 1,070 training examples now contain 1,213 half-flat notes and 1,219 half-sharp notes. This includes 1,075 new synthetic half-flat notes added only to training. Validation contains 24 half-flat and 157 half-sharp notes; test contains 15 half-flat and 100 half-sharp notes. These counts describe notes, not printed signs. Validation and test images and labels were left unchanged.
- During training, homr's existing loader filtered out one training staff because it exceeded its ledger-line limit. The actual training run therefore uses 1,069 staves with 1,211 half-flat notes and 1,219 half-sharp notes. The dataset and index still contain the 1,070 examples counted above.
- The saved dataset indices reference clean images only. As in the previous pilot, homr's training loader applies random temporary image transformations during training and validation loss calculation; the separate `staff_predict.py` recognition evaluation reads the saved clean images.
- Across the 1,353 examples in the three active splits, there are **1,252 half-flat notes and 1,476 half-sharp notes**. The 19 buffer examples are excluded from those totals.
- Split rationale: keep staves from the same source page and nearby page blocks together to reduce overlap; hold back a one-page buffer next to validation/test; leave validation and test unchanged to measure performance on held-out examples; add synthetic half-flats only to training to reduce the class imbalance without changing the test distribution. The selection also sought examples of half-flats in both held-out sets. Test still contains only 15 half-flat notes, so its class-specific results will be uncertain.
- Three proposed synthetic edits failed the token check and were not used. Source pages and exact image hashes do not overlap between splits; no training page is adjacent to a held-out page. This is not proof that distinct compositions or near-duplicate music are separated. Half-flat key signatures remain unsupported and excluded.
- The split is recorded in `staff_dataset_arabic_large/split_summary.json`; paths for the model are in `train.txt`, `validation.txt`, and `test.txt`.

## Larger-dataset training results

- Fine-tuning used the original model, training only the accidental embedding and output head, with batch size 4, learning rate 0.001, up to 60 epochs and patience 10. It stopped after epoch 29; the best validation checkpoint was epoch 19.
- On the 146 clean held-out test staves, complete-note recall rose from 94.77% to 98.02%. The original model recognized 0/15 half-flat and 0/100 half-sharp notes. The fine-tuned model recognized 8/15 half-flats (53.33% recall; 8/10, 80% precision) and 99/100 half-sharps (99% recall; 99/120, 82.5% precision). It confused 20 ordinary sharps with half-sharps. The half-flat test denominator is small.
- On 137 validation staves, complete-note recall rose from 93.04% to 97.88%. The fine-tuned model recognized 12/24 half-flat notes and 153/157 half-sharp notes; it made 17 half-flat and 178 half-sharp predictions.
- A supplementary pitch-only alignment of the test predictions found no additional half-flats with a correct pitch and half-flat but wrong duration: 8/15 matched both accidental and duration; the other seven had the wrong accidental (five ordinary flat, two no accidental token). One half-sharp had correct pitch and accidental but wrong duration: F4, reference eighth note, predicted sixteenth note, in `00012_L__3c2b63350a0c_system_004`. Thus 100/100 half-sharp references had the matching pitch and accidental under this supplementary alignment, versus 99/100 under the saved duration-sensitive metric. Repeated pitches make pitch-only sequence alignment potentially ambiguous; this is an additional check, not a replacement metric. See `experiment 2/final_test/duration_audit.json`.
- On the full 1,070-example training index, complete-note recall rose from 87.43% to 96.60%. Evaluation includes all 1,070 index examples, although training itself filtered one example and used 1,069. Training-set scores do not measure generalization.
- These results concern rendered single-staff images, not verified original book transcriptions or full-page recognition. Half-flat key signatures are excluded. Related pieces may still cross splits because composition boundaries are not verified. The checkpoint was selected by overall validation accuracy; class-specific performance was assessed afterward.
- Source files: `experiment 2/final_test/original_model.json`, `trained_model.json`, `experiment 2/baseline/validation.json`, `experiment 2/02_train/after_validation.json`, and `experiment 2/run/log_history.json`.

Sources: `dataset_arabic/half_sharp_rendered/summary.json`, its clean MusicXML references, `staff_dataset_arabic_large/staffs.csv`, `summary.json` and the individual exported MusicXML labels. Counts taken after the microtonal token audit.

## Experimental key-signature vocabulary

Added **16 experimental whole-signature tokens**: nine half-flat combinations found in the rendered staff labels, plus seven proposed single-note half-sharp signatures. `hb` means half-flat, `b` ordinary flat, and `h#` half-sharp.

| Token | Key signature |
|---|---|
| `keySignature_Bhb_Ehb` | B half-flat, E half-flat |
| `keySignature_Bb_Ehb` | B flat, E half-flat |
| `keySignature_Bhb` | B half-flat |
| `keySignature_Bhb_Eb` | B half-flat, E flat |
| `keySignature_Ehb` | E half-flat |
| `keySignature_Bb_Ehb_Ab` | B flat, E half-flat, A flat |
| `keySignature_Ehb_Fhb` | E half-flat, F half-flat |
| `keySignature_Bhb_Ehb_Ab` | B half-flat, E half-flat, A flat |
| `keySignature_Bhb_Ghb_Fhb` | B half-flat, G half-flat, F half-flat |
| `keySignature_Ch#` | C half-sharp |
| `keySignature_Dh#` | D half-sharp |
| `keySignature_Eh#` | E half-sharp |
| `keySignature_Fh#` | F half-sharp |
| `keySignature_Gh#` | G half-sharp |
| `keySignature_Ah#` | A half-sharp |
| `keySignature_Bh#` | B half-sharp |

At the initial addition stage, these were optional vocabulary entries, not yet connected or trained. Integration and training are described under experiment 3 below. The seven half-sharp entries represent one sign each and do not cover all possible combined key signatures. Existing model token IDs are unchanged; the previous fine-tuned checkpoint was verified to load with the original vocabulary.

## Experiment 3: key signatures and dataset version 2

The key vocabulary is now connected to the label parser, MusicXML export, checkpoint expansion and the training code, enabled with `HOMR_MICROTONAL_KEYS=1`. The earlier experiment-2 model keeps its default vocabulary. Fine-tuning for experiment 3 trains the rhythm embedding/output head in addition to the accidental layers, since key-signature tokens belong to the rhythm vocabulary. The encoder and decoder attention remain frozen. The supported vocabulary still contains the same 16 new tokens, not every possible microtonal combination.

Dataset: `staff_dataset_arabic_large_2`, clean single-staff images only. From the 496 systems previously excluded for half-flat keys, 487 passed the additional checks; the active splits include 464, with remaining examples buffered or removed as exact duplicates. Other multi-staff or invalid examples remain excluded. 80 accepted synthetic single-sign half-sharp-key examples were created, with each derived example kept in its parent's source split. The test class minimum refers to **notes**, including notes altered by the key signature, rather than independent printed glyphs.

Version 2 was rebuilt from the original clean staff images and labels, then resplit. Experiment-2 training-only half-flat edits were not reused in the new held-out sets. Consequently this is a newly prepared split, rather than a simple concatenation onto the previous training index.

| Split | Clean staff images | Half-flat notes | Half-sharp notes | Half-flat-key staves | Half-sharp-key staves |
|---|---:|---:|---:|---:|---:|
| Training | 1,318 | 1,129 | 1,669 | 281 | 50 |
| Validation | 283 | 225 | 355 | 52 | 13 |
| Test | 292 | 546 | 391 | 131 | 17 |
| Total active | 1,893 | 1,900 | 2,415 | 464 | 80 |

- Split uses 12-page source blocks, with training pages adjacent to validation/test buffered out. 38 source staff examples are buffered and six held-out duplicate images were removed. No exact image hash overlaps splits. Composition boundaries remain unverified, so this is not proof of independent musical pieces.
- The test set exceeds 100 reference notes of each new accidental class before model evaluation. All 16 microtonal-key tokens have training examples. Held-out examples were fixed before training and are identical for original-versus-trained comparisons.
- The run starts from the original pretrained checkpoint 396, not the experiment-2 model: the new split includes pages previously used for experiment-2 training. The experiment-3 test cannot therefore be treated as fresh for the experiment-2 checkpoint.
- Experiment outputs go to `exp 3`, with the prior `baseline`, `02_train`, and `final_test` result filenames. Key-signature exact-match accuracy is measured separately, including half-flat and half-sharp keys. Counts and synthesis details are in `staff_dataset_arabic_large_2/summary.json`; current run status is in `exp 3/status.json`.

### Experiment-3 held-out test findings

- Training stopped at epoch 21 and selected epoch 11 by overall validation accuracy. It started from pretrained checkpoint 396. The 292 test images and their reference labels are identical in the original-versus-trained evaluations.
- Complete-note recall rose from **82.70% to 91.81%** on the new test set. This test set differs from experiment 2, so the two experiments' percentages are not directly comparable. There are 6,579 reference test notes; the trained model matched 6,040 complete notes.
- Half-flat note recall: **318/546 = 58.24%**; precision: **318/380 = 83.68%**. Half-sharp note recall: **378/391 = 96.68%**; precision: **378/522 = 72.41%**. The original model recognized none of either new accidental class.
- Half-flat key signatures: **59/131 exact = 45.04%**. Half-sharp key signatures: **5/17 exact = 29.41%**. Combined microtonal-key exact-match accuracy: **64/148 = 43.24%**, up from zero. Ordinary-key exact matches improved from 126/144 to 144/144. The trained overall key-signature accuracy is 208/292 = 71.23%.
- Most failed key signatures became ordinary signatures, e.g. `keySignature_Bhb_Ehb` became `keySignature_-2` on 29 staves. The model learned some microtonal key signatures but has not solved their recognition. No predicted key token had invalid non-key fields in this evaluation.
- Supplementary pitch-only alignment found one correctly recognized half-flat note and one correctly recognized half-sharp note with the wrong duration. Repeated pitches can make that alignment ambiguous; this does not replace the main duration-sensitive metric.
- The test has 131 half-flat-key staves and only 17 synthetic half-sharp-key staves; counts above 100 for both accidental classes refer to notes, including inherited alterations from a key signature. Four of the nine supported half-flat signature combinations appear in this test. Labels are generated and composition boundaries remain unverified.
- Audit files: `exp 3/final_test/key_signature_audit.json` and `duration_audit.json`; primary results: `original_model.json` and `trained_model.json` in the same folder.

### Experiment-3 completed evaluation summary

All evaluations are complete. The missing trained-model training evaluation was resumed using the saved best checkpoint; no retraining was performed. All six JSON/CSV result pairs have matching image counts, and original/trained references match within each split.

| Split | Staff images | Original complete-note recall | Trained complete-note recall | Trained complete-note precision | Microtonal-key exact matches |
|---|---:|---:|---:|---:|---:|
| Train | 1,318 | 87.62% | 95.71% | 95.76% | 130/331 (39.27%) |
| Validation | 283 | 88.27% | 95.17% | 95.28% | 33/65 (50.77%) |
| Test | 292 | 82.70% | 91.81% | 91.84% | 64/148 (43.24%) |

Training-set performance measures fit to seen examples; use held-out test results for the presentation performance claims. Results are consolidated in `exp 3/results_summary.json`. The saved training outputs retain the previous filenames: `exp 3/02_train/after_train.json` and `after_train.csv`.

### Experiment-3 presentation

Created `Arabic_OMR_Experiment_3.pptx` (30 slides), black and white with bold emphasis and underlined titles. Includes pictures of all 16 new key tokens, split counts and per-signature occurrences, four successful test images each for half-flat notes, half-sharp notes, half-flat keys and half-sharp keys, all split metrics, and interpretation of errors, freezing, partial unfreezing, fair initialization and test reuse. All 59 correct half-flat-key test examples use the same `Bhb_Ehb` combination; the slides explicitly flag this limitation. Evidence paths and example positions are in `presentation/assets/experiment_3/example_manifest.json`. `Arabic_OMR_Experiment_3_Preview.pdf` is a Pillow layout preview, not an actual PowerPoint rendering.

### Paired experiment reports

Created `presentation/Experiment_2_Report.pdf` / `.docx` and `presentation/Experiment_3_Report.pdf` / `.docx`, dated 24 November 2026. Both use a formal black-and-white academic layout with 12-point serif body text. Report 1's next-stage recommendations explicitly correspond to the key-signature extension completed in Report 2. Report 2 distinguishes observed confusions from hypotheses about frozen layers, explains original-pretrained initialisation for a controlled comparison, and discusses validation-led tuning and an untouched final test collection. Sources, duration checks, dataset exclusions and the difference between note and key metrics are included. Generator: `presentation/build_experiment_reports.py`.

The reports were revised to include pictures from the matching PowerPoints: Experiment 2 has five illustrated test cases with prediction tables; Experiment 3 has the full 16-key picture catalogue and four successful test examples per variable. The same PDF/DOCX filenames were updated. Body text remains 12-point serif, black and white; figures have source labels and explanatory captions.

### Final continuation experiment: approved approach and preparation

Continue from `exp 3/run/best_model.pth`, respecting the instruction not to return to original pretrained weights. Preserve experiment 3's source assignments and keep its model/results as fallback. Generate additional clean, labelled musical staff examples rather than distorted duplicates. The user clarified that 1,700 training and 500 test targets refer to **images containing each category** (half-flat notes, half-sharp notes, half-flat keys, half-sharp keys), with overlapping categories allowed. This conflicts with 3,500 total unless many staves deliberately contain both key types through key changes. Retaining all 1,893 original images requires at least 5,814 total to satisfy the two key-image targets before any validation expansion. At that planning stage, the target choice was pending. It was subsequently resolved in favour of a larger total; the verified dataset and training details are recorded below.

Verified architecture: encoder is ConvNeXt, using `forward_intermediates(indices=[2])`. Stage 3 is unused. Selectively unfreeze **`encoder.model.stages.2.blocks.8`**, the last residual block in the final feature stage actually used. This allows limited adaptation of visual features for similar accidental shapes while leaving early features fixed. Unfreeze decoder blocks 6 and 7 (zero-based): sublayers 18–23, comprising self-attention, cross-attention and feed-forward operations. Continue training accidental and rhythm embeddings/output heads. Proposed learning rates: encoder 0.000002, decoder blocks 0.00001, embeddings/heads 0.0001. The structural check finds 13,039,644 trainable parameters out of 74,970,773. Exact names and counts are saved in `exp 4/layer_plan.json`.

Stratified source-label audit: 71 sampled images, 1,256 contextual note checks; saved tokens regenerate from XML with no mismatches. However, 55 positions in 14 images have a natural/no-alter pitch where the key or prior accidental suggests E/B half-flat, with no explicit cancellation. All flags are natural versus half-flat context; flags need visual/notation review and are not yet declared confirmed errors. See `exp 4/source_label_audit.json` and `exp 4/label_review/`. This exposes a limitation of checking token/XML consistency alone: both can share the same semantic issue. New synthetic references must enforce consistent key context, pitch alterations and displayed cancellations.

Rationale is a practical final continuation strategy, not a controlled isolated ablation: extra training, added data and partial unfreezing all change together. Select checkpoints using validation with class-sensitive note and microtonal-key measures while checking ordinary-note performance. Improvements are not guaranteed, and results cannot be attributed to one layer alone. Existing test material has already informed method choices; derivatives must stay in their parent's split and must not be described as new independent source music.

### Final dataset verified and continuation launched

The user chose to prioritise per-category image targets and allow more than 3,500 images. The verified dataset is `staff_dataset_arabic_large_3`, with **6,249 clean images**, retaining the prior source assignments. Validation targets are **250 images per category**, between the training and testing targets, while reusing only validation source groups. No source page or exact image hash crosses splits. Seventeen duplicate original images within their own splits were retained to preserve all existing examples; no generated duplicate images were accepted. Synthetic variations share source melodies and must not be presented as independent new compositions.

| Set | Images | Half-flat note images | Half-sharp note images | Half-flat-key images | Half-sharp-key images | Half-flat notes | Half-sharp notes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training | 4,387 | 3,335 | 3,905 | 1,700 | 1,700 | 11,560 | 11,226 |
| Validation | 718 | 482 | 622 | 250 | 250 | 1,871 | 1,790 |
| Testing | 1,144 | 968 | 1,032 | 500 | 500 | 3,463 | 3,153 |
| Total | 6,249 | 4,785 | 5,559 | 2,450 | 2,450 | 16,894 | 16,169 |

Images can contain both note classes, so these columns overlap. Generated additions: 3,069 training, 435 validation and 852 testing images (4,356 total), covering all supported microtonal key types with ordinary flats/sharps as confusable examples. The render checks enforce unchanged recorded pitches/durations, exact key token, one staff, ledger limits, both note classes and microtonal accidental context. Twelve initially rejected examples were repaired/regenerated and passed. 158 original images (83 train, 22 validation, 53 test) were re-rendered with explicit cancellation/accidental signs where required while preserving recorded absolute pitches; the earlier datasets and checkpoints are unchanged.

Continuation uses `exp 3/run/best_model.pth`, with the last active ConvNeXt block and final two complete decoder blocks unfrozen, plus the accidental/rhythm embeddings and heads. A GPU backward check confirmed gradients reach all selected parts while the unused encoder stage stays frozen. Outputs go to `exp 4`.

Checkpoint selection uses greedy recognition on a fixed stratified **validation-only subset**, including all supported microtonal types and ordinary-key controls; full validation is evaluated after training. The score averages half-flat F1, half-sharp F1, macro accuracy across microtonal key types and complete-note recall. A candidate must avoid a drop greater than two percentage points in overall or ordinary complete-note recall on that same subset. This explicitly checks false detections as well as missed targets and avoids a frequent-key-only score. Maximum 25 epochs, early-stopping patience 5, batch size 4; head/embedding LR 1e-4, decoder LR 1e-5, encoder LR 2e-6. The starting experiment-3 checkpoint is retained as the fallback if no candidate improves the guarded validation score. The final comparison baseline is experiment 3, despite the preserved filename `final_test/original_model.json`.

### Final continuation experiment: completed results

Outputs are in `exp 4`. The starting comparison checkpoint is the saved experiment-3 model, not original pretrained weights. Both models were evaluated on the identical expanded split. Changes combine additional synthetic data, extra training and partial unfreezing; this is not a causal single-layer ablation.

| Set | Images | Half-flat note images | Half-sharp note images | Half-flat-key images | Half-sharp-key images |
|---|---:|---:|---:|---:|---:|
| train | 4387 | 3335 | 3905 | 1700 | 1700 |
| validation | 718 | 482 | 622 | 250 | 250 |
| test | 1144 | 968 | 1032 | 500 | 500 |

| Set | Starting note recall | Final note recall | Final half-flat recall / precision | Final half-sharp recall / precision | Final micro-key exact accuracy |
|---|---:|---:|---:|---:|---:|
| train | 82.17% | 99.27% | 98.39% / 98.62% | 99.14% / 98.52% | 96.41% |
| validation | 84.19% | 98.59% | 97.97% / 98.34% | 98.27% / 98.43% | 95.60% |
| test | 81.08% | 98.63% | 97.43% / 97.12% | 98.57% / 96.37% | 96.10% |

Selected checkpoint: {"epoch": 19.0, "step": 20843, "selection_score": 0.9900430552577042, "source": "continued training"}

### Experiment 4: final report and full examples

The final deliverable is a professional black-and-white PDF and editable Word report, not a new PPT: `presentation/Experiment_4_Report.pdf` and `.docx`. It includes all four target statistics, architecture and exact unfrozen blocks, checkpoint selection, prior experiment motivation, test results, subgroup and duration analyses, all 16 key patterns, sixteen selected test examples, remaining key failures and two actual MuseScore comparison examples.

`full example/` holds predicted and reference MusicXML, actual reference input images and MuseScore renders. These two examples are selected successful validation cases from final epoch 19, not a representative test sample.

Final weight audit: 45 changed tensors, all in the approved trainable components; experiment-3 checkpoint unchanged. The exporter retains key half-flat −0.44/slash-flat while standalone half-flat note export uses −0.5; categorical token accuracy does not certify exact tuning in cents.

Final pitch-only supplementary duration audit: {"hb": {"correct_accidental_and_duration": 3374, "correct_accidental_wrong_duration": 9, "wrong_accidental": 80, "unaligned": 0}, "h#": {"correct_accidental_and_duration": 3108, "correct_accidental_wrong_duration": 9, "wrong_accidental": 35, "unaligned": 1}}. Repeated-pitch alignment can be ambiguous; primary metrics remain duration-sensitive.
