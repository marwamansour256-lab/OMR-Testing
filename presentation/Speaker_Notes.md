# Arabic OMR progress report — speaker notes

10 slides · approximately 9 minutes. Slides use saved results; no model reruns were performed.

## 1. Teaching OMR to read Arabic accidentals

Today I will show the work from scanned Arabic scores through dataset creation and the first fine-tuning experiment. My focus is on half-flat and half-sharp accidentals. I have built a full-page synthetic dataset and a smaller single-staff pilot. The model can learn the new classes on training examples, and validation improves, but the held-out test result is mixed. This is a progress report, not a claim that the recognition problem is solved. The figures throughout are from saved runs, not experiments rerun for this presentation. About 35 seconds.

Evidence: Evidence: local OMR-Testing repository; saved experiments, dataset manifests, and score images.

## 2. What I built: a path from scan to experiment

The input is the scanned book The Collection of Classical Music in the Arab World. I split the scanned spreads and run homr to obtain an initial MusicXML transcription. I then restore missing half-flats using symbol shapes and page geometry. There are two outputs: a large rendered and augmented page dataset, and a small single-staff dataset used in the learning pilot. MusicXML from homr is a pseudo-label relative to the original scan. Re-rendering makes image-label pairs for the synthetic experiment, but does not prove that the original music was transcribed correctly. About 50 seconds.

Evidence: Sources: split_pages.py; run_homr.py; restore_arabic_accidentals.py; dataset_builder.py; staff_dataset.py; staff_tokens.py.

## 3. Recovering the half-flats in the source labels

The original homr accidental vocabulary did not represent half-flats and half-sharps. For the source-label restoration step, I used visually reviewed shape prototypes with the detected staves and note positions. Corrections propagate through the key signature or through the rest of a measure as appropriate. Across 172 processed pages, the report records 556 detected half-flat signs and 2,256 note alterations. One sign can affect many notes, so these are different counts. Thirteen pages have staff-count mismatch flags. These are automated corrections that still need expert review. The -0.44 value is this project’s MuseScore slash-flat encoding, not a universal tuning claim. About 55 seconds.

Evidence: Sources: restore_arabic_accidentals.py; input_xml_arabic/report.csv. Counts are automated pipeline outputs.

## 4. One score, many controlled image conditions

This is the larger dataset-generation branch, separate from the 44-staff fine-tuning pilot. Here I show the same region of one rendered score under six saved conditions. There are 164 unique source scores, 297 clean pages, and 6,831 images in total. The manifest records eleven distortion families at mild and moderate strengths, plus the clean version. The labels stay fixed while the image changes. Variants of a score are correlated, not independent pieces, and must remain in the same split. Eight inputs failed rendering. The current fine-tuning results are on clean staff images; I have not demonstrated robustness across these distortions. About 55 seconds.

Evidence: Sources: dataset_arabic/summary.json; manifest.jsonl; last_run.json; images from score 00023_L (page 1).

## 5. The learning pilot uses 44 clean staff images

For the first learning experiment I prepared 44 clean, rendered single-staff examples: 26 training, eight validation, and ten test images. They come from 23, three, and four source book pages respectively. Splitting happens by source page before cropping, and pages next to validation or test pages are excluded from training. This reduces leakage but is not a verified split by musical composition. Half-sharps were synthetically inserted; staves with half-flat key signatures were excluded. I added hb and h# to the accidental vocabulary and trained only the accidental embedding and output head. The rest of the model was frozen. Settings were learning rate 0.001, batch size four, and at most 60 epochs; early stopping ended at epoch 30 and the selected checkpoint was epoch 20. About 65 seconds.

Evidence: Sources: staff_dataset/staffs.csv; splits.json; experiments/02_train/run/settings.json; checkpoints/checkpoint-210/trainer_state.json.

## 6. First check: can the new symbols be learned?

I first trained on just five staff examples and evaluated on those same examples. Complete-note recall rose from 88.52 percent to 98.36 percent. The model recovered all eight reference half-flat notes and all three half-sharp notes in this tiny set. Half-flat precision was eight out of nine, because one extra prediction remained. This is a learning and implementation sanity check: it tells us the new classes can be represented and fitted. It is not evidence of generalization. A complete-note match here requires duration, pitch and accidental to match. About 45 seconds.

Evidence: Sources: experiments/01_tiny_check/before.json and after.json; staff_dataset/tiny_check.txt. Same training examples before/after.

## 7. Validation improves after the pilot fine-tuning

On the full pilot, training complete-note recall increased from 93.34 to 98.87 percent, while validation increased from 91.44 to 94.65 percent. That validation gain is 3.21 percentage points, or six additional complete-note matches out of 187 reference notes. On validation, half-flat recall is two out of five, and half-sharp recall is two out of three. Those are small denominators. Training performance is much stronger than performance on unseen pages, which motivates a separate test evaluation. These are complete-note recall scores on rendered staffs, not full-page scan accuracy or exact-piece accuracy. About 55 seconds.

Evidence: Sources: experiments/baseline/{train,validation}.json; experiments/02_train/after_{train,validation}.json. Metric: complete-note recall.

## 8. The test result is mixed

The held-out test set has ten staff images from four source pages and 248 reference notes. Complete-note recall falls from 91.13 to 90.32 percent: 226 correct notes before versus 224 after. The fine-tuned model finds three of eight half-flat notes, but makes nine half-flat predictions overall, so precision is 33.33 percent. It correctly recognizes none of the four half-sharp notes; there is also one false half-sharp prediction. The original model emitted neither new accidental class. The useful finding is partial transfer of half-flats, but no overall test improvement and no demonstrated half-sharp transfer. Larger, reviewed test data are needed before drawing broad conclusions. About 65 seconds.

Evidence: Sources: experiments/final_test/original_model.{json,csv}; trained_model.{json,csv}. 248 reference notes, four source pages.

## 9. A concrete failure: flats become half-flats

This is test staff 00017_R_s10. The fine-tuned model correctly identifies its two reference half-flat notes, but also turns six ordinary flat notes into half-flats. The excerpt shows the first predicted note: the reference is a sixteenth-note C5 with an ordinary flat, while the prediction changes the accidental to hb. On this staff, complete-note matches drop from 25 of 27 to 21 of 27. The overall improvement in detecting a rare class therefore comes with false positives on a related common class. I interpret this as a class-confusion and generalization problem, rather than treating recall alone as success. About 60 seconds.

Evidence: Sources: staff_dataset/test/00017_R_s10.png; experiments/final_test/{original_model,trained_model}.json. Exact token excerpts.

## 10. What is ready — and what I will improve next

The completed work is a reproducible dataset-generation pipeline, a half-flat restoration approach, a 44-staff pilot, and an initial fine-tuning comparison with saved predictions. The main finding is that the new classes can be learned, but the current model does not yet improve the held-out test score. My next priorities are expert review of source labels, more diverse and balanced accidental examples, and a retraining comparison that monitors precision as well as recall. I also want verified piece-level splits, a fresh held-out set for the next iteration, and later real-scan and distortion evaluation. The modified homr checkout and training weights remain local, so packaging those code changes is still needed for full reproducibility. I would like to discuss the annotation priority with you. About 55 seconds.

Evidence: Sources: repository scripts and saved outputs shown on slides 2–9. Next steps are proposals, not completed experiments.

## Extra details for questions

- Full dataset: 164 source scores, 297 clean pages, 6,831 total images. 11 distortion families × 2 strengths + clean = 23 condition groups per score. Eight renderer failures are listed in last_run.json.
- Restoration: 172 rows, 556 detected half-flat signs, 80 of 91 inline signs matched, 571 key-half-flat staff assignments, 2,256 note changes, 13 staff-count mismatch flags. Automated counts do not establish correctness.
- Split: 26/8/10 staff images from 23/3/4 actual source pages. Page separation and neighbour exclusion reduce leakage; distinct compositions have not been independently verified.
- Fine-tuning: accidental embedding + accidental output head only. Learning rate 0.001; batch 4; maximum 60 epochs; patience 10; stopped epoch 30; selected checkpoint at epoch 20.
- Complete-note recall is the number of exact aligned (duration, pitch, accidental) note matches divided by reference notes. Precision uses predicted notes as denominator. The scorer uses SequenceMatcher; these metrics are not page accuracy, piece accuracy, or independent expert transcription scores.
- Accidental scoring uses sounding accidentals, including inheritance within measures; it does not count only visible glyphs.
- On the tiny learning check, half-flat precision is 8/9 (88.89%); half-sharp precision is 3/3. Full training half-flat recall is 21/21; half-sharp recall is 11/13. Validation recall is 2/5 and 2/3. Test recall is 3/8 and 0/4.
- Source labels originate from homr and automated restoration. Synthetic render-label consistency is not independent ground truth for the original scans. Half-sharps are synthetic, and half-flat key-signature staves are outside the pilot.
- The GitHub repository currently excludes homr_source, including local modifications to vocabulary, parsing, XML generation, model loading, and training. Archive or export these modifications before claiming full reproducibility.
- These slides summarize existing saved evidence. The full-page distortion dataset has not been shown to improve robustness by this pilot.

Repository: https://github.com/marwamansour256-lab/OMR-Testing
