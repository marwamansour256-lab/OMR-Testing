# Visual progress presentation

- `Arabic_OMR_Progress_Report.pptx`: 10 slides with editable text, diagrams, bars, and embedded speaker notes.
- `Arabic_OMR_Progress_Report.pdf`: static layout preview for quick viewing.
- `Slide_Overview.jpg`: overview of all slides.
- `Speaker_Notes.md`: short narration and additional facts for questions.
- `build_presentation.py`: generator using the repository’s actual saved results and images.

The deck is designed for approximately 8–10 minutes with minimal on-slide text.
To regenerate, run `python presentation/build_presentation.py` from the repository root in an environment with python-pptx and Pillow. The local full dataset and scan images are needed to rebuild the image crops. The delivered PPTX/PDF embed those images and can be opened independently.

The PDF and slide PNGs mirror the generator layout; they are not a Microsoft PowerPoint rendering. Results were read from saved files, not rerun. This presentation is saved locally and has not been pushed to GitHub.

## Experiment 3: microtonal key signatures

- `Arabic_OMR_Experiment_3.pptx`: 30 editable slides in black and white, with key-signature pictures, dataset statistics, 16 successful held-out examples, results and interpretation.
- `Arabic_OMR_Experiment_3_Preview.pdf`: PDF layout preview; not a PowerPoint rendering.
- `assets/experiment_3/example_manifest.json`: image paths, key-gallery sources and selected successful note positions.
- `build_experiment3_ppt.py`: rebuild with python-pptx and Pillow using the saved local experiment-3 results and dataset. The delivered PPTX embeds its images and opens independently.

Important finding: all 59 correct half-flat-key test examples use B half-flat + E half-flat. Possible explanations for weak recognition are presented as hypotheses; partial encoder unfreezing has not yet been tested.

## Paired academic reports

- `Experiment_2_Report.pdf` and `.docx`: larger-dataset accidental fine-tuning; its next-stage recommendations lead directly into Experiment 3.
- `Experiment_3_Report.pdf` and `.docx`: microtonal key-signature integration, expanded dataset, results, interpretation and proposed controlled partial-unfreezing study.
- `build_experiment_reports.py`: common content generator for both formats, using python-docx, ReportLab and saved project results.

Reports use A4 pages, black text, 12-point serif body text, numbered sections, simple tables and internal evidence references. PDF fonts are embedded Liberation Serif; editable Word reports request Times New Roman. The layout is formal academic styling, with no institutional branding or affiliation claimed. PDFs are directly typeset documents, rather than slide-layout previews.

The paired reports now include actual visual evidence from the PowerPoints. Experiment 2 includes five staff images with selected reference/original/fine-tuned note comparisons. Experiment 3 includes all 16 key-pattern pictures plus four successful test staff images per variable (half-flat notes, half-sharp notes, half-flat keys, half-sharp keys). Existing report filenames are retained in both PDF and Word formats.
