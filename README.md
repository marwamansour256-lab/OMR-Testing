# Arabic OMR dataset preparation

## For assessment

- Review the [evaluation results](exp%204/results_summary.json), [experiment documentation](exp%204/README.md), and [model/reference examples](exp%204/musescore_examples/).
- Source code, experiment settings, dataset provenance, HOMR modifications, and the small paired `staff_dataset/` sample are included in this repository.
- Download the [final Experiment 4 dataset](reproducibility/FINAL_DATASET.md): 6,249 staff images with MusicXML, token labels, and training/validation/test splits, including half-flat and half-sharp examples.
- Download the [final trained model](https://github.com/marwamansour256-lab/OMR-Testing/releases/tag/final-model-v1) if needed. Save `experiment-4-best-model.pth` as `exp 4/run/best_model.pth`; setup instructions and a checksum are provided with the release.

The final staff dataset and model are separate release downloads. Original full-page datasets, raw scans, and intermediate training checkpoints are excluded. Rerunning training or evaluation requires the dataset download and software setup.

Turn MusicXML files into paired score images and reference XML, with a clean baseline and independent distortions. Its input is the MusicXML that homr produces from the book pages (`split_pages.py`, then `run_homr.py`).

## What you get

For each input score, the builder saves:

- An unchanged, uncompressed reference MusicXML.
- Every rendered page, in the correct order.
- One clean image and eleven distorted variants per page and strength (see [Distortions](#distortions)).
- A manifest linking each complete set of pages to its reference.
- Seeds, transformation parameters, checksums, renderer identity, and failure logs.

Every distortion starts from the clean image. Only `book_scan` deliberately combines several. Rotation expands the canvas rather than cutting notes off. The XML never changes during augmentation.

**100 one-page scores yield 100 clean images plus 1,100 mild distorted images (2,200 with moderate too). These are still 100 underlying scores, not 1,200 independent pieces.** A two-page score yields two page images for each condition.

## Distortions

Strengths were measured on the 172 music pages of *The Collection of Classical Music in the Arab World* (scanned at 400 DPI, compared at 300 DPI with clean MuseScore pages). `mild` is about a typical book page and `moderate` about the worst 10% or beyond. Where the real effect is too faint to see (grain, blur), the setting is raised so it is visible; `book_scan` mild uses the measured values instead.

| Condition | Imitates | Measured on the book | mild | moderate |
|---|---|---|---|---|
| `rotation` | page placed crooked | 0.9° typical, 2.5° worst 10% | 0.5–1.5° | 1.5–3° |
| `warp` | page curling toward the fold | staves bend 0.3–0.8° | 1.5° slope at fold | 3.5° |
| `blur` | soft focus | like a 0.6 px blur | 1.25 px | 2 px |
| `shadow` | dark fold and uneven light | 5–7% lighting drop, dark fold | 30% at fold, 5% across | 50%, 8% |
| `noise` | grain, blotchy paper, dust | grain σ 2.5 | grain 6, blotches 6, specks | 10, 10, more specks |
| `fading` | grey paper and grey ink | paper 229, ink 65 | paper 229, ink 65 | paper 215, ink 100 |
| `ink_bleed` | thick, spread ink | staff lines 4–7 px (MuseScore: 2 px) | +2 px | +4 px |
| `show_through` | reverse side visible | 17–21 grey levels | 9% opacity | 16% |
| `text` | titles, composers, section labels, digits above notes, page number | every page has Arabic text; homr does not read it | title, composer, 2 labels, 6 digit groups | 5 labels, 25 digit groups |
| `jpeg` | phone or messaging compression | the book's JPGs are near lossless | quality 30 | quality 10 |
| `book_scan` | all of the above together | — | measured book values | moderate values |

Exact parameters for every image are stored in `score.json`. `text` uses titles, composers and section labels from the book (Noto Naskh Arabic font) and only writes in empty space, never over notes; the reference is unchanged because text is not graded. Not simulated: real perspective from photographing a page at an angle.

## Files included on GitHub

The repository includes the Python tools, experiment metrics and settings, accidental prototypes, and the small `staff_dataset/` example (about 9 MB), with paired PNG, MusicXML, and token files plus split lists and previews.

The full `dataset_arabic/`, raw scans, full-page images, generated predictions, model weights, checkpoints, virtual environment, and temporary renderer files stay local and are excluded through `.gitignore`. Existing local files are not deleted.

The split lists in `staff_dataset/*.txt` use paths relative to the repository root. Run commands from that root. These are example crops, not the full augmented dataset; their labels originate from the OMR/rendering pipeline and are not independently verified ground truth.

The complete modified HOMR source is included in [`homr_source/`](homr_source/). It already contains the half-flat, half-sharp, and microtonal key-signature changes used by the final model; no separate clone or manual override copying is required. See [source provenance and modifications](homr_source/OMR_MODIFICATIONS.md) and the [final-model test instructions](RUN_FINAL_MODEL.md).

## 1. Install

Use Python 3.14. Extract the ZIP and open a terminal in this folder.

```sh
python -m pip install -r requirements.txt
```

Install the desktop **MuseScore Studio** application too. Python packages alone do not install MuseScore.

The `text` distortion needs the Noto Naskh Arabic and DejaVu Sans fonts (on Ubuntu: `sudo apt install fonts-noto-core fonts-dejavu-core`).

Create a folder named `input_xml` beside this script and put the first-pass homr `.musicxml`, `.xml`, or `.mxl` files there. The input and output folders must be separate, not inside one another. XML files containing camera metadata are rejected.

## 2. Build the dataset with MuseScore

On a computer where MuseScore is on PATH (on this machine, `~/.local/bin/mscore` links to the AppImage in `~/Applications/`):

```sh
python dataset_builder.py build --input input_xml --output dataset --seed 42
```

Otherwise supply its executable path. For example, in Windows PowerShell (adjust the path to your installation):

```powershell
python dataset_builder.py build --input input_xml --output dataset --musescore "C:\Program Files\MuseScore 4\bin\MuseScore4.exe" --seed 42
```

On Linux without a display, add `--headless`. Some Linux installations may still require system Qt/font dependencies or a virtual display; the renderer log will show those errors.

The default resolution is 300 DPI. Each input goes through these steps:

1. **Clean-up.** OMR output can contain notes that are not valid music (a note chorded onto a rest, a rest inside a chord, a note with no pitch). MuseScore refuses the whole file because of them, so they are removed and each removal is listed in `score.json` under `cleanup`. Files without such notes are not modified.
2. **Render.** MuseScore imports the file once and exports both the PNG pages and a MusicXML of what it drew.
3. **Reference = MuseScore's export.** MuseScore fits measures that do not add up to their time signature to its rules on import, so the drawn notes can differ from the input. The re-export comes from the same import as the pages, so it describes the image exactly and is saved as `reference.musicxml`.
4. **Report the differences.** The input and reference pitches (including fractional alterations), onsets, durations and rests are compared and recorded in `score.json` under `import_check`, with full details in `import_difference.json`. Tied durations are merged; repeats are not unfolded. A change early in a measure shifts all later onsets, so the counts overstate the number of edited notes.

The original input is kept as `source.musicxml`. The comparison is **not proof that every glyph is drawn correctly**. Review microtonal accidentals visually, and check `microtones_in_input` against `microtones_in_reference`.

MuseScore's documented `-j` batch conversion and `-r` PNG resolution flags are used. One process is launched per score so failures and retries are isolated; no graphical clicks or website uploads are required.

Official command reference:
https://handbook.musescore.org/appendix/command-line-usage

## 3. Inspect the results

```sh
python dataset_builder.py preview --output dataset
python dataset_builder.py validate --output dataset
```

Open `dataset/preview.png` to see a zoomed view of the first page’s notation under each condition. Inspect actual full-resolution images too: a thumbnail can hide small accidental damage. Make sure the notation stays legible, particularly half-flats and half-sharps. These numerical severities are initial settings, not calibrated simulations of your scanned collection.

`validate` checks all referenced files and hashes. It does not measure model accuracy or certify musical transcription.

## 4. Resume or change distortions

To continue the same build after an interruption, use the same arguments plus `--resume`:

```sh
python dataset_builder.py build --input input_xml --output dataset --seed 42 --resume
```

Include `--musescore` again if it was needed. Completed scores are checked and skipped; unfinished scores are retried. Rendering settings and renderer identity must match. Use a new dataset folder for a changed renderer or resolution.

To add moderate variants without rendering XML again:

```sh
python dataset_builder.py augment --output dataset --severity mild moderate --seed 42 --workers 12
```

To isolate just rotation and blur:

```sh
python dataset_builder.py augment --output dataset --conditions rotation blur --severity mild --seed 42
```

`augment` replaces the active variant list; it always preserves the clean images and references. Old unused variant files may remain on disk. **Read only the manifest when evaluating; do not glob all image folders.** The same seed and software versions reproduce the same image bytes. Augmentation records retain Pillow and NumPy versions. Do not run multiple builders on the same output folder simultaneously.

## 5. Pass this dataset to the model later

`manifest.jsonl` is the main interface: one line per complete-score/condition group.

```json
{
  "score_id": "piece_abc123",
  "variant": "blur_mild",
  "reference_scope": "complete_score",
  "reference": "scores/piece_abc123/reference.musicxml",
  "pages": [
    {"page": 1, "image": "scores/piece_abc123/images/blur_mild/page_001.png"},
    {"page": 2, "image": "scores/piece_abc123/images/blur_mild/page_002.png"}
  ]
}
```

The actual file also includes checksums and exact distortion parameters. Paths are relative to the dataset directory, so you can move the dataset.

**Evaluate ALL pages in one group against that complete reference. Never compare one page to the entire XML.** A model runner should read the ordered page list, recognize the full score, and assemble its output in page order. If its page-level outputs each contain several parts, that assembly requires proper part alignment rather than simply concatenating every note; it will be implemented with the actual model interface.

`manifest.csv` is a page-level view for browsing. Its `reference_scope` is still `complete_score`.

The future evaluator will report clean and distorted conditions separately, with scores grouped by underlying piece. All variants of the same piece must stay together if creating train/test splits. Also group separately encoded copies of the same piece; this builder only deduplicates byte-identical reference documents within an input run.

## Output files

- `dataset.json`: settings and rendering identity.
- `manifest.jsonl`: complete-score/condition groups for model inference.
- `manifest.csv`: page inventory.
- `summary.json`: distinct scores, clean pages, groups, and total images.
- `last_run.json`: failures and exact duplicate inputs skipped in the latest build.
- `scores/<id>/source.musicxml`: the input exactly as given (e.g. homr's output).
- `scores/<id>/render_input.musicxml`: the input after clean-up, as sent to MuseScore.
- `scores/<id>/reference.musicxml`: MuseScore's export of what it drew; the reference for every image of this score, unchanged by distortions.
- `scores/<id>/score.json`: provenance, clean-up list, import comparison and all page metadata.
- `scores/<id>/render/renderer.log`: MuseScore output.
- `scores/<id>/render/import_difference.json`: input vs. reference notes, if they differ.

A build returns exit code 1 if any inputs failed, even if others succeeded; it does not silently count failed pieces as successes. Configuration/validation errors return 2. A reference/image modification causes validation to fail rather than silently adopting the change.

## Arabic half-flats

homr can only output `#`, `##`, natural, `b` and `bb`, so it reads every Arabic half-flat in the book as an ordinary flat. Without correction the references contain no Arabic notes at all. `restore_arabic_accidentals.py` puts them back before the dataset is built:

```sh
python restore_arabic_accidentals.py   # pages/ + input_xml/ -> input_xml_arabic/
python dataset_builder.py build --input input_xml_arabic --output dataset_arabic --headless --conditions
python dataset_builder.py augment --output dataset_arabic --severity mild moderate --workers 12
```

How it works:

1. homr's own staff and notehead detection is re-run on each page (cached in `homr_runs/geometry/`), so image staves line up with the staves in homr's XML.
2. Every accidental-sized symbol is classified as flat, half-flat (a flat with a bar across the stem), sharp or natural by nearest shape prototype. The prototypes in `arabic_accidental_prototypes.npz` come from clustering about 10,000 symbols from the book and labelling the clusters by eye.
3. **Key signatures:** key symbols are snapped to the steps of the key homr read (flats come in the order B E A D G C F). Symbols touching the clef are often missed, so each step is decided by votes over all staves with the same key. Every note of a half-flat step becomes a half-flat unless a written flat, natural or sharp before it overrides it in the measure.
4. **Half-flats before single notes** are matched to homr's notes by aligning noteheads with the XML pitches, and apply until the barline.

Half-flats are written as alter `-0.44` with the `slash-flat` symbol, which is how MuseScore stores the flat-with-a-bar sign used in the book; MuseScore then draws key signatures and accidentals as the book prints them. Treat any alter between -1 and 0 as a half-flat when scoring. The book uses no half-sharps.

`input_xml_arabic/report.csv` lists, per page, the half-flat key steps per staff and the notes changed; `input_xml_arabic/review/` marks every detected accidental on the page (red = half-flat, blue = flat, green = natural, orange = sharp).

Limitations: printed accidentals that touch a beam or note are not found, so a written ordinary flat in a half-flat key can become a half-flat. The image and reference of the built dataset still agree, because both come from the same MuseScore import. On pages where homr dropped staves (13 of 172), only key-signature half-flats are restored.

## Scientific scope

This creates a synthetic rendered benchmark. XML originally produced by homr is a pseudo-label relative to the original scan. It can nevertheless be the reference for the NEW rendered image, after checking rendering/import fidelity. It does not establish accuracy on the original books, and it can omit symbols homr missed in its first pass.

All generated pairs start with `reference_status: unreviewed_generated_pair`. Check a sample visually and deliberately add Arabic microtonal symbols. Distortions should resemble your actual scans. Neither an importer check nor a matching checksum makes a pair a human-verified reference.

## Included example and optional alternate renderer

`examples/notation_exercise.musicxml` is a newly authored four-measure notation exercise with ordinary accidentals, an E half-flat, a rest, and triplets. It is not presented as a real maqam composition. Regenerate it with `python make_example.py` if needed.

`demo_verovio/` contains a working example dataset made using **Verovio, not MuseScore**. It demonstrates the pipeline and transformations, not MuseScore rendering behavior. Its manifest explicitly records the different renderer. Do not mix these renderer domains in a benchmark without reporting them separately.

To try that optional renderer:

```sh
python -m pip install -r requirements-verovio.txt
python dataset_builder.py build --input examples --output another_demo --renderer verovio --reference-origin human_authored --dpi 150
python dataset_builder.py preview --output another_demo
```

CairoSVG requires a working system Cairo library; this alternate route is optional and may need extra installation on Windows. Verovio does not provide the MusicXML import re-export check used by the MuseScore adapter; the manifest records that limitation.

## Tests

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests cover deterministic transformations, preservation of source images/XML, multi-page grouping, missing/mutated references, failure accounting, numeric page ordering, and detection of changed microtonal pitches. MuseScore adapter tests use a test double: a real MuseScore installation was not available in the development environment. The optional Verovio rendering and generated demo were exercised separately.

Requirements specify compatible ranges, while `TESTED_ENVIRONMENT.json` records the tested versions. For a frozen experiment environment, capture your own `python -m pip freeze` alongside the dataset.

## Final Arabic microtonal recognition experiments

Completed experiment records are in `experiment 2/`, `exp 3/` and `exp 4/`. [Full MuseScore examples](full%20example/) contain actual predicted and reference XMLs plus matching images.

Experiment 4 continues the saved experiment-3 model, expands to 6,249 clean staff images and selectively updates the final active ConvNeXt block, last two transformer decoder blocks, and rhythm/accidental pathways. The fixed source split contains 4,387 training, 718 validation and 1,144 testing images. Its comparison baseline is experiment 3, despite the retained `final_test/original_model.json` filename. See `exp 4/results_summary.json` for all paired results and `exp 4/README.md` for experimental limitations.

The final staff dataset and trained model are available in the linked GitHub releases. Earlier large image datasets and intermediate checkpoints remain local. Knowledge, raw JSON/CSV results, references for illustrated examples, audits, configuration and preparation scripts are versioned. Dataset counts, ancestry and portable split lists are copied under `reproducibility/`; the complete modified HOMR source is bundled under `homr_source/`, with a separate modification snapshot in `reproducibility/homr_overrides/` and the exact upstream commit recorded. These records do not include the original source scans or model binaries.

Slides and written reports are kept locally and excluded from the current submission. To rebuild the final report locally after installing `requirements-report.txt`, run `python presentation/build_experiment_4_report.py` from the repository root. The report generator reads saved results and performs no training.
