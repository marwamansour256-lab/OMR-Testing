#!/usr/bin/env python3
"""Validate the completed run, assemble report evidence and typeset deliverables."""
from pathlib import Path
import argparse, csv, hashlib, json, os, shutil, subprocess, sys, time

ROOT=Path(__file__).resolve().parent
EXP=ROOT/'exp 4'

def load(path):return json.loads(path.read_text())
def run(script,*args):
    subprocess.run([sys.executable,str(ROOT/script),*args],cwd=ROOT,check=True,
                   env={**os.environ,'MPLCONFIGDIR':'/tmp/omr_report_matplotlib'})

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');args=parser.parse_args()
    while True:
        status=load(EXP/'status.json')
        if status['status']=='failed':raise RuntimeError(status.get('error','Experiment failed'))
        if status['status']=='complete':break
        if not args.wait:raise RuntimeError('Evaluations have not completed')
        time.sleep(15)
    counts={'train':4387,'validation':718,'test':1144}
    pairs={'train':('baseline/train','02_train/after_train'),'validation':('baseline/validation','02_train/after_validation'),'test':('final_test/original_model','final_test/trained_model')}
    for split,paths in pairs.items():
        datasets=[load(EXP/(p+'.json')) for p in paths]
        for path,d in zip(paths,datasets):
            assert len(d['staffs'])==d['summary']['staffs']==counts[split]
            with (EXP/(path+'.csv')).open() as f:assert len(list(csv.DictReader(f)))==counts[split]
        assert [(s['image'],s['reference']) for s in datasets[0]['staffs']]==[(s['image'],s['reference']) for s in datasets[1]['staffs']]
    run('audit_final_subgroups.py');run('select_final_presentation_examples.py')
    selected=load(EXP/'run/selected_checkpoint.json');examples=load(ROOT/'full example/manifest.json')
    checkpoint_hash=hashlib.sha256((EXP/'run/best_model.pth').read_bytes()).hexdigest()
    assert selected['epoch']==examples['checkpoint_epoch'] and checkpoint_hash==examples['checkpoint_sha256']
    audit=load(EXP/'weight_update_audit.json')
    assert audit['snapshot']=='Final selected checkpoint after completed training' and not audit['unexpected_changed_tensors']
    assert audit['selected_checkpoint_sha256']==checkpoint_hash
    origin=load(EXP/'model_origin.json')
    assert hashlib.sha256((ROOT/'exp 3/run/best_model.pth').read_bytes()).hexdigest()==origin['sha256']
    assets=ROOT/'presentation/assets/experiment_4'
    for source in [EXP/'results_summary.json',EXP/'run/selected_checkpoint.json',EXP/'final_test/source_vs_generated.json',EXP/'final_test/duration_audit.json',EXP/'weight_update_audit.json']:
        shutil.copy2(source,assets/source.name)
    notes=ROOT/'presentation/Dataset_Notes_For_Later.md'
    marker='### Experiment 4: final report and full examples'
    if marker not in notes.read_text():
        with notes.open('a') as f:
            f.write('\n'+marker+'\n\nThe final deliverable is a professional black-and-white PDF and editable Word report, not a new PPT: `presentation/Experiment_4_Report.pdf` and `.docx`. It includes all four target statistics, architecture and exact unfrozen blocks, checkpoint selection, prior experiment motivation, test results, subgroup and duration analyses, all 16 key patterns, sixteen selected test examples, remaining key failures and two actual MuseScore comparison examples.\n\n')
            f.write('`full example/` holds predicted and reference MusicXML, actual reference input images and MuseScore renders. These two examples are selected successful validation cases from final epoch 19, not a representative test sample.\n\n')
            f.write('Final weight audit: 45 changed tensors, all in the approved trainable components; experiment-3 checkpoint unchanged. The exporter retains key half-flat −0.44/slash-flat while standalone half-flat note export uses −0.5; categorical token accuracy does not certify exact tuning in cents.\n\n')
            duration=load(EXP/'final_test/duration_audit.json')['summary']
            f.write('Final pitch-only supplementary duration audit: '+json.dumps(duration)+'. Repeated-pitch alignment can be ambiguous; primary metrics remain duration-sensitive.\n')
    run('presentation/build_experiment_4_report.py')
    final=load(EXP/'results_summary.json')['results']['test']['final_model']
    baseline=load(EXP/'results_summary.json')['results']['test']['starting_experiment_3']
    prep=f'''PRESENTATION PREPARATION — EXPERIMENT 4
28 November 2026

START HERE
Read Experiment_4_Report.pdf. Open the two model/reference comparisons in the
"full example" folder. The editable report is Experiment_4_Report.docx.

THE PROJECT IN ONE MINUTE
We adapted HOMR's single-staff recognition network to Arabic half-flat and
half-sharp notes and 16 supported microtonal key-signature patterns. Earlier
training missed half-flats, over-predicted half-sharps and struggled with keys.
We continued the saved experiment-3 model, added clean labelled variants and
allowed a limited part of the image encoder and decoder to adapt. We did not
restart from original pretrained weights and did not retrain page segmentation.

DATASET — CLEAN IMAGES ONLY
                         Train       Validation       Test       Total
Staff images              4,387          718          1,144       6,249
Images with HF notes      3,335          482            968       4,785
Images with HS notes      3,905          622          1,032       5,559
Images with HF keys       1,700          250            500       2,450
Images with HS keys       1,700          250            500       2,450
HF note occurrences      11,560        1,871          3,463      16,894
HS note occurrences      11,226        1,790          3,153      16,169
HF = half-flat; HS = half-sharp. Image-category columns overlap.
1,893 previous images retained; 4,356 generated additions; 158 originals
re-rendered with explicit cancellations while preserving recorded pitches.
All variants stay in their parent's original split. No page or exact image
crosses splits. Variants reuse melodies; they are not independent new music.

WHAT THE NETWORK DOES
The ConvNeXt CNN encoder turns pixels into visual numerical features. Token
embeddings separately turn preceding symbol IDs into numerical context. The
8-block transformer decoder combines both streams: self-attention uses earlier
symbols, cross-attention reads the image features, and feed-forward layers
transform that information. Output heads choose symbol fields. A key pattern
uses the rhythm pathway; a note accidental uses the accidental pathway.
Training uses reference preceding symbols; inference feeds back predictions.

WHAT WE UNFROZE AND WHY
Last active encoder block: encoder.model.stages.2.blocks.8.
Why this one? It directly supplies late visual features; later stage 3 is unused.
Last 2 decoder blocks: blocks 6 and 7, including self/cross attention and MLPs.
Also: accidental/rhythm embeddings and output heads.
13,039,644 of 74,970,773 parameters trainable (17.39%). Earlier features stay
fixed to limit change on a source-related dataset. LRs: encoder 0.000002;
decoder 0.00001; heads/embeddings 0.0001. Batch 4; max 25 epochs; patience 5.
Stopped at epoch 24; selected epoch {selected['epoch']:g} using validation only.

MAIN TEST RESULTS — SAME EXPANDED REFERENCES FOR BOTH MODELS
Complete-note recall: {baseline['complete_note_recall']:.2%} -> {final['complete_note_recall']:.2%}.
Half-flat recall / precision: {final['hb']['recall']:.2%} / {final['hb']['precision']:.2%}.
Half-sharp recall / precision: {final['h#']['recall']:.2%} / {final['h#']['precision']:.2%}.
Half-flat keys: {final['key_signatures']['half_flat_key']['exact']}/500 = {final['key_signatures']['half_flat_key']['accuracy']:.2%}.
Half-sharp keys: {final['key_signatures']['half_sharp_key']['exact']}/500 = {final['key_signatures']['half_sharp_key']['accuracy']:.2%}.
All microtonal keys: {final['key_signatures']['microtonal_exact']}/1000 = {final['key_signatures']['microtonal_accuracy']:.2%}.
Recall: of the true targets, how many were found?
Precision: of the predictions of that class, how many counted as correct?
A complete note needs correct duration, pitch and accidental. A correct key
means the complete key token sequence matches, not that all later notes match.

QUESTIONS TO EXPECT
Why single staves? They match the recogniser's input; segmentation is separate.
Why freeze earlier? Preserve pretrained knowledge and limit adjustable weights
on a smaller dataset. It was a sensible baseline, not a proven optimum.
Why unfreeze now? Similar shapes and key/context integration may need internal
adaptation. More balanced coverage and small learning rates support a cautious
final continuation. Freezing is not proven to be the sole source of past errors.
Why not all layers? Limit the scope of change and monitor ordinary-note skill.
Is retraining leakage? Reusing training data is normal; test data did not update
weights. However, prior test observations influenced design, so the final test
is exploratory rather than a fresh independent confirmation.
Did unfreezing cause the gain? We cannot isolate that: data, reference repairs,
extra training and trainable layers changed together. One run, one seed.

LIMITS TO STATE CLEARLY
Clean rendered benchmark, not proven real-scan accuracy. Composition boundaries
are unverified. Generated variants share source music. Only 16 predefined whole
key patterns are supported. Selected successful examples do not replace the
aggregate metrics. Remaining ordinary/microtonal confusions are in the report.
The exporter uses -0.44/slash-flat for half-flat keys and -0.5 for standalone
half-flat notes; categorical token accuracy does not certify tuning in cents.

EVIDENCE TO OPEN
exp 4/results_summary.json — all paired results.
exp 4/final_test/trained_model.json and .csv — final test predictions.
exp 4/final_test/original_model.json — EXPERIMENT 3 baseline, not pretrained.
exp 4/final_test/duration_audit.json — sign correct but duration wrong checks.
exp 4/final_test/source_vs_generated.json — source versus variant results.
full example/ — actual model XMLs, references, input images, MuseScore renders.
presentation/Dataset_Notes_For_Later.md — accumulated decisions and statistics.
reproducibility/ — source overrides, dataset provenance and split inventories.
'''
    (ROOT/'presentation/Presentation_Preparation.txt').write_text(prep)
    validation={'all_six_result_pairs_validated':True,'split_images':counts,'paired_references_identical':True,'original_checkpoint_preserved':True,'selected_checkpoint_epoch':selected['epoch'],'checkpoint_sha256':checkpoint_hash,'full_xml_examples_match_final_checkpoint':True,'report_pdf':'presentation/Experiment_4_Report.pdf','report_docx':'presentation/Experiment_4_Report.docx','publication_receipt':'The verified GitHub commit is recorded locally in .git/omr_publication_receipt.json after publication'}
    (EXP/'delivery_status.json').write_text(json.dumps(validation,indent=2)+'\n')
    readme=ROOT/'README.md';marker='## Final Arabic microtonal recognition experiments'
    if marker not in readme.read_text():
        with readme.open('a') as f:
            f.write('\n'+marker+'\n\nCompleted experiment records are in `experiment 2/`, `exp 3/` and `exp 4/`. The final report is [Experiment 4](presentation/Experiment_4_Report.pdf), with an [editable Word version](presentation/Experiment_4_Report.docx). [Full MuseScore examples](full%20example/) contain actual predicted and reference XMLs plus matching images.\n\n')
            f.write('Experiment 4 continues the saved experiment-3 model, expands to 6,249 clean staff images and selectively updates the final active ConvNeXt block, last two transformer decoder blocks, and rhythm/accidental pathways. The fixed source split contains 4,387 training, 718 validation and 1,144 testing images. Its comparison baseline is experiment 3, despite the retained `final_test/original_model.json` filename. See `exp 4/results_summary.json` for all paired results and the report for limitations.\n\n')
            f.write('Large image datasets and model binaries remain local. Knowledge, raw JSON/CSV results, references for illustrated examples, audits, configuration and preparation scripts are versioned. Dataset counts, ancestry and portable split lists are copied under `reproducibility/`; modified files from the ignored upstream HOMR clone are preserved in `reproducibility/homr_overrides/` with its exact upstream commit. These records do not include the original source scans or model binaries.\n\n')
            f.write('To rebuild the final report after installing `requirements-report.txt`, run `python presentation/build_experiment_4_report.py` from the repository root. The report generator reads saved results and performs no training.\n')
    print('All result pairs validated; final report and Word document created.',flush=True)

if __name__=='__main__':main()
