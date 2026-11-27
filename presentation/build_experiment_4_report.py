#!/usr/bin/env python3
"""Typeset the final continuation report from completed, paired saved results."""
from pathlib import Path
import json, re, html, sys, shutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, '/tmp/omr_report_deps')
from PIL import Image as PILImage, ImageDraw, ImageFont
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image, Spacer, PageBreak, KeepTogether
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

OUT = ROOT / 'presentation'
ASSETS = OUT / 'assets/experiment_4'
EXP = ROOT / 'exp 4'
blocks = []

def load(path): return json.loads((ROOT / path).read_text())
def pct(v): return f'{v:.2%}' if v is not None else 'n/a'
def h(text): blocks.append(('h', text))
def p(text): blocks.append(('p', text))
def page(): blocks.append(('page',))
def table(caption, headers, rows, widths=None): blocks.append(('table', caption, headers, [[str(x) for x in row] for row in rows], widths))
def fig(path, caption, height=1.6): blocks.append(('fig', str(path), caption, height))
def keyname(token): return token.removeprefix('keySignature_').replace('_', ' + ')
def note(text): return text.replace('note_', '').replace('_', 'natural') if text else 'not aligned'

def make_graphics(results, history):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif', 'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False})
    epochs = [0] + [r['epoch'] for r in history]
    baseline = load('exp 4/selection/baseline.json')['summary']
    summaries = [baseline] + [r['summary'] for r in history]
    f, ax = plt.subplots(figsize=(8,3.7))
    for values, label, style in [([s['hb']['f1'] for s in summaries], 'Half-flat F1', '-'), ([s['h#']['f1'] for s in summaries], 'Half-sharp F1', '--'), ([s['key_signatures']['microtonal_macro_accuracy'] for s in summaries], 'Macro key accuracy', ':'), ([s['complete_note_recall'] for s in summaries], 'Complete-note recall', '-.')]:
        ax.plot(epochs, values, style, color='black', label=label, linewidth=1.4)
    ax.axvline(load('exp 4/run/selected_checkpoint.json')['epoch'], color='0.5', linewidth=.8)
    ax.set(xlabel='Epoch (0 = experiment-3 starting checkpoint)', ylabel='Validation selection metric', ylim=(0,1.04))
    ax.legend(loc='lower right', fontsize=9, frameon=False); f.tight_layout(); f.savefig(ASSETS/'validation_selection.png', dpi=190); plt.close(f)
    a,b = results['test']['starting_experiment_3'],results['test']['final_model']
    labels=['Half-flat\nrecall','Half-flat\nprecision','Half-sharp\nrecall','Half-sharp\nprecision','Half-flat\nkey exact','Half-sharp\nkey exact']
    def values(s): return [s['hb']['recall'],s['hb']['precision'],s['h#']['recall'],s['h#']['precision'],s['key_signatures']['half_flat_key']['accuracy'],s['key_signatures']['half_sharp_key']['accuracy']]
    f,ax=plt.subplots(figsize=(8,3.6)); xs=list(range(6))
    ax.bar([x-.19 for x in xs],values(a),.36,color='white',edgecolor='black',hatch='///',label='Starting experiment 3')
    ax.bar([x+.19 for x in xs],values(b),.36,color='black',label='Final continuation')
    ax.set_xticks(xs,labels); ax.set(ylim=(0,1.12),ylabel='Proportion correct');ax.legend(frameon=False,fontsize=9,loc='upper center');f.tight_layout();f.savefig(ASSETS/'test_comparison.png',dpi=190);plt.close(f)
    im=PILImage.new('RGB',(1800,700),'white');d=ImageDraw.Draw(im)
    regular='/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf'
    bold='/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf'
    title=ImageFont.truetype(bold,37);body=ImageFont.truetype(regular,30)
    columns=[(45,'1  IMAGE ENCODER',['Clean single-staff pixels','ConvNeXt visual features','+ spatial position information','Last ACTIVE block adapts']), (650,'2  TRANSFORMER DECODER',['Previous symbol embeddings','+ encoded image information','Self / cross attention + MLP','Last 2 of 8 blocks adapt']), (1260,'3  SYMBOL OUTPUT',['Rhythm (including key tokens)','Pitch and accidental','Articulation / slur / position','Symbols exported to MusicXML'])]
    for x,titletext,lines in columns:
        d.text((x,70),titletext,font=title,fill='black');d.line((x,124,x+485,124),fill='black',width=2)
        for j,line in enumerate(lines): d.text((x,165+j*65),line,font=body,fill='black')
    for x in [565,1170]:d.line((x,300,x+62,300),fill='black',width=3);d.polygon([(x+62,300),(x+45,290),(x+45,310)],fill='black')
    d.text((45,515),'Two numeric streams: visual features describe the image; token embeddings describe preceding symbols.',font=body,fill='black')
    d.text((45,575),'Training: reference preceding symbols guide prediction. Inference: generated symbols are fed back step by step.',font=body,fill='black')
    im.save(ASSETS/'architecture.png')

def content():
    completed=load('exp 4/results_summary.json')
    assert completed['status']=='complete'
    result=completed['results']; data=completed['data_summary']; selected=completed['selected_checkpoint']
    a,b=result['test']['starting_experiment_3'],result['test']['final_model']
    subgroups=load('exp 4/final_test/source_vs_generated.json')
    duration=load('exp 4/final_test/duration_audit.json')['summary']
    examples=load('presentation/assets/experiment_4/test_example_manifest.json')
    diversity=load('staff_dataset_arabic_large_3/source_diversity.json')
    history=load('exp 4/run/selection_history.json')
    make_graphics(result,history)
    h('Abstract')
    p(f'This final experiment investigated whether Arabic microtonal optical music recognition could improve by continuing the saved experiment-3 model with a larger, more evenly covered dataset and selective visual and sequence adaptation. The dataset contains <b>6,249 clean single-staff images</b>, including 4,356 generated variants kept within their source splits. The last active ConvNeXt block, the final two decoder blocks, and the accidental and rhythm embeddings/output heads were updated. Training stopped at epoch {history[-1]["epoch"]:g}; validation selected epoch {selected["epoch"]:g}. On the same 1,144 expanded test images, complete-note recall changed from <b>{pct(a["complete_note_recall"])} to {pct(b["complete_note_recall"])}</b>. Final half-flat recall/precision were {pct(b["hb"]["recall"])} / {pct(b["hb"]["precision"])}, and half-sharp recall/precision were {pct(b["h#"]["recall"])} / {pct(b["h#"]["precision"])}. Exact microtonal-key sequence accuracy was {pct(b["key_signatures"]["microtonal_accuracy"])}. These are results on rendered, source-related examples; they do not establish performance on independently collected scans or isolate the effect of unfreezing alone. [1–6]')
    page();h('1. Research question and progression')
    p('The project adapts HOMR’s staff-recognition network to half-flat (hb) and half-sharp (h#) notation. A half-flat lowers a pitch by one quarter-tone; a half-sharp raises it by one quarter-tone. A local accidental modifies a note in context, whereas a key signature establishes alterations for specified pitch letters. Recognising a key token and correctly identifying every affected note are separate tasks.')
    p('Experiment 2 used single staves without the unsupported microtonal keys. Its test half-sharp recall was 99.00% but precision was 82.50%; half-flat recall was 53.33% and precision 80.00%, based on just 15 half-flat references. Experiment 3 added 16 whole-key patterns and restored suitable excluded staves. Its 292-image test achieved half-flat recall/precision of 58.24% / 83.68% and half-sharp recall/precision of 96.68% / 72.41%; key accuracy remained 45.04% for half-flat keys and 29.41% for half-sharp keys. These figures describe different earlier test sets and must not be presented as a direct experiment-2-to-4 leaderboard. [7, 8]')
    p('The final run therefore addresses missed half-flats, false half-sharps and weak key-pattern coverage together. Following the agreed constraint, it <b>continues experiment 3’s saved weights</b>; it does not reload the original pretrained model. The starting checkpoint remains the fallback. This is one practical continuation experiment, rather than a controlled comparison that changes only one factor.')
    h('2. Dataset and reference preparation')
    p('Single-staff images match the recognition network’s input. Page segmentation is outside this experiment: full rendered pages are first divided into staff systems. The earlier collection comprised 164 score references rendered into 302 clean page images. Experiment 2 initially excluded 496 systems with microtonal keys because its label vocabulary and conversion pathway could not express those keys, rather than because full pages were intrinsically unreadable. Experiment 3 introduced the key representation and restored 487 eligible systems before buffering and duplicate checks; its active dataset contained 1,893 images. [7, 8]')
    p('The final dataset, staff_dataset_arabic_large_3, retains those 1,893 source examples and adds 4,356 variants. Only saved <b>clean images</b> enter the statistics. Saved distorted versions are excluded. Temporary training-loader transformations are separate from this saved image count.')
    table('Table 1. Images containing each target category; columns overlap.', ['Set','All images','Half-flat notes','Half-sharp notes','Half-flat keys','Half-sharp keys'],[[s.title(),f"{d['images']:,}",f"{d['half_flat_note_images']:,}",f"{d['half_sharp_note_images']:,}",f"{d['half_flat_key_images']:,}",f"{d['half_sharp_key_images']:,}"] for s,d in data['splits'].items()]+[['Total','6,249','4,785','5,559','2,450','2,450']], [.17,.13,.18,.18,.17,.17])
    table('Table 2. Note occurrences and generated additions, a different counting unit.', ['Set','Half-flat notes','Half-sharp notes','Added images','Repaired originals'], [[s.title(),f"{d['half_flat_notes']:,}",f"{d['half_sharp_notes']:,}",f"{d['generated_images']:,}",str(d['repaired_original_images'])] for s,d in data['splits'].items()]+[['Total','16,894','16,169','4,356','158']], [.20,.20,.20,.20,.20])
    p('The agreed targets count images containing a category, not individual notes: at least 1,700 training and 500 testing images per category. Validation was set to at least 250 per category, providing substantial coverage while preserving source separation. A staff may contain both note classes; a single-signature staff cannot simultaneously count as both half-flat-key and half-sharp-key material. Thus 3,500 total images could not meet the requested key-image targets, and a larger total was explicitly chosen.')
    h('2.1 Why these splits were retained')
    p('Original source assignments were preserved from experiment 3. The earlier split grouped 12 consecutive source-book page sides, kept staves from each page together and buffered nearby training pages. Each generated variant inherits its parent’s split. Moving previously trained staves into a renamed test folder would not produce a fresh test. Verification found no source-page or exact-image-hash overlap between active splits. Seventeen duplicated original images remain within their own splits to preserve the existing material; generated duplicate images were rejected.')
    table('Table 3. Source diversity is smaller than the image total.', ['Set','Images','Parent staff families','Source page sides'],[[s.title(),d['images'],d['source_staff_families'],d['source_page_sides']] for s,d in diversity.items()],[.22,.22,.30,.26])
    p('Composition boundaries are unverified. Variants share melodic material and are not independent new scores. Existing test results also informed earlier design choices. Consequently, the test is a source-separated exploratory comparison on expanded rendered material, not a fresh independent confirmation.')
    h('2.2 Label review, rendering and repairs')
    p('A stratified review examined 71 source staves and 1,256 contextual note positions. Token/XML round trips matched, but 55 positions in 14 sampled images showed a natural recorded pitch under a half-flat key or previous half-flat without an explicit cancellation. This demonstrates why agreement between generated tokens and XML alone is insufficient. The subsequent preparation re-rendered 158 original images with explicit cancellation or accidental signs while preserving recorded pitches and durations. The previous dataset remains unchanged.')
    p('Generated examples retain source melodic and rhythmic outlines while changing supported key patterns and explicit accidental contexts. Ordinary flats, sharps and naturals supply confusable alternatives. MuseScore produces the clean engraving; the procedure does not create arbitrary visual distortions. Acceptance checks cover XML/exported note agreement, exact key token, one staff, ledger limits and contextual accidental consistency. Twelve initially rejected renders were repaired or regenerated. These checks improve internal consistency but do not substitute for independent musicological annotation.')
    page();h('3. Model architecture: what learns what')
    fig(ASSETS/'architecture.png','Figure 1. The actual image-to-symbol pathway. The encoder is a ConvNeXt CNN; the sequence decoder is a transformer. Both are parts of the neural network.',2.6)
    p('<b>Encoder.</b> The staff image becomes a spatial grid of numerical visual features. HOMR’s active encoder is ConvNeXt tiny, followed by a projection and spatial position information. Feature extraction requests stage index 2, producing the final active visual stage; the later stage index 3 is unused in this pathway. The active image features are supplied to the decoder, rather than first being converted into named musical symbols. [5]')
    p('<b>Token embeddings.</b> A separate numerical stream describes preceding symbols. An embedding is a learned lookup from a token ID to a vector; it is not a second image encoder. During teacher-forced training, previous reference symbols provide sequence context. During inference, the model feeds back previously generated symbols, starting with a start token. Thus the decoder receives both visual numbers and symbolic-context numbers, serving different purposes. [5]')
    p('<b>Eight transformer decoder blocks.</b> Self-attention uses preceding sequence context. Cross-attention connects that context to locations in the encoded staff image. A feed-forward sublayer transforms the combined representation. This repeated processing helps predict what symbol comes next. The final output pathways predict rhythm, pitch, accidental, articulation, slur and position fields. A complete key signature is represented in the rhythm vocabulary, whereas a note’s half-flat/half-sharp belongs to the accidental vocabulary. [5]')
    p('The recorded configuration uses a 256 × 1,280 input canvas, 512-dimensional visual/decoder representations, eight attention heads per decoder block and a maximum sequence length of 608 symbols. A feature vector is therefore a collection of learned numerical measurements, not a named musical symbol. The decoder combines these measurements with embedded preceding symbols before choosing output fields. These recognition limits should not be confused with support for unrestricted full-page scores.')
    p('Predicted symbol fields are converted into MusicXML using the existing HOMR exporter. Successful recognition is evaluated from predicted symbol sequences, not by comparing the appearance of two rendered images pixel by pixel. MuseScore may change spacing and line wrapping without changing the notes. The exporter retains the project’s established half-flat key convention (key-alter −0.44 with slash-flat), whereas standalone hb note export uses −0.5; h# uses +0.5. The parser groups fractional negative alterations into the hb category. MuseScore may consequently draw a different half-flat glyph for an exported note than the source’s slash-flat. Thus token accuracy does not establish exact tuning in cents, numeric identity of every MusicXML alteration or identical engraving; this export convention remains a documented limitation.')
    h('3.1 What was unfrozen, and why')
    table('Table 4. Exact components allowed to change.', ['Component','Updated portion','Learning rate'],[['Visual encoder','encoder.model.stages.2.blocks.8','0.000002'],['Transformer decoder','Complete blocks 6 and 7; sublayers 18–23','0.00001'],['Embeddings / output heads','Accidental and rhythm pathways','0.0001']],[.22,.60,.18])
    p('The selected encoder block is the <b>ninth and last residual block of the third, final active feature stage</b> (zero-based stage 2, block 8). Its features directly contribute to the image representation used by the decoder. Updating an unused stage would not improve this forward pathway. Restricting adaptation to this late block lets the model adjust higher-level distinctions between similar accidental shapes while retaining early visual features.')
    p('The final two complete decoder blocks were unfrozen to adapt both sequence reasoning and the use of visual evidence: their self-attention, cross-attention and feed-forward sublayers can all change. Training only a final output head can change symbol preferences but cannot fully adapt these internal connections. Rhythm and accidental embeddings/output heads remain trainable because they encode the new key patterns and alterations. Earlier decoder blocks, pitch and other output heads, the encoder projection and position parameters remain frozen. Frozen output heads can still produce different predictions when their shared input representations change, which is why ordinary-note performance is checked explicitly.')
    p('There are <b>13,039,644 trainable parameters out of 74,970,773 (17.39%)</b>. A GPU backward check confirmed gradients in the requested components. A final weight comparison against experiment 3 verifies which tensors changed; the saved audit records unexpected changes separately. Small differential learning rates make visual adaptation more conservative than output adaptation. This limits the scope of change; it does not guarantee an absence of overfitting.')
    p('Full-network fine-tuning would allow many more weights to change on material that still comes from a limited number of source families. Partial unfreezing targets late visual discrimination and image–sequence integration while retaining earlier representations. This was a cautious choice under the final-run constraint, not evidence that these exact layers outperform every other unfreezing configuration.')
    h('3.2 Why freezing was reasonable earlier')
    p('Initially, freezing preserved useful pretrained knowledge, reduced compute and restricted the number of weights that could fit a small dataset. It was a reasonable first baseline, not a proven optimum. Experiment 3 froze both the encoder and decoder attention while updating selected output pathways. Its errors suggested that output-only adaptation and uneven coverage might be insufficient. With expanded coverage and one final run, limited adaptation of both image processing and image–sequence integration was a practical choice. The earlier results do not prove that a frozen encoder was the single main cause.')
    h('4. Training and checkpoint selection')
    table('Table 5. Recorded continuation configuration.', ['Setting','Value'],[['Initialisation','Saved exp 3/run/best_model.pth'],['Optimiser','New AdamW optimiser; weight decay 0'],['Batch size / precision','4 / bfloat16'],['Schedule','Cosine decay; warm-up ratio 0.1'],['Maximum epochs / patience','25 / 5 validation epochs'],['Stopped / selected',f"Epoch {history[-1]['epoch']:g} / epoch {selected['epoch']:g}"],['Seed','20261128'],['Selection subset','240 fixed, stratified validation images'],['Final validation reporting','All 718 clean validation images']],[.43,.57])
    p('Reusing the training set for further optimisation is normal. Continuing a model is additional training; it is not training-set leakage by itself. The saved experiment-3 checkpoint supplies the starting weights, and a new optimiser controls the revised trainable layers. The original checkpoint is preserved. Test images are never used for gradient updates in this run.')
    p('Every epoch is assessed on a fixed validation-only subset containing up to 12 examples of each of the 16 microtonal key patterns and 48 ordinary-key controls. The selection score is the arithmetic mean of <b>half-flat F1, half-sharp F1, macro key-pattern accuracy and complete-note recall</b>. F1 balances missed targets and false detections. Macro key accuracy gives each supported pattern equal weight rather than letting a frequent pattern dominate.')
    p('A candidate is rejected if complete-note recall overall or on ordinary notes falls more than two percentage points below the starting checkpoint on that same subset. Early stopping has patience five. Epoch 19 attained the highest guarded selection score; epochs 20–24 did not improve it, so training stopped at epoch 24. The final clean evaluations cover all three splits using the frozen selected checkpoint. Training-set scores describe fit to seen examples; they are not the main generalisation claim.')
    fig(ASSETS/'validation_selection.png','Figure 2. Greedy validation-selection trajectory. Epoch 0 is the saved experiment-3 model; the vertical line marks the selected checkpoint.',2.5)
    p('Evaluation uses the same single-image greedy decoding for both models. Independent model instances process separate image chunks to shorten evaluation time; a four-image parity check verified identical predictions and metrics between serial and parallel execution. The historical filename final_test/original_model.json denotes the <b>experiment-3 starting model</b> here, not original pretrained weights.')
    h('5. Results on the expanded dataset')
    table('Table 6. Paired complete-note recognition on identical references within each split.', ['Set','Images','Starting recall','Final recall','Final precision'],[[s.title(),v['final_model']['staffs'],pct(v['starting_experiment_3']['complete_note_recall']),pct(v['final_model']['complete_note_recall']),pct(v['final_model']['complete_note_precision'])] for s,v in result.items()],[.18,.13,.23,.23,.23])
    p('<b>Metric definitions.</b> A complete-note match requires duration, pitch and accidental to match under sequence alignment. Complete-note recall divides matched notes by reference notes; precision divides by predicted notes. Class recall divides correct duration/pitch-aligned accidental matches by reference notes of that class; class precision divides by predicted notes of that class. These are note-level measures, not the percentage of entirely correct scores.')
    rows=[]
    for marker,label in [('hb','Half-flat notes'),('h#','Half-sharp notes')]:
        for model,s in [('Starting',a),('Final',b)]:
            v=s[marker];rows.append([label,model,f"{v['correct']:,}/{v['reference_notes']:,}",pct(v['recall']),pct(v['precision']),pct(v['f1'])])
    table('Table 7. Primary test accidental results; duration-sensitive alignment.', ['Class','Model','Correct / ref.','Recall','Precision','F1'],rows,[.21,.13,.21,.15,.15,.15])
    table('Table 8. Primary test exact key-sequence results.', ['Key class','Starting exact','Starting %','Final exact','Final %'],[[label,f"{a['key_signatures'][k]['exact']}/{a['key_signatures'][k]['staffs']}",pct(a['key_signatures'][k]['accuracy']),f"{b['key_signatures'][k]['exact']}/{b['key_signatures'][k]['staffs']}",pct(b['key_signatures'][k]['accuracy'])] for k,label in [('half_flat_key','Half-flat keys'),('half_sharp_key','Half-sharp keys')]]+[ ['All microtonal',f"{a['key_signatures']['microtonal_exact']}/{a['key_signatures']['microtonal_staffs']}",pct(a['key_signatures']['microtonal_accuracy']),f"{b['key_signatures']['microtonal_exact']}/{b['key_signatures']['microtonal_staffs']}",pct(b['key_signatures']['microtonal_accuracy'])]],[.24,.20,.18,.20,.18])
    p('A key is correct only when the <b>entire predicted key-signature token sequence equals the reference sequence</b>. This does not certify that every following note has the correct pitch, accidental or duration. Conversely, a correctly predicted note does not certify the key. Exact key accuracy is measured per staff, while the accidental measures count notes, including alterations inherited from key signatures.')
    fig(ASSETS/'test_comparison.png','Figure 3. Paired test results. Hatched bars are the saved experiment-3 checkpoint; solid bars are the final continued model.',2.5)
    h('5.1 Retained source images versus generated variants')
    rows=[]
    for group,models in subgroups['groups'].items():
        for model,s in models.items():rows.append([group.replace('_',' '), 'Starting' if model=='starting_experiment_3' else 'Final',s['images'],pct(s['complete_note_recall']),pct(s['hb']['recall']),pct(s['h#']['precision']),pct(s['microtonal_keys']['accuracy'])])
    table('Table 9. Test subgroups; generated variants are not independent source music.', ['Group','Model','Images','Note recall','HF recall','HS precision','Key exact'],rows,[.24,.12,.09,.14,.13,.14,.14])
    p('The retained group contains 292 prior experiment-3 test examples, including its 17 previously synthetic half-sharp-key staves and 53 cancellation repairs. Thus “retained” does not mean wholly non-synthetic or independently scanned material. It is not byte-for-byte identical to the previous experiment-3 test. The 852 additional test variants broaden supported patterns but reuse held-out source melodies. Reporting these groups separately helps reveal how much the aggregate result reflects generated material.')
    h('5.2 Errors, ordinary notes and duration')
    table('Table 10. Ordinary-note complete recall on the same expanded test set.', ['Starting experiment 3','Final continued model'],[[pct(a['ordinary_complete_note_recall']),pct(b['ordinary_complete_note_recall'])]],[.5,.5])
    conf=sorted(b['accidental_confusion'].items(),key=lambda item:-item[1])
    if conf:table('Table 11. Most frequent aligned accidental substitutions after continuation.', ['Reference → prediction','Occurrences'],conf[:8],[.7,.3])
    p(f"Residual confusion remains: {b['accidental_confusion'].get('# -> h#',0)} aligned ordinary sharps were predicted as half-sharps, and {b['accidental_confusion'].get('b -> hb',0)} ordinary flats became half-flats. The final half-flat output contains {b['hb']['predicted_notes']-b['hb']['correct']} predictions that did not count as correct; the corresponding half-sharp total is {b['h#']['predicted_notes']-b['h#']['correct']}. These totals also include alignment, pitch and duration effects, so they should not all be labelled single-sign substitutions.")
    table('Table 12. Supplementary pitch-only duration audit on final test predictions.', ['Class','Correct sign + duration','Correct sign, wrong duration','Wrong sign','Unaligned'],[[label,*[duration[m][x] for x in ['correct_accidental_and_duration','correct_accidental_wrong_duration','wrong_accidental','unaligned']]] for m,label in [('hb','Half-flat'),('h#','Half-sharp')]],[.18,.23,.25,.17,.17])
    p('The supplementary audit asks whether a supposedly missed microtonal note had the right pitch and accidental but the wrong duration. It aligns by pitch alone, so repeated pitches can create ambiguous pairings. Its counts do not replace the primary duration-sensitive recall/precision or define a new precision. Earlier experiment-2 half-flat misses were not recovered by this check, and experiment 3 recovered only one half-flat and one half-sharp with wrong duration. The final-run values are reported above rather than assuming all remaining errors are duration errors.')
    page();h('6. Full MuseScore comparisons')
    p('The following two examples are actual greedy predictions from selected epoch 19, exported through HOMR to MusicXML and opened/rendered in MuseScore. They were chosen from validation for convenient visual comparison before final test reporting. They are successful selected examples, not an unbiased estimate of accuracy. XML files, original inputs and rendered results are retained together in the full example folder.')
    full=load('full example/manifest.json')
    for number,(short,label) in enumerate([('half_flat','Half-flat key example'),('half_sharp','Half-sharp key example')],1):
        if number==2:page()
        e=full['examples'][number-1];h(f'6.{number} {label}')
        fig(ROOT/f'full example/{short}_reference_image.png',f'Figure 4.{number}a. Reference input staff image. Key: '+', '.join(keyname(k) for k in e['reference_keys'])+'.',2.0)
        fig(ROOT/f'full example/{short}_model_musescore.png',f'Figure 4.{number}b. The model’s predicted MusicXML, rendered in MuseScore. All {e["exact_notes"]}/{e["reference_notes"]} notes match in duration, pitch and accidental under the saved metric.',2.0)
        fig(ROOT/f'full example/{short}_reference_musescore.png',f'Figure 4.{number}c. The corresponding reference XML rendered in MuseScore. Spacing can differ from the input crop.',2.0)
        p('The correct key sequence and matched note sequence support success for this example only. The evaluation does not claim every engraving detail, articulation or layout feature is identical. Source identity and checkpoint hash are recorded in full example/manifest.json.')
    for category_number,(category,label) in enumerate([('half_flat_notes','Half-flat notes'),('half_sharp_notes','Half-sharp notes'),('half_flat_keys','Half-flat keys'),('half_sharp_keys','Half-sharp keys')],1):
        page();h(f'7.{category_number} Selected successful test cases: '+label.lower())
        p('Four selected test examples illustrate the aggregate results. A correct selected target does not certify the entire staff. Comparisons below refer to the saved experiment-3 baseline and the final model on the identical reference image.')
        for j,e in enumerate(examples['successes'][category],1):
            dest=ASSETS/f'test_{category}_{j}.png';shutil.copyfile(e['image'],dest)
            if 'reference_position' in e:
                caption=f"Example {j}. Note {e['reference_position']}: reference = final prediction = {e['reference']}; starting prediction = {e['starting_experiment_3_prediction'] or 'not aligned by duration/pitch'}."
            else:caption=f"Example {j}. Reference = final key: {'; '.join(keyname(k) for k in e['reference'])}. Starting key: {'; '.join(keyname(k) for k in e['starting_experiment_3_prediction']) or 'none'}."
            fig(dest,caption,1.0)
        p('Notation: hb = half-flat; h# = half-sharp; b = ordinary flat; # = ordinary sharp; _ = natural/no accidental. Note_8 denotes an eighth note and note_16 a sixteenth note; a dot denotes a dotted duration. All examples and exact sequence positions are indexed in test_example_manifest.json.')
    if examples['key_failures']:
        page();h('8. Remaining failure examples')
        p('These selected test failures show why strong aggregate scores do not imply perfect recognition. The examples are drawn from the saved final-model key mismatches, without altering the prediction.')
        failures=[]
        for marker in ['hb','h#']:
            match=next((e for e in examples['key_failures'] if any(marker in k for k in e['reference_key'])),None)
            if match and match not in failures:failures.append(match)
        for e in examples['key_failures']:
            if len(failures)>=3:break
            if e not in failures and e['reference_key'] not in [x['reference_key'] for x in failures]:failures.append(e)
        for j,e in enumerate(failures,1):
            dest=ASSETS/f'test_key_failure_{j}.png';shutil.copyfile(e['image'],dest)
            fig(dest,f"Failure {j}. Reference: {'; '.join(keyname(k) for k in e['reference_key'])}. Predicted: {'; '.join(keyname(k) for k in e['predicted_key']) or 'none'}.",1.35)
    page();h('9. Interpretation and limitations')
    p(f'On this expanded test set, half-flat recall changed from {pct(a["hb"]["recall"])} to {pct(b["hb"]["recall"])}, while half-sharp precision changed from {pct(a["h#"]["precision"])} to {pct(b["h#"]["precision"])}. These directly address the earlier imbalance between missed half-flats and excess half-sharp predictions. Both recall and precision must be considered: predicting half-sharps too readily can produce high recall while creating false detections. Frequent ordinary-sharp-to-half-sharp errors in earlier runs were evidence of that confusion, rather than proof of reliable half-sharp recognition.')
    p(f'Exact microtonal-key accuracy changed from {pct(a["key_signatures"]["microtonal_accuracy"])} to {pct(b["key_signatures"]["microtonal_accuracy"])}. Unlike experiment 3, the expanded test covers all 16 supported patterns. The per-pattern appendix must be consulted before claiming broad key coverage; an aggregate can hide a weak pattern. All 16 represent predefined whole-signature tokens, so recognition of arbitrary new combinations has not been demonstrated.')
    weakest=sorted(b['key_signatures']['per_type'].items(),key=lambda item:item[1]['accuracy'])[:2]
    p('The weakest final key patterns were '+ '; '.join(f"{keyname(k)}: {v['exact']}/{v['staffs']} ({pct(v['accuracy'])})" for k,v in weakest)+'. Therefore, the final run improves broad coverage without solving every pattern or staff.')
    p('A plausible explanation for improvement is the combination of broader key coverage, internally clearer references, further training, adaptable late visual features and trainable image–sequence attention. These changes were made together. There is no matched-budget frozen-layer control, independent run or repeated seed to determine their individual effects. It would therefore be unsupported to conclude that unfreezing the encoder alone caused the gain or that further training always improves results.')
    p('The training-set evaluation measures fit, while validation controlled stopping and selection. The two-point guard is a validation safeguard and not a promise that every ordinary symbol or musical feature is preserved. Test accuracy is exploratory because earlier test observations informed the strategy. No confidence intervals treating all generated images as independent are reported: images cluster by parent melody and page.')
    p('Further limits include synthetic clean rendering, inherited alterations counted as note labels, imperfectly independent source families, no independent annotation study and no end-to-end page-segmentation evaluation. The 158 repaired references also change appearance relative to earlier runs. These limits should accompany the reported percentages when the work is presented.')
    h('9.1 Practical conclusion and responsible next steps')
    p('The delivered checkpoint is the validation-selected continuation of experiment 3, preserving the agreed starting model. The report evaluates whether this combined final strategy works on the expanded rendered staff benchmark. Future work, if undertaken, should use independently collected and annotated scores, test scan/engraving diversity, examine unsupported key combinations, and compare layer choices under matched data and training budgets. Such work is a recommendation, not an additional run performed here.')
    page();h('Appendix A. Key vocabulary and coverage')
    p('Sixteen whole-key tokens were added in the earlier extension: nine half-flat patterns and seven single-sign half-sharp patterns. Existing token IDs were preserved. Key tokens enter the rhythm pathway; note-level hb and h# remain in the accidental pathway. The parser, vocabulary, checkpoint expansion and MusicXML exporter are connected through the opt-in HOMR_MICROTONAL_KEYS=1 setting. [5, 8]')
    keys=sorted(b['key_signatures']['per_type'])
    table('Table A1. Every supported key pattern: images by split and exact test matches.', ['Pattern','Train','Val.','Test','Starting exact','Final exact'],[[keyname(k),*[data['splits'][s]['key_signature_occurrences'].get(k,0) for s in ['train','validation','test']],f"{a['key_signatures']['per_type'].get(k,{}).get('exact',0)}",f"{b['key_signatures']['per_type'][k]['exact']} ({pct(b['key_signatures']['per_type'][k]['accuracy'])})"] for k in keys],[.32,.10,.09,.10,.15,.24])
    p('Token spelling uses hb for a half-flat, h# for a half-sharp, and b for an ordinary flat; underscores join alterations in one signature. For example, Bhb_Ehb means B half-flat plus E half-flat, while Bb_Ehb means B flat plus E half-flat. The seven half-sharp tokens are Ch#, Dh#, Eh#, Fh#, Gh#, Ah# and Bh#. Their presence does not cover every possible combined microtonal key.')
    gallery=load('presentation/assets/experiment_3/example_manifest.json')['key_gallery']
    for marker,title in [('hb','Half-flat patterns'),('h#','Half-sharp patterns')]:
        page();h('Appendix A. Visual key catalogue: '+title.lower())
        for e in [x for x in gallery if marker in x['token']]:
            fig(ROOT/e['crop'],e['token'],.48)
        p('Actual prepared reference crops from the key vocabulary catalogue. These images show the notation represented by the tokens; they are not evidence of correct model predictions by themselves.')
    page();h('Appendix B. Reproducibility and evidence')
    p('Both models were evaluated on the same image order and identical reference note sequences within each expanded split. The final selected weights are preserved locally; the SHA-256 fingerprint and weight-change audit identify them without putting large model binaries into the knowledge/results repository. The separately cloned HOMR modifications are copied into a versioned override snapshot with the upstream commit and file hashes.')
    sources=[('exp 4/results_summary.json','Paired train, validation and test metrics, configuration context and selected epoch.'),('staff_dataset_arabic_large_3/summary.json; source_diversity.json','Verified clean dataset counts, source-family counts and split provenance; copies retained under presentation/assets/experiment_4.'),('exp 4/run/settings.json; selection_history.json; selected_checkpoint.json','Optimisation settings, complete validation-selection history and chosen checkpoint.'),('exp 4/final_test/source_vs_generated.json; duration_audit.json; key_signature_audit.json','Subgroup, duration and exact-key analyses.'),('reproducibility/homr_overrides/; final_training_support.py','Actual network implementation, key vocabulary/parser/export changes and selective trainability.'),('exp 4/weight_update_audit.json; training_smoke_check.json; evaluation_parity_check.json','Weight-change, gradient and serial/parallel decoding checks.'),('presentation/Experiment_2_Report.pdf; experiment 2/final_test/','Earlier note-only experiment and saved test evidence.'),('presentation/Experiment_3_Report.pdf; exp 3/final_test/','Earlier key-signature extension and saved test evidence.'),('full example/; presentation/assets/experiment_4/test_example_manifest.json','Actual predicted/reference XMLs, MuseScore images, source examples and selected-note positions.'),('presentation/Dataset_Notes_For_Later.md; prepare_final_staff_dataset.py','Accumulated project decisions, historical counts, dataset-generation and verification procedure.')]
    for number,(path,description) in enumerate(sources,1):p(f'[{number}] {description} <i>{path}</i>.')
    p('All quantitative claims in this report are derived from the saved project artefacts above. Raw predictions, references and audits remain the primary evidence for the aggregate tables and selected visual examples.')
    (ASSETS/'report_manifest.json').write_text(json.dumps({'selected_epoch':selected['epoch'],'sections':len([x for x in blocks if x[0]=='h']),'figures':[x[1] for x in blocks if x[0]=='fig'],'sources':sources},indent=2)+'\n')
    return completed

def markup(text):
    from xml.sax.saxutils import escape
    return escape(text).replace('&lt;b&gt;','<b>').replace('&lt;/b&gt;','</b>').replace('&lt;i&gt;','<i>').replace('&lt;/i&gt;','</i>')

def pdf():
    folder=Path('/usr/share/fonts/truetype/liberation')
    for name,file in [('Serif','LiberationSerif-Regular.ttf'),('Serif-Bold','LiberationSerif-Bold.ttf'),('Serif-Italic','LiberationSerif-Italic.ttf'),('Serif-BoldItalic','LiberationSerif-BoldItalic.ttf')]:pdfmetrics.registerFont(TTFont(name,str(folder/file)))
    pdfmetrics.registerFontFamily('Serif',normal='Serif',bold='Serif-Bold',italic='Serif-Italic',boldItalic='Serif-BoldItalic')
    body=ParagraphStyle('body',fontName='Serif',fontSize=12,leading=16,spaceAfter=8,alignment=TA_JUSTIFY)
    head=ParagraphStyle('head',fontName='Serif-Bold',fontSize=14,leading=18,spaceBefore=10,spaceAfter=8,keepWithNext=True)
    caption=ParagraphStyle('caption',fontName='Serif-Italic',fontSize=10.5,leading=13,spaceAfter=9)
    cell=ParagraphStyle('cell',fontName='Serif',fontSize=10.5,leading=13)
    cellhead=ParagraphStyle('cellhead',fontName='Serif-Bold',fontSize=10.5,leading=13)
    width=A4[0]-2*70.86
    story=[Paragraph('FINAL EXPERIMENTAL REPORT',head),Spacer(1,10),Paragraph('Arabic microtonal optical music recognition',ParagraphStyle('title',parent=head,fontSize=23,leading=28)),Paragraph('Experiment 4: continued fine-tuning with expanded data and selective encoder–decoder adaptation',ParagraphStyle('subtitle',parent=body,fontSize=14,leading=19)),Paragraph('28 November 2026',body),Spacer(1,12)]
    for block in blocks:
        kind=block[0]
        if kind=='page':story.append(PageBreak())
        elif kind=='h':story.append(Paragraph(markup(block[1]),head))
        elif kind=='p':story.append(Paragraph(markup(block[1]),body))
        elif kind=='fig':
            _,path,cap,maxheight=block
            with PILImage.open(path) as im:w,h=im.size
            scale=min(width/w,maxheight*72/h)
            story.append(KeepTogether([Image(path,width=w*scale,height=h*scale),Spacer(1,4),Paragraph(markup(cap),caption)]))
        elif kind=='table':
            _,cap,headers,rows,widths=block
            widths=widths or [1/len(headers)]*len(headers);total=sum(widths)
            story.append(Paragraph(markup(cap),ParagraphStyle('tablecap',parent=caption,keepWithNext=True)))
            content=[[Paragraph(markup(t),cellhead) for t in headers]]+[[Paragraph(markup(t),cell) for t in row] for row in rows]
            t=Table(content,colWidths=[width*w/total for w in widths],repeatRows=1,hAlign='LEFT')
            t.setStyle(TableStyle([('LINEBELOW',(0,0),(-1,0),.75,colors.black),('LINEBELOW',(0,-1),(-1,-1),.5,colors.black),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]));story.extend([t,Spacer(1,9)])
    def decorate(canvas,doc):
        canvas.saveState();canvas.setFont('Serif',9);canvas.drawString(70.86,A4[1]-36,'ARABIC MAQAM OMR  |  EXPERIMENT 4');canvas.line(70.86,A4[1]-42,A4[0]-70.86,A4[1]-42);canvas.drawRightString(A4[0]-70.86,32,str(doc.page));canvas.restoreState()
    SimpleDocTemplate(str(OUT/'Experiment_4_Report.pdf'),pagesize=A4,leftMargin=70.86,rightMargin=70.86,topMargin=60,bottomMargin=54,title='Arabic microtonal OMR: Experiment 4',author='').build(story,onFirstPage=decorate,onLaterPages=decorate)

def docx():
    d=Document();sec=d.sections[0];sec.page_width=Cm(21);sec.page_height=Cm(29.7);sec.top_margin=sec.bottom_margin=Cm(2.1);sec.left_margin=sec.right_margin=Cm(2.5)
    for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Caption']:
        s=d.styles[name];s.font.name='Times New Roman';s.font.color.rgb=RGBColor(0,0,0)
    d.styles['Normal'].font.size=Pt(12);d.styles['Normal'].paragraph_format.line_spacing=1.3;d.styles['Normal'].paragraph_format.space_after=Pt(8)
    d.styles['Heading 1'].font.size=Pt(14);d.styles['Caption'].font.size=Pt(10.5)
    sec.header.paragraphs[0].text='ARABIC MAQAM OMR  |  EXPERIMENT 4'
    footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT;field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    d.add_paragraph('FINAL EXPERIMENTAL REPORT');d.add_heading('Arabic microtonal optical music recognition',0);d.add_paragraph('Experiment 4: continued fine-tuning with expanded data and selective encoder–decoder adaptation',style='Subtitle');d.add_paragraph('28 November 2026')
    def runs(par,text):
        bold=italic=False
        for item in re.split(r'(<b>|</b>|<i>|</i>)',text):
            if item=='<b>':bold=True
            elif item=='</b>':bold=False
            elif item=='<i>':italic=True
            elif item=='</i>':italic=False
            elif item:r=par.add_run(html.unescape(item));r.bold=bold;r.italic=italic
    for block in blocks:
        kind=block[0]
        if kind=='page':d.add_page_break()
        elif kind=='h':d.add_heading(block[1],1)
        elif kind=='p':par=d.add_paragraph();par.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY;runs(par,block[1])
        elif kind=='fig':
            _,path,cap,maxheight=block
            with PILImage.open(path) as im:w,h=im.size
            par=d.add_paragraph();par.alignment=WD_ALIGN_PARAGRAPH.CENTER;par.paragraph_format.keep_with_next=True;par.add_run().add_picture(path,width=Cm(min(16,maxheight*2.54*w/h)));d.add_paragraph(cap,style='Caption')
        elif kind=='table':
            _,cap,headers,rows,widths=block;d.add_paragraph(cap,style='Caption');t=d.add_table(rows=1,cols=len(headers));t.autofit=False
            widths=widths or [1/len(headers)]*len(headers);total=sum(widths)
            repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
            for row in [headers]+rows:
                cells=t.rows[0].cells if row is headers else t.add_row().cells
                for c,value,w in zip(cells,row,widths):
                    c.width=Cm(16*w/total);c.text=value
                    for par in c.paragraphs:
                        par.paragraph_format.line_spacing=1.1
                        for r in par.runs:r.font.size=Pt(10.5);r.bold=row is headers
                cells[0]._tc.getparent().get_or_add_trPr().append(OxmlElement('w:cantSplit'))
    d.core_properties.title='Arabic microtonal OMR: Experiment 4';d.save(OUT/'Experiment_4_Report.docx')

if __name__=='__main__':
    ASSETS.mkdir(parents=True,exist_ok=True)
    content();pdf();docx()
    print('Created Experiment_4_Report.pdf and Experiment_4_Report.docx')
