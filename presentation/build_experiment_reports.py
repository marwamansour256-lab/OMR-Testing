#!/usr/bin/env python3
"""Build paired academic reports as editable DOCX and typeset PDF from saved results.

Requires python-docx, reportlab and Pillow. Runs no training or inference.
"""
from pathlib import Path
import json,re,html
from collections import Counter
from xml.sax.saxutils import escape
from docx import Document
from docx.shared import Pt,Cm,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY,TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image,KeepTogether
from PIL import Image as PILImage
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'presentation'
DATE='24 November 2026'
FONTS=Path('/usr/share/fonts/truetype/liberation')
for name,file in [('Academic','LiberationSerif-Regular.ttf'),('Academic-Bold','LiberationSerif-Bold.ttf'),('Academic-Italic','LiberationSerif-Italic.ttf'),('Academic-BoldItalic','LiberationSerif-BoldItalic.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(FONTS/file)))
pdfmetrics.registerFontFamily('Academic',normal='Academic',bold='Academic-Bold',italic='Academic-Italic',boldItalic='Academic-BoldItalic')

def load(path):return json.loads((ROOT/path).read_text())
def pct(n):return f'{n*100:.2f}%'
def summary(folder,path):return load(f'{folder}/{path}.json')['summary']
EXPS={}
for number,folder in [(2,'experiment 2'),(3,'exp 3')]:
    EXPS[number]={s:{'original':summary(folder,a),'trained':summary(folder,b)} for s,a,b in [('Training','baseline/train','02_train/after_train'),('Validation','baseline/validation','02_train/after_validation'),('Testing','final_test/original_model','final_test/trained_model')]}

class Report:
    def __init__(self,num,title,subtitle):
        self.num,self.title,self.subtitle=num,title,subtitle
        self.blocks=[]
    def h(self,title):self.blocks.append(('heading',title))
    def p(self,text):self.blocks.append(('paragraph',text))
    def table(self,caption,headers,rows,widths):self.blocks.append(('table',caption,headers,[[str(x) for x in r] for r in rows],widths))
    def figure(self,path,caption,maxheight=1.3):self.blocks.append(('figure',str(path),caption,maxheight))
    def page(self):self.blocks.append(('page',))
    def ref(self,n,path,description):self.p(f'[{n}] {description} <i>{path}</i>.')

def overall(r,n):
    rows=[]
    for s,d in EXPS[n].items():
        a,b=d['original'],d['trained'];rows.append([s,f"{b['staffs']:,}",pct(a['complete_note_recall']),pct(b['complete_note_recall']),pct(b['complete_note_precision'])])
    r.table('Overall note recognition. Training scores describe fit to seen data.',['Set','Images','Original recall','Trained recall','Trained precision'],rows,[.16,.11,.24,.24,.25])

def classes(r,n):
    rows=[]
    for s,d in EXPS[n].items():
        for k,label in [('hb','Half-flat'),('h#','Half-sharp')]:
            v=d['trained'][k];rows.append([s,label,f"{v['correct']:,}/{v['reference_notes']:,}",pct(v['recall']),pct(v['precision'])])
    r.table('Microtonal note results after fine-tuning.',['Set','Class','Correct / ref.','Recall','Precision'],rows,[.18,.21,.23,.19,.19])

r2=Report(2,'Fine-tuning Arabic OMR for microtonal notes','Experiment 2: larger single-staff dataset without microtonal key signatures')
r2.h('Abstract')
r2.p('This experiment examined whether a pretrained optical music recognition (OMR) transformer could be adapted to recognise half-flat and half-sharp notes using a larger rendered Arabic music dataset. Only the accidental embedding and output head were updated; the encoder and remaining decoder layers were frozen. On 146 held-out staff images, complete-note recall increased from <b>94.77% to 98.02%</b>. Half-sharp recall reached <b>99.00%</b>, whereas half-flat recall was <b>53.33%</b> on only 15 reference notes. These findings support the feasibility of limited fine-tuning but do not establish reliable half-flat recognition or support for microtonal key signatures. The planned extension was to represent such signatures explicitly, recover suitable excluded staves, and evaluate notes and keys separately. That extension is completed in the companion Experiment 3 report. [1–4]')
r2.h('1. Aim and scope')
r2.p('The aim was to extend note-level recognition to the two microtonal accidental classes while retaining the pretrained model’s existing musical knowledge. This was a recognition-transformer experiment on individual staves, rather than a study of page segmentation or the complete full-page HOMR pipeline. Individual staff images were used because they match the recognition model’s input format. The source collection comprised 164 score references and 302 clean rendered page images. These figures describe source material, not the number of independent musical works. [1]')
r2.p('Throughout this report, “dataset images” means the saved clean images. Saved distorted variants are excluded from every reported dataset count. Temporary transformations applied by the training loader are a separate part of the optimisation procedure. The reported labels are generated references, not independently verified transcriptions of the source books. [1, 2]')
r2.page()
r2.h('2. Dataset preparation and partitioning')
r2.p('Preparation identified 1,943 score systems. Of these, 1,372 passed the checks then in use and 571 were excluded: 496 contained unsupported half-flat key signatures, 49 were multi-staff systems, and 26 had parsing or microtonal-count issues. The key-signature exclusion had a direct representational reason: the available key vocabulary and conversion pathway could not express those signatures. It was not evidence that the printed symbols were inherently unreadable. [1]')
r2.p('Before the training-only additions, the 1,372 usable staves contained 177 half-flat notes and 1,499 half-sharp notes. Therefore, equality of the two classes in the full-page references did not survive filtering into a supported single-staff dataset. Much of the half-flat material was associated with the excluded key-signature examples. [1]')
r2.table('Active split after adding synthetic half-flats to training. Counts refer to notes, not printed signs.',['Set','Staff images','Half-flat notes','Half-sharp notes'],[['Training','1,070','1,213','1,219'],['Validation','137','24','157'],['Testing','146','15','100'],['Total active','1,353','1,252','1,476']],[.25,.25,.25,.25])
r2.p('The partition used blocks of 12 consecutive source-book page sides. Staves from a page remained together, and training pages next to held-out material were buffered out. Nineteen staff examples formed the buffer. Source-page and exact-image overlap checks found no overlap between active splits; however, musical composition boundaries were not verified, so related pieces or near-duplicate passages may still cross partitions. [1]')
r2.p('After splitting, 1,075 synthetic half-flat notes were added only to training to reduce class imbalance. Validation and testing retained their original images and references. One training staff exceeded the loader’s ledger-line limit, leaving <b>1,069 staves, 1,211 half-flat notes and 1,219 half-sharp notes actually used for training</b>. The subsequent clean training-set evaluation covered all 1,070 index entries; this distinction must be retained when reporting sample sizes. [1, 2]')
r2.page()
r2.h('3. Model adaptation and evaluation')
r2.p('The run began from the original pretrained checkpoint 396. The accidental vocabulary included <i>hb</i> for half-flat and <i>h#</i> for half-sharp. Only the accidental embedding and output head were trainable. The encoder, decoder attention and other decoder components remained frozen. Thus, “training the decoder” would be an overstatement: only selected decoder layers were updated. [2]')
r2.p('Freezing was a cautious initial strategy. It reduced the number of adjustable parameters, preserved existing representations, and reduced compute and the risk of fitting a relatively small dataset too closely. It did not guarantee the best recognition of new symbols. Existing visual features were assumed to provide a useful starting point; this assumption was not tested against an unfrozen encoder in this experiment.')
r2.table('Recorded training configuration.',['Setting','Value'],[['Initialisation','Original pretrained checkpoint 396'],['Trainable components','Accidental embedding and output head'],['Batch size / learning rate','4 / 0.001'],['Maximum epochs / early-stopping patience','60 / 10'],['Training stopped / selected checkpoint','Epoch 29 / epoch 19']],[.52,.48])
r2.p('The best checkpoint was selected using overall validation accuracy. The existing loader applied temporary image transformations during training and validation loss calculation; the separate recognition evaluation read clean saved images. Within each split, the original and fine-tuned models were evaluated against the same reference examples. [2, 3]')
r2.h('3.1 Definitions of the reported metrics')
r2.p('<b>Complete-note recall</b> is the number of matched complete notes divided by the number of reference notes. <b>Complete-note precision</b> divides the same match count by predicted notes. A complete note requires the correct duration, pitch and accidental. Sequence alignment is used to handle differences between reference and predicted sequences. [3, 5]')
r2.p('For each microtonal class, notes are aligned by duration and pitch, then their accidentals are compared. Class recall is correct class matches divided by reference notes of that class; class precision is correct matches divided by predictions of that class. A high recall can coexist with false detections and lower precision. These are note-level measures, not full-score accuracy. [3, 5]')
r2.page()
r2.h('4. Results')
overall(r2,2)
classes(r2,2)
r2.p('On testing, the fine-tuned model matched <b>3,111 of 3,174 reference notes</b> completely, compared with 3,008 before fine-tuning. The original model correctly recognised zero notes of either new accidental class. After fine-tuning, 8 of 15 half-flats and 99 of 100 half-sharps were correct under the saved duration-sensitive class metric. Twenty aligned ordinary-sharp notes were incorrectly predicted as half-sharps. [3]')
r2.h('4.1 Supplementary duration check')
r2.p('Pitch-only alignment found <b>no additional half-flats with the correct accidental but wrong duration</b>: the remaining seven had accidental errors, including five read as ordinary flats and two as natural/no-accidental tokens. One half-sharp had the correct pitch and sign but an incorrect duration: an F4 eighth note became a sixteenth note. Under this supplementary alignment all 100 half-sharp references had matching pitch and accidental, but the main result remains 99/100 because duration matters. Repeated pitches can make pitch-only alignment ambiguous; the audit does not replace the primary metric. [4]')
r2.page()
r2.h('5. Interpretation and limitations')
r2.p('The overall test score demonstrates a successful adaptation on the supported rendered staff subset, but it conceals different behaviour between classes. Half-sharp recall of 99.00% means that almost all reference half-sharps were found; precision of 82.50% means that some predicted half-sharps were incorrect. The observed ordinary-sharp-to-half-sharp confusions indicate incomplete discrimination between the classes. [3]')
r2.p('Half-flat recognition remained weak. The model found only eight of 15 reference notes, and the duration audit shows that the seven misses were not simply correct half-flats with incorrect durations. The test denominator is particularly small: a single additional correct half-flat would change recall by approximately 6.67 percentage points. Consequently, a broader held-out sample was needed before making strong claims about half-flat performance. [3, 4]')
r2.p('The near balance created in training did not make validation and testing balanced, nor should synthetic edits have been applied to held-out examples merely to improve a score. A better next dataset would expand legitimate microtonal coverage, specify held-out class counts before training, and retain group separation. Microtonal key signatures were a major missing source of half-flat examples. [1]')
r2.p('The frozen encoder could have limited adaptation to subtle visual differences, but the experiment does <b>not establish it as the cause</b> of the remaining errors. Class frequency, symbol appearance, generated-label quality and restricted coverage are also plausible contributors. A controlled comparison would be required to separate their effects.')
r2.p('The results concern rendered single-staff images. They do not establish end-to-end recognition on original scanned pages, robustness to real printing variation, or composition-independent performance. There was one training run, no uncertainty interval or repeated-seed analysis, and only 15 half-flat test notes. The microtonal key-signature systems were deliberately excluded, so no capability for their recognition can be claimed. [1–3]')
r2.page()
r2.h('6. Next study: the key-signature extension')
r2.p('<b>The next steps from Experiment 2 are the work carried out in Experiment 3.</b> This report therefore concludes with the key-signature extension, rather than treating encoder unfreezing as the immediate completed follow-up. The companion report documents what was implemented and what remains unresolved.')
r2.table('Planned extension from Experiment 2 and its implementation in Experiment 3.',['Next step after Experiment 2','Where it is addressed in Report 2'],[['Add representable microtonal keys','16 new whole-signature vocabulary entries'],['Connect keys to labels and export','Parser, checkpoint expansion and MusicXML integration'],['Recover suitable excluded staff images','464 recovered half-flat-key staves in active splits'],['Add half-sharp-key examples','80 accepted synthetic single-sign variants'],['Broaden and fix the held-out sample','292 test images; 546 half-flat and 391 half-sharp notes'],['Adapt the key-output pathway','Train rhythm embedding/output layers as well as accidentals'],['Measure keys separately from notes','Exact key-sequence matches plus note precision/recall']],[.5,.5])
r2.p('The extension required rebuilding the supported dataset and assigning a new source-based split. Because some new held-out material had previously been in Experiment 2 training, the new study needed to restart from the <b>original pretrained checkpoint</b>, rather than continue the Experiment 2 checkpoint. Otherwise, the supposedly held-out examples could already have influenced the starting weights. [6]')
r2.p('The target of at least 100 half-flat and 100 half-sharp test examples referred to <b>notes</b>, including those altered by a key signature, rather than 100 independently printed signs or 100 key-signature images. The extension also needed to preserve clean-image counting and distinguish generated labels from verified ground truth. These requirements form the starting point of Report 2. [6]')
r2.h('7. Conclusion')
r2.p('Experiment 2 showed that updating a small accidental-output pathway could recover microtonal notes while retaining strong overall note recognition on the supported subset. Half-sharp false detections, low half-flat recall and exclusion of microtonal keys remained material limitations. The appropriate immediate continuation was to add and evaluate microtonal key signatures, as reported in Experiment 3.')
r2.page()
r2.h('References and project evidence')
r2.p('References below identify the local project records supporting the report. They are internal experimental evidence rather than external publications. Paths are relative to the repository root. No new training or inference was performed to write this report.')
for n,path,desc in [(1,'presentation/Dataset_Notes_For_Later.md; staff_dataset_arabic_large/split_summary.json','Dataset preparation, exclusions, split rationale and counts.'),(2,'experiment 2/run/settings.json; experiment 2/run/log_history.json','Recorded optimisation settings and checkpoint selection.'),(3,'experiment 2/final_test/original_model.json; experiment 2/final_test/trained_model.json','Paired held-out test predictions and summary metrics.'),(4,'experiment 2/final_test/duration_audit.json','Supplementary pitch-only duration audit.'),(5,'staff_predict.py; experiment 2/baseline/; experiment 2/02_train/','Metric implementation and full training/validation evaluations.'),(6,'staff_dataset_arabic_large_2/summary.json; exp 3/status.json; exp 3/run/settings.json','Evidence of the implemented continuation documented in Report 2.')]:r2.ref(n,path,desc)

r3=Report(3,'Extending Arabic OMR to microtonal key signatures','Experiment 3: vocabulary integration, dataset version 2 and evaluation')
r3.h('Abstract')
r3.p('This study implements the next-stage work proposed after Experiment 2: adding microtonal key signatures, recovering excluded single-staff examples and evaluating key recognition separately from notes. Sixteen whole-signature tokens were integrated into the label parser, model-loading pathway and MusicXML export. The dataset contained <b>1,893 clean staff images</b>, including 464 staves with half-flat keys and 80 synthetic half-sharp-key staves. Starting from the original pretrained checkpoint, selected accidental and rhythm-output layers were fine-tuned while the encoder and decoder attention remained frozen. On 292 test images, complete-note recall increased from <b>82.70% to 91.81%</b>. Half-flat and half-sharp note recall were 58.24% and 96.68%, respectively. Microtonal key-sequence accuracy was only <b>64/148, or 43.24%</b>. These results establish partial learning, not reliable recognition across supported signatures. [1–4]')
r3.h('1. Relationship to Experiment 2')
r3.p('Experiment 2 excluded half-flat-key systems because its key representation could not express them. Its half-flat test contained only 15 notes. The present study addresses that specific limitation by adding key vocabulary, expanding the label/export pathway and including a larger microtonal test sample. It remains a single-staff recognition experiment and does not modify page segmentation. [1]')
r3.p('The new split includes source pages that had been used for Experiment 2 training. Therefore, this run began from <b>original pretrained checkpoint 396</b>, not the Experiment 2 fine-tuned checkpoint. This prevents the new held-out set from inheriting exposure through the earlier fine-tuning run. The original pretraining corpus was not audited here for overlap with these sources, so this precaution concerns the known project fine-tuning data. [2, 3]')
r3.p('The two experiments use different test distributions and different sample counts. Their absolute test percentages must not be read as a controlled improvement or deterioration between experiments. Valid before/after comparisons are those made within each experiment on its own fixed test set. [3, 4]')
r3.page()
r3.h('2. Vocabulary and pipeline integration')
r3.p('Sixteen optional whole-signature tokens were added: nine half-flat combinations found in prepared labels and seven proposed single-sign half-sharp signatures. Here <i>hb</i> means half-flat, <i>b</i> ordinary flat and <i>h#</i> half-sharp. These are complete signature patterns, not a representation of every possible combination. The table omits the shared <i>keySignature_</i> prefix. [2]')
hf=['Bhb_Ehb','Bb_Ehb','Bhb','Bhb_Eb','Ehb','Bb_Ehb_Ab','Ehb_Fhb','Bhb_Ehb_Ab','Bhb_Ghb_Fhb'];hs=[x+'h#' for x in 'CDEFGAB']
def explain(k):return ', '.join(x[0]+(' half-flat' if x.endswith('hb') else ' half-sharp' if x.endswith('h#') else ' flat') for x in k.split('_'))
r3.table('The 16 added whole-signature patterns.',['Token suffix','Signature'],[[k,explain(k)] for k in hf+hs],[.34,.66])
r3.p('The entries were appended after the existing rhythm vocabulary, preserving the original token IDs. Microtonal keys were enabled for this run with <i>HOMR_MICROTONAL_KEYS=1</i>. Integration covered parsing explicit key alterations, loading an expanded checkpoint, handling the rhythm mask, and exporting the predicted key to MusicXML. Simply adding strings to the vocabulary would not have completed these steps. [2]')
r3.page()
r3.h('3. Dataset version 2')
r3.p('The dataset was rebuilt from the original clean staff images and references, rather than copying Experiment 2’s training-only synthetic half-flat edits into a new held-out set. Of the 496 previously excluded half-flat-key systems, 487 passed additional checks; 464 appear in active splits after buffers and duplicate removal. Eighty accepted synthetic single-sign half-sharp-key variants were retained in the same split as their parent source. Other unsupported multi-staff and invalid examples remained excluded. [1, 3]')
r3.table('Clean images and note counts. Saved distorted variants are excluded.',['Set','Staff images','Half-flat notes','Half-sharp notes'],[['Training','1,318','1,129','1,669'],['Validation','283','225','355'],['Testing','292','546','391'],['Total','1,893','1,900','2,415']],[.25,.25,.25,.25])
r3.table('Images containing each microtonal key type.',['Set','Half-flat keys','Half-sharp keys','Microtonal total'],[['Training','281','50','331'],['Validation','52','13','65'],['Testing','131','17','148'],['Total','464','80','544']],[.25,.25,.25,.25])
r3.p('Counts of notes include alterations inherited from keys; they are not counts of printed signs. The test exceeds 100 notes of each class, but it contains only <b>17 half-sharp-key images</b>. A staff is counted once per key type in the second table, even if a key changes within the line; counts of individual signature tokens can consequently be higher. [3]')
r3.p('The source split used 12-page blocks, buffered 38 staff examples near held-out pages, and removed six exact held-out image duplicates. No exact image hash overlaps remain between active splits. This is not proof of musical-work independence because composition boundaries were not verified. All 16 new tokens have training examples; only four of the nine half-flat combinations appear in testing. [3]')
r3.page()
r3.h('4. Training and evaluation design')
r3.p('Experiment 3 updated the accidental embedding/output layers and the rhythm embedding/output layers. Keys belong to the rhythm vocabulary, so the latter pathway needed to learn the new signature tokens. The encoder and transformer attention remained frozen. This was selective decoder adaptation, not full-decoder or full-model fine-tuning. [2, 3]')
r3.table('Recorded training configuration.',['Setting','Value'],[['Initialisation','Original pretrained checkpoint 396'],['Trainable layers','Accidental and rhythm embeddings/output heads'],['Frozen layers','Encoder, decoder attention and remaining components'],['Batch size / learning rate','4 / 0.001'],['Maximum epochs / early-stopping patience','60 / 10'],['Training stopped / best checkpoint','Epoch 21 / epoch 11']],[.49,.51])
r3.p('The best checkpoint was selected using overall validation accuracy. The saved dataset indexes reference clean images, while the existing training loader applies temporary transformations. Separate clean-image recognition evaluations were completed for training, validation and testing before and after fine-tuning. The training-set evaluation was resumed from the saved best model after interruption; no further optimisation was performed. All six JSON/CSV evaluation pairs were checked for expected row counts, and paired images and references matched within each split. [3, 4]')
r3.h('4.1 Distinguishing the evaluation targets')
r3.p('<b>Note metrics</b> require the duration, pitch and accidental to be correct. Class-specific matches align by duration and pitch, then compare the accidental; recall divides by reference class notes and precision by predicted class notes. Global complete-note matching is recorded separately. Sequence alignment can be ambiguous in repeated passages. [4, 5]')
r3.p('<b>Key-signature accuracy</b> means that the entire predicted key-signature sequence equals the reference sequence for a staff. For example, B half-flat plus E half-flat requires exactly that combination. A correct key does not certify every note on the staff. Only affected pitches inherit its alterations; it does not make all notes half-flats. Key exact-match accuracy should therefore not be called note recall. [4, 5]')
r3.page()
r3.h('5. Results')
overall(r3,3)
classes(r3,3)
r3.p('On testing, the model matched <b>6,040 of 6,579 complete reference notes</b>. The original model correctly recognised zero notes of either new microtonal accidental class. The trained model correctly recognised 318 of 546 half-flats and 378 of 391 half-sharps. It produced 380 half-flat predictions and 522 half-sharp predictions, making the precision/recall distinction material. [4]')
r3.p('The pitch-only duration audit found one half-flat and one half-sharp with correct pitch and accidental but wrong duration. Thus, duration errors explain only a small part of the microtonal misses under this supplementary alignment. Repeated pitches can cause alignment ambiguity, so these findings do not replace the primary duration-sensitive evaluation. [6]')
r3.page()
r3.h('5.1 Key-signature results')
rows=[]
for s,d in EXPS[3].items():
 k=d['trained']['key_signatures'];f=k['half_flat_key'];h=k['half_sharp_key'];rows.append([s,f"{f['exact']}/{f['staffs']}",pct(f['accuracy']),f"{h['exact']}/{h['staffs']}",pct(h['accuracy'])])
r3.table('Exact key-sequence matches after fine-tuning.',['Set','Half-flat correct','Accuracy','Half-sharp correct','Accuracy'],rows,[.17,.23,.17,.25,.18])
r3.p('Across microtonal-key test staves, exact matches increased from zero to <b>64/148 (43.24%)</b>. Across all test staves, including ordinary keys, accuracy increased from 126/292 (43.15%) to 208/292 (71.23%). Ordinary-key matches increased from 126/144 to 144/144. No predicted key token had invalid non-key fields in the saved audit. [4, 7]')
r3.p('<b>All 59 correctly recognised half-flat-key test staves used the same B half-flat + E half-flat combination.</b> The aggregate half-flat-key accuracy therefore does not demonstrate learning of all four combinations present in testing. The five correct half-sharp-key staves represented C, E and A half-sharp signatures. [4]')
r3.p('A frequent error converted the microtonal pattern into an ordinary key: B half-flat + E half-flat became a two-flat key on 29 staves. Other examples included B half-flat becoming a one-flat key on 27 staves and B flat + E half-flat becoming a two-flat key on ten. These observations establish confusion between ordinary and microtonal outputs, but do not identify its sole cause. [7]')
a=ROOT/'presentation/assets/experiment_3/key_Bhb_Ehb.png'
if a.exists():r3.figure(a,'Figure 1. Actual dataset crop of B half-flat + E half-flat, the only half-flat-key combination read correctly in the held-out test. This is a reference image, not a model-generated rendering.',1.0)
r3.page()
r3.h('6. Interpretation')
r3.h('6.1 High half-sharp recall does not mean high reliability')
r3.p('Half-sharp recall of <b>96.68%</b> means that 378 of 391 reference half-sharps were found. Precision of <b>72.41%</b> means that 144 of the 522 half-sharp predictions did not count as correct. They should not all be described as ordinary-sharp substitutions: the total also depends on duration, pitch and alignment. Nevertheless, 136 aligned ordinary-sharp notes were predicted as half-sharps, providing direct evidence of substantial class confusion. [4]')
r3.p('Training contained 1,669 half-sharp notes but only 50 half-sharp-key staves. These are different learning targets: note accidentals use one output pathway, whereas a complete signature uses a rhythm token. The different exposure and representation help explain why good note recall can coexist with poor key accuracy, but no controlled experiment isolated the contribution of sample size. [2–4]')
r3.h('6.2 Half-flat notes and keys remained weak')
r3.p('The model correctly recognised 318 of 546 half-flat notes, leaving 228 without a correct duration-sensitive class match. In aligned comparisons, 195 half-flats became ordinary flats and 31 became naturals. The supplementary duration check found only one additional correct half-flat sign with wrong duration. Thus, the principal observed loss concerns the microtonal alteration, not duration alone. [4, 6]')
r3.p('Incorrect key recognition can also affect how notes should be interpreted because some reference alterations are inherited from the signature. The present metrics do not isolate how much of the note error is caused by the key pathway rather than direct note-symbol recognition. Claims about the mechanism therefore require a targeted follow-up.')
r3.h('6.3 Why freezing was reasonable, and why it may limit progress')
r3.p('Freezing retained the pretrained representation, reduced the number of adjustable weights and limited the risk of memorising a relatively small training set. It was a reasonable first configuration, not a requirement or a proven optimum. The encoder already supplied musical features, and some decoder-output adaptation could be learned without changing them.')
r3.p('Weak discrimination of similar symbols makes partial visual adaptation worth testing now. However, <b>the results do not prove that freezing the encoder caused the errors</b>. The decoder attention was frozen too; limited and uneven examples, label quality, complete-pattern token design and key-related ambiguity may also contribute. A controlled ablation is needed before assigning the main cause.')
r3.page()
r3.h('7. Recommended next experiment')
r3.p('The next study should test whether allowing a limited part of the encoder to adapt improves validation performance. Begin with a few late encoder layers at a small learning rate while retaining the existing trainable output layers. Keep the frozen configuration as the comparison condition. If decoder-attention adaptation is investigated, treat it as a separate condition rather than changing several major components simultaneously.')
r3.p('Unfreezing every layer immediately would increase the number of trainable parameters and the risk of overfitting or losing existing skills. This does not mean full fine-tuning can never work; it means partial unfreezing provides a more cautious first comparison. Select its depth, learning rate and stopping point using validation, tracking ordinary symbols as well as the microtonal targets.')
r3.h('7.1 Fair initialisation and training exposure')
r3.p('For a controlled comparison, initialise both configurations from <b>the same original pretrained checkpoint</b>, with matched expanded-vocabulary initialisation, split, preprocessing, training budget and checkpoint-selection rule. The intended difference is which layers can update. Where feasible, repeat runs with several seeds to distinguish a stable effect from run-to-run variation.')
r3.p('Continuing from the Experiment 3 fine-tuned checkpoint is a valid additional-training experiment, but it answers a different question. It combines extra previous training with a change in trainable layers. An improvement could then reflect additional training, unfreezing, or both. More training alone does not guarantee better held-out performance and can increase overfitting.')
r3.h('7.2 Data reuse, leakage and final testing')
r3.p('Reusing the training split is normal. Evaluation on a test image does not update model weights, so testing again is not itself training leakage. However, test mistakes have now informed the proposed changes. Repeatedly choosing methods from those mistakes can indirectly overfit the benchmark. Subsequent tuning should use validation; the existing test should be labelled an exploratory comparison rather than a fresh independent confirmation.')
r3.p('A final claim should ideally be checked on untouched, source-separated material with independently reviewed labels. Moving previously trained images into a newly named test folder would not create a fresh test. New training examples should broaden half-flat patterns and half-sharp-key coverage, while ordinary flats and sharps should be included as difficult negative examples. Any derived variants must remain with their parent source group.')
r3.page()
r3.h('8. Limitations and conclusion')
r3.p('The dataset is rendered, not a verified collection of original scanned staff transcriptions. Half-sharp keys are synthetic, and only 17 test images contain them. Four of nine half-flat-key combinations are represented in testing; the full vocabulary does not cover all possible combinations. Source-page grouping and exact duplicate removal reduce overlap but do not establish independence of musical works. There was one run without confidence intervals or a repeated-seed comparison. [1–4]')
r3.p('Experiment 3 completed the key-signature extension proposed in Report 1 and demonstrated that the expanded model can produce valid microtonal signatures and recognise many microtonal notes. Nevertheless, key exact-match accuracy remained 43.24%, half-flat note recall remained 58.24%, and half-sharp precision was only 72.41%. A successful overall note score should not obscure those weaknesses. The next justified step is a controlled partial-unfreezing study, supported by richer examples and a genuinely untouched final evaluation set.')
r3.h('References and project evidence')
r3.p('These references identify internal project evidence; paths are relative to the repository root. Report generation did not change the model or rerun training/evaluation.')
for n,path,desc in [(1,'presentation/Experiment_2_Report.pdf; presentation/Dataset_Notes_For_Later.md','Prior findings, exclusions and rationale for the continuation.'),(2,'homr_source/homr/transformer/vocabulary.py; homr_source/homr/microtonal_keys.py; homr_source/training/architecture/transformer/tromr_arch.py','Vocabulary, key conversion and model expansion implementation.'),(3,'staff_dataset_arabic_large_2/summary.json; exp 3/run/settings.json; exp 3/run/log_history.json; exp 3/status.json','Dataset preparation, training settings and completion record.'),(4,'exp 3/results_summary.json; exp 3/final_test/original_model.json; exp 3/final_test/trained_model.json','Consolidated metrics and paired full test predictions.'),(5,'staff_predict.py; exp 3/baseline/; exp 3/02_train/','Metric implementation and full train/validation predictions.'),(6,'exp 3/final_test/duration_audit.json','Supplementary duration analysis using pitch-only alignment.'),(7,'exp 3/final_test/key_signature_audit.json','Key-signature exact matches and common confusions.')]:r3.ref(n,path,desc)

# Add the actual visual evidence used in the two presentations.
# Text and image captions remain editable in Word; no slide screenshots are used.
def splice_before(report,heading,blocks):
    i=next(i for i,b in enumerate(report.blocks) if b[0]=='heading' and b[1]==heading)
    report.blocks[i:i]=blocks

def plain_note(note):
    rhythm,pitch,sign=note.split()
    dur=rhythm.removeprefix('note_')
    dotted=dur.endswith('.'); base=dur.rstrip('.')
    dur=('dotted ' if dotted else '')+{'1':'whole note','2':'half note','4':'quarter note','8':'eighth note','16':'sixteenth note','32':'thirty-second note'}.get(base,'duration '+base)
    return f"{pitch}, {dur}, "+{'hb':'half-flat','h#':'half-sharp','b':'flat','#':'sharp','_':'natural'}.get(sign,sign)

old2=load('experiment 2/final_test/original_model.json')['staffs']
new2=load('experiment 2/final_test/trained_model.json')['staffs']
examples2=[
 ('00014_L__d970eea4b802_system_007','Half-flat correctly identified',[12],'The selected half-flat is correct after fine-tuning.'),
 ('00012_L__3c2b63350a0c_system_002','Half-sharps correctly identified',[4,7,26],'All three selected half-sharps are correct after fine-tuning.'),
 ('00014_L__d970eea4b802_system_003','Half-flats still missed',[5,8,15],'Two selected half-flats remain ordinary flats; the selected half-sharp is correct.'),
 ('00017_R__1814eb07094b_system_003','False half-sharp detections',[6,8,14],'Selected ordinary sharps are incorrectly predicted as half-sharps.'),
 ('00012_L__3c2b63350a0c_system_004','Correct sign, wrong duration',[1],'The F4 half-sharp has the right sign, but an eighth note is read as a sixteenth note.')]
v2=Report(2,'','')
for j,(key,title,positions,comment) in enumerate(examples2):
    if j%2==0:
        if j:v2.page()
        v2.h(f'4.2 Visual test examples ({j//2+1}/3)')
        v2.p('The following staff images and selected note comparisons are the same test cases shown in the Experiment 2 presentation. Note numbers index reference notes, not pixel positions. A correct selected note does not imply a completely correct staff.')
    s=next(s for s in new2 if key in s['image']);a=next(a for a in old2 if a['image']==s['image'])
    assert s['reference']==a['reference']
    assert len(s['reference'])==len(s['predicted'])==len(a['predicted'])
    v2.figure(s['image'],f'Figure 2.{j+1}. {title}. Source {key.split("__")[0]}, staff {key.split("system_")[-1]}.',1.0)
    rows=[]
    for pos in positions:
        idx=pos-1
        rows.append([pos,s['reference'][idx],a['predicted'][idx],s['predicted'][idx]])
    v2.table(comment,['Note','Reference','Original model','Fine-tuned model'],rows,[.09,.30,.30,.31])
    if j==4:v2.p('Notation in the comparisons: note_8 = eighth note; note_16 = sixteenth note; a dot denotes a dotted duration; hb = half-flat; h# = half-sharp; b = ordinary flat; # = ordinary sharp; _ = natural/no accidental. These examples illustrate the aggregate findings rather than replace the numerical evaluation.')
v2.page();splice_before(r2,'5. Interpretation and limitations',v2.blocks)

manifest=load('presentation/assets/experiment_3/example_manifest.json')
g=Report(3,'','')
for title,marker in [('Half-flat key signatures','hb'),('Half-sharp key signatures','h#')]:
    g.h(('2.1' if marker=='hb' else '2.2')+' Visual catalogue: '+title.lower())
    g.p('These are actual crops of the prepared staff images used in the Experiment 3 presentation. Clefs and sometimes a time signature or the first note remain visible. The labels describe the key symbols; these reference pictures do not imply successful recognition by the model.')
    entries=[x for x in manifest['key_gallery'] if marker in x['token']]
    g.blocks.append(('gallery',[(str(ROOT/e['crop']),e['token'].removeprefix('keySignature_'),explain(e['token'].removeprefix('keySignature_'))) for e in entries]))
    g.p('hb = half-flat; b = ordinary flat; h# = half-sharp. Half-sharp keys are synthetic single-sign examples. Together, the two catalogue pages show all 16 added whole-signature patterns.')
    g.page()
splice_before(r3,'3. Dataset version 2',g.blocks)
v3=Report(3,'','')
byimage={s['image']:s for s in load('exp 3/final_test/trained_model.json')['staffs']}
old3={s['image']:s for s in load('exp 3/final_test/original_model.json')['staffs']}
figure_number=2
for variable in ['half-flat notes','half-sharp notes','half-flat keys','half-sharp keys']:
    v3.h('5.'+str(2+['half-flat notes','half-sharp notes','half-flat keys','half-sharp keys'].index(variable))+' Successful test examples: '+variable)
    v3.p('Four successful identifications from the Experiment 3 presentation. These are selected test cases, not a representative sample of accuracy. Other notes on the same staff may still be wrong.')
    if variable=='half-flat keys':v3.p('<b>All 59 correct half-flat keys in testing use B half-flat + E half-flat.</b> The four examples below therefore repeat this combination; no successful examples of other half-flat combinations are claimed.')
    for e in [e for e in manifest['successful_examples'] if e['variable']==variable]:
        s=byimage[e['image']]
        page=re.search(r'-(\d{5})_([LR])',Path(e['image']).name);system=re.search(r'system_(\d+)',Path(e['image']).name)
        label=f'Source {int(page[1])}{page[2]}, staff {int(system[1])}'
        pos=e['reference_note_position']
        if pos is not None:
            assert e['reference']==e['prediction']
            caption=f'Figure 3.{figure_number}. {label}. Note {pos}: reference and fine-tuned prediction = {plain_note(e["reference"])}. Original model = {plain_note(old3[e["image"]]["predicted"][pos-1])}.'
        else:
            assert s['key_signature_exact']
            caption=f'Figure 3.{figure_number}. {label}. Reference key = predicted key: '+ '; '.join(explain(k.removeprefix('keySignature_')) for k in e['reference'])+'. This certifies the key sequence only.'
        v3.figure(e['image'],caption,.83)
        figure_number+=1
    v3.page()
splice_before(r3,'6. Interpretation',v3.blocks)


# The same content drives both deliverables; neither is a slide screenshot export.
def add_docx_runs(paragraph,text):
    bold=italic=False
    for part in re.split(r'(<b>|</b>|<i>|</i>)',text):
        if part=='<b>':bold=True
        elif part=='</b>':bold=False
        elif part=='<i>':italic=True
        elif part=='</i>':italic=False
        elif part:
            run=paragraph.add_run(html.unescape(part));run.bold=bold;run.italic=italic

def build_docx(r):
    d=Document();sec=d.sections[0];sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    sec.top_margin=sec.bottom_margin=Cm(2.4);sec.left_margin=sec.right_margin=Cm(2.5)
    sec.header_distance=sec.footer_distance=Cm(1.15)
    for name in ['Normal','Body Text','Title','Subtitle','Heading 1','Heading 2','Caption']:
        st=d.styles[name];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
    st=d.styles['Normal'];st.font.size=Pt(12);st.paragraph_format.line_spacing=1.3;st.paragraph_format.space_after=Pt(8)
    st.paragraph_format.widow_control=True
    for name,size in [('Heading 1',14),('Heading 2',12)]:
        st=d.styles[name];st.font.size=Pt(size);st.font.bold=True;st.paragraph_format.space_before=Pt(12);st.paragraph_format.space_after=Pt(7);st.paragraph_format.keep_with_next=True
    d.styles['Caption'].font.size=Pt(11);d.styles['Caption'].font.italic=True
    header=sec.header.paragraphs[0];header.text=f'ARABIC MAQAM OMR  |  EXPERIMENT {r.num}';header.runs[0].font.size=Pt(9)
    footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    run=footer.add_run();fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');run._r.addnext(fld)
    p=d.add_paragraph();rr=p.add_run(f'EXPERIMENTAL REPORT {r.num-1} OF 2');rr.bold=True;rr.font.size=Pt(11)
    p=d.add_paragraph();rr=p.add_run(r.title);rr.bold=True;rr.font.size=Pt(21)
    p=d.add_paragraph(r.subtitle);p.runs[0].font.size=Pt(13)
    p=d.add_paragraph(DATE);p.runs[0].font.size=Pt(11)
    for b in r.blocks:
        if b[0]=='page':d.add_page_break()
        elif b[0]=='heading':
            d.add_heading(b[1],level=2 if re.match(r'\d+\.\d+',b[1]) else 1)
        elif b[0]=='paragraph':
            p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.LEFT if b[1].startswith('[') else WD_ALIGN_PARAGRAPH.JUSTIFY;add_docx_runs(p,b[1])
        elif b[0]=='table':
            _,caption,heads,rows,widths=b
            d.add_paragraph(caption,style='Caption')
            table=d.add_table(rows=1,cols=len(heads));table.autofit=False
            for col,w in zip(table.columns,widths):col.width=Cm(16*w)
            trpr=table.rows[0]._tr.get_or_add_trPr();repeat=OxmlElement('w:tblHeader');trpr.append(repeat)
            for i,h in enumerate(heads):table.rows[0].cells[i].text=h
            for row in rows:
                for cell,text in zip(table.add_row().cells,row):cell.text=text
            for j,row in enumerate(table.rows):
                for cell,w in zip(row.cells,widths):
                    cell.width=Cm(16*w)
                    for p in cell.paragraphs:
                        p.paragraph_format.space_after=Pt(5);p.paragraph_format.space_before=Pt(4);p.paragraph_format.line_spacing=1.1
                        for run in p.runs:run.font.size=Pt(11);run.bold=j==0
                    if j==0:
                        borders=OxmlElement('w:tcBorders');edge=OxmlElement('w:bottom');edge.set(qn('w:val'),'single');edge.set(qn('w:sz'),'8');edge.set(qn('w:color'),'000000');borders.append(edge);cell._tc.get_or_add_tcPr().append(borders)
                pr=row._tr.get_or_add_trPr();pr.append(OxmlElement('w:cantSplit'))
            d.add_paragraph().paragraph_format.space_after=Pt(1)
        elif b[0]=='gallery':
            entries=b[1];table=d.add_table(rows=(len(entries)+2)//3,cols=3);table.autofit=False
            for col in table.columns:col.width=Cm(16/3)
            for i,(path,label,meaning) in enumerate(entries):
                cell=table.rows[i//3].cells[i%3]
                with PILImage.open(path) as im:w,h=im.size
                width=min(4.8,2.4*w/h)
                p=cell.paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run().add_picture(path,width=Cm(width))
                for value,bold in [(label,True),(meaning,False)]:
                    p=cell.add_paragraph();p.paragraph_format.line_spacing=1.1;p.paragraph_format.space_after=Pt(7)
                    run=p.add_run(value);run.bold=bold;run.font.size=Pt(11)
            d.add_paragraph()
        elif b[0]=='figure':
            _,path,caption,maxheight=b
            with PILImage.open(path) as im:w,h=im.size
            width=min(16,maxheight*2.54*w/h)
            p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.keep_with_next=True;p.add_run().add_picture(path,width=Cm(width))
            d.add_paragraph(caption,style='Caption')
    d.core_properties.title=r.title;d.core_properties.subject=r.subtitle;d.core_properties.author='';d.core_properties.keywords='Arabic OMR, microtonal notation, experiment '+str(r.num)
    d.save(OUT/f'Experiment_{r.num}_Report.docx')

def pdf_markup(text):
    # Escape content while retaining only deliberate emphasis tags.
    return escape(text).replace('&lt;b&gt;','<b>').replace('&lt;/b&gt;','</b>').replace('&lt;i&gt;','<i>').replace('&lt;/i&gt;','</i>')

def build_pdf(r):
    styles={
      'body':ParagraphStyle('body',fontName='Academic',fontSize=12,leading=15.6,spaceAfter=8,alignment=TA_JUSTIFY,splitLongWords=True),
      'reference':ParagraphStyle('reference',fontName='Academic',fontSize=12,leading=15.6,spaceAfter=8,alignment=TA_LEFT,splitLongWords=True),
      'head':ParagraphStyle('head',fontName='Academic-Bold',fontSize=14,leading=18,spaceBefore=11,spaceAfter=7,keepWithNext=True),
      'subhead':ParagraphStyle('subhead',fontName='Academic-Bold',fontSize=12,leading=16,spaceBefore=10,spaceAfter=6,keepWithNext=True),
      'caption':ParagraphStyle('caption',fontName='Academic-Italic',fontSize=11,leading=13.5,spaceBefore=4,spaceAfter=7,keepWithNext=True),
      'cell':ParagraphStyle('cell',fontName='Academic',fontSize=11,leading=13),
      'cellhead':ParagraphStyle('cellhead',fontName='Academic-Bold',fontSize=11,leading=13),
    }
    story=[]
    story.append(Paragraph(f'EXPERIMENTAL REPORT {r.num-1} OF 2',ParagraphStyle('label',fontName='Academic-Bold',fontSize=11,leading=14,spaceAfter=12)))
    story.append(Paragraph(escape(r.title),ParagraphStyle('title',fontName='Academic-Bold',fontSize=21,leading=25,spaceAfter=10)))
    story.append(Paragraph(escape(r.subtitle),ParagraphStyle('subtitle',fontName='Academic',fontSize=13,leading=17,spaceAfter=10)))
    story.append(Paragraph(DATE,ParagraphStyle('date',fontName='Academic',fontSize=11,leading=14,spaceAfter=12)))
    avail=A4[0]-2*2.5*28.3464567
    for b in r.blocks:
        if b[0]=='page':story.append(PageBreak())
        elif b[0]=='heading':story.append(Paragraph(escape(b[1]),styles['subhead' if re.match(r'\d+\.\d+',b[1]) else 'head']))
        elif b[0]=='paragraph':story.append(Paragraph(pdf_markup(b[1]),styles['reference' if b[1].startswith('[') else 'body']))
        elif b[0]=='table':
            _,caption,heads,rows,widths=b
            story.append(Paragraph(escape(caption),styles['caption']))
            content=[[Paragraph(escape(h),styles['cellhead']) for h in heads]]+[[Paragraph(escape(cell),styles['cell']) for cell in row] for row in rows]
            t=Table(content,colWidths=[w*avail for w in widths],repeatRows=1,hAlign='LEFT')
            t.setStyle(TableStyle([('LINEBELOW',(0,0),(-1,0),.75,colors.black),('LINEBELOW',(0,-1),(-1,-1),.5,colors.black),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
            story.extend([t,Spacer(1,9)])
        elif b[0]=='gallery':
            entries=b[1];cells=[]
            for path,label,meaning in entries:
                with PILImage.open(path) as im:w,h=im.size
                ih=min(72,(avail/3-14)*h/w);iw=ih*w/h
                cells.append([Image(path,width=iw,height=ih),Paragraph(escape(label),styles['cellhead']),Spacer(1,4),Paragraph(escape(meaning),styles['cell'])])
            while len(cells)%3:cells.append('')
            t=Table([cells[i:i+3] for i in range(0,len(cells),3)],colWidths=[avail/3]*3)
            t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),16)]))
            story.extend([t,Spacer(1,10)])
        elif b[0]=='figure':
            _,path,caption,maxheight=b
            with PILImage.open(path) as im:w,h=im.size
            height=min(maxheight*72,avail*h/w);width=height*w/h
            story.append(KeepTogether([Image(path,width=width,height=height),Paragraph(escape(caption),styles['caption'])]))
    def frame(canvas,doc):
        canvas.saveState();canvas.setFillColor(colors.black);canvas.setFont('Academic',9)
        canvas.drawString(2.5*28.3464567,A4[1]-1.35*28.3464567,f'ARABIC MAQAM OMR  |  EXPERIMENT {r.num}')
        canvas.setLineWidth(.4);canvas.line(2.5*28.3464567,A4[1]-1.6*28.3464567,A4[0]-2.5*28.3464567,A4[1]-1.6*28.3464567)
        canvas.drawRightString(A4[0]-2.5*28.3464567,1.2*28.3464567,str(doc.page));canvas.restoreState()
    doc=SimpleDocTemplate(str(OUT/f'Experiment_{r.num}_Report.pdf'),pagesize=A4,rightMargin=2.5*28.3464567,leftMargin=2.5*28.3464567,topMargin=2.4*28.3464567,bottomMargin=2.4*28.3464567,title=r.title,author='',subject=r.subtitle)
    doc.build(story,onFirstPage=frame,onLaterPages=frame)

for report in [r2,r3]:
    build_docx(report);build_pdf(report)
    print(f'Created Experiment_{report.num}_Report.docx and .pdf')
