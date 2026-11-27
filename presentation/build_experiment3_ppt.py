#!/usr/bin/env python3
"""Build the clean, editable continuation presentation from saved experiment data.

Requires python-pptx and Pillow. No inference or training is run here.
"""
from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'presentation'
ASSETS = OUT / 'assets' / 'experiment_3'
ASSETS.mkdir(parents=True,exist_ok=True)
PREVIEW = OUT / 'preview' / 'experiment_3'
PREVIEW.mkdir(parents=True,exist_ok=True)
W, H, SCALE = 13.333333, 7.5, 120
COLORS = {'ink':'000000','muted':'555555','teal':'000000','light':'BBBBBB','red':'000000','white':'FFFFFF'}
FONT = '/usr/share/fonts/truetype/lato/Lato-Regular.ttf'
BOLD = '/usr/share/fonts/truetype/lato/Lato-Bold.ttf'
prs = Presentation(); prs.slide_width = Inches(W); prs.slide_height = Inches(H)

class Canvas:
    def __init__(self, title, subtitle='', notes=''):
        self.slide = prs.slides.add_slide(prs.slide_layouts[6])
        self.slide.background.fill.solid(); self.slide.background.fill.fore_color.rgb = RGBColor.from_string(COLORS['white'])
        self.im = Image.new('RGB',(round(W*SCALE),round(H*SCALE)),'white'); self.draw = ImageDraw.Draw(self.im)
        self.text(title,.72,.34,11.95,.54,29,'ink',bold=True)
        self.line(.72,1.03,1.3,'teal',2.2)
        if subtitle: self.text(subtitle,.72,1.12,11.9,.42,14,'muted')
        self.text(f'{len(prs.slides):02}',12.10,7.13,.48,.20,9,'muted',align='right')
        if notes:
            self.slide.notes_slide.notes_text_frame.text = notes

    def text(self, value, x,y,w,h, size=18, color='ink', bold=False, align='left', mono=False):
        box = self.slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = box.text_frame; tf.clear(); tf.word_wrap=True
        tf.margin_left = tf.margin_right = Inches(0); tf.margin_top = tf.margin_bottom = Inches(0)
        tf.vertical_anchor = MSO_ANCHOR.TOP
        lines = str(value).split('\n')
        for i,line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = {'left':PP_ALIGN.LEFT,'right':PP_ALIGN.RIGHT,'center':PP_ALIGN.CENTER}[align]
            p.space_after=Pt(0); p.space_before=Pt(0)
            run=p.add_run(); run.text=line; run.font.name='DejaVu Sans Mono' if mono else 'Lato'; run.font.size=Pt(size); run.font.bold=bold; run.font.color.rgb=RGBColor.from_string(COLORS[color])
        # Pillow preview uses the same positions and font sizes; PPTX itself is editable.
        fpath = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf' if mono else (BOLD if bold else FONT)
        font = ImageFont.truetype(fpath,round(size*SCALE/72))
        px, py = int(x*SCALE),int(y*SCALE)
        for line in lines:
            tw=self.draw.textlength(line,font=font)
            tx=px if align=='left' else px+(w*SCALE-tw if align=='right' else (w*SCALE-tw)/2)
            self.draw.text((tx,py),line,font=font,fill='#'+COLORS[color],stroke_width=0)
            py+=round(size*SCALE/72*1.24)
        return box

    def line(self,x,y,length,color='light',width=1):
        from pptx.enum.shapes import MSO_CONNECTOR
        sh=self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x),Inches(y),Inches(x+length),Inches(y))
        sh.line.color.rgb=RGBColor.from_string(COLORS[color]); sh.line.width=Pt(width)
        self.draw.line((x*SCALE,y*SCALE,(x+length)*SCALE,y*SCALE),fill='#'+COLORS[color],width=max(1,round(width*SCALE/72)))

    def image(self,path,x,y,w,h):
        with Image.open(path) as img:
            size=img.size
            scale=min(w/size[0],h/size[1]); iw,ih=size[0]*scale,size[1]*scale
            ix=x+(w-iw)/2; iy=y+(h-ih)/2
            self.slide.shapes.add_picture(str(path), Inches(ix), Inches(iy), width=Inches(iw), height=Inches(ih))
            preview=img.convert('RGB').resize((round(iw*SCALE),round(ih*SCALE)),Image.Resampling.LANCZOS)
            self.im.paste(preview,(round(ix*SCALE),round(iy*SCALE)))

    def save_preview(self):
        p=PREVIEW / f'{len(prs.slides):02d}.png'; self.im.save(p); return p


previews=[]
def finish(c): previews.append(c.save_preview())
def percent(x): return f'{100*x:.2f}%'
def row(c,y,values,xs,sizes=None,bold=False,color='ink'):
    for i,(v,x) in enumerate(zip(values,xs)):
        c.text(str(v),x,y,(sizes or [2.5]*len(values))[i],.38,17,color,bold)


from difflib import SequenceMatcher
from collections import Counter
import re

results=json.loads((ROOT/'exp 3/results_summary.json').read_text())['results']
source=json.loads((ROOT/'exp 3/final_test/trained_model.json').read_text())['staffs']
original={s['image']:s for s in json.loads((ROOT/'exp 3/final_test/original_model.json').read_text())['staffs']}
data=json.loads((ROOT/'staff_dataset_arabic_large_2/summary.json').read_text())['splits']
HF=['Bhb_Ehb','Bb_Ehb','Bhb','Bhb_Eb','Ehb','Bb_Ehb_Ab','Ehb_Fhb','Bhb_Ehb_Ab','Bhb_Ghb_Fhb']
HS=[x+'h#' for x in 'CDEFGAB']
manifest={'key_gallery':[],'successful_examples':[]}

def describe(token):
    bits=token.removeprefix('keySignature_').split('_')
    return ', '.join(b[0]+(' half-flat' if b.endswith('hb') else ' half-sharp' if b.endswith('h#') else ' flat') for b in bits)

def short(path):
    s=Path(path).stem
    page=re.search(r'-(\d{5})_([LR])',s)
    system=re.search(r'system_(\d+)',s)
    return f"Source {int(page[1])}{page[2]} / staff {int(system[1])}"

def table(c,headers,rows,widths,y=1.9,step=.65,size=18):
    xs=[.78]
    for w in widths[:-1]: xs.append(xs[-1]+w)
    for i,(v,x,w) in enumerate(zip(headers,xs,widths)):
        c.text(v,x,y,w-.12,.55,12,'ink',True)
    c.line(.78,y+.6,sum(widths),'ink',1.2)
    for j,vals in enumerate(rows):
        yy=y+.83+j*step
        for v,x,w in zip(vals,xs,widths):c.text(str(v),x,yy,w-.12,.48,size,'ink',j==len(rows)-1 and str(vals[0]).lower().startswith('total'))
        c.line(.78,yy+.48,sum(widths),'light',.5)

def point(c,y,heading,detail):
    c.text(heading,.85,y,11.6,.45,23,'ink',True)
    c.text(detail,.85,y+.57,11.6,.85,18,'muted')

def key_crop(path,out):
    # Real rendered staff prefix, including clef and the opening key signature.
    im=Image.open(path).convert('L').convert('RGB')
    im=im.crop((0,0,min(im.width,290),im.height))
    im.save(out)
    return out

# Find real rendered examples for every new whole-signature token.
key_images={}
for split in ['train','validation','test']:
    for line in (ROOT/f'staff_dataset_arabic_large_2/{split}.txt').read_text().splitlines():
        img,tokens=line.split(',')
        keys=[l.split()[0] for l in Path(tokens).read_text().splitlines() if l.startswith('keySignature_')]
        if keys and keys[0] in ['keySignature_'+k for k in HF+HS] and keys[0] not in key_images:
            key_images[keys[0]]=img
assert len(key_images)==16

c=Canvas('Microtonal key signatures','Experiment 3 / Arabic OMR fine-tuning',
 'Continuation presentation using saved experiment-3 predictions. No new training or inference was run to create this deck. Figures are from clean rendered single-staff data. Interpretation separates observations from hypotheses.')
c.text('16 new key-signature tokens',.85,2.0,11.6,.72,36,'ink',True)
c.line(.85,2.95,10.8,'ink',2)
c.text('9 half-flat combinations + 7 single half-sharp signatures',.85,3.32,11.6,.65,23)
c.text('What was added. What was learned. What needs to change.',.85,4.5,11.6,.6,22,'muted')
c.text('Black-and-white report / saved model and held-out test evidence',.85,6.15,11.6,.5,15,'muted');finish(c)

for title,keys,columns in [('The 9 half-flat key signatures',HF,3),('The 7 half-sharp key signatures',HS,4)]:
    c=Canvas(title,'Actual rendered examples / the opening staff is cropped to enlarge the key',
      'These are real crops from the prepared rendered dataset, not model-generated notation. A half-flat is hb, an ordinary flat is b, and a half-sharp is h#. Clef and sometimes time signature or the first note remain visible. The seven half-sharp signatures were added synthetically and contain one key sign each.')
    for i,k in enumerate(keys):
        token='keySignature_'+k; x=.8+(i%columns)*(11.8/columns); y=1.73+(i//columns)*(1.64 if columns==3 else 2.4)
        p=key_crop(key_images[token],ASSETS/f'key_{k.replace("#","sharp")}.png')
        width=11.8/columns-.22
        c.image(p,x,y,width,1.05 if columns==3 else 1.5)
        c.text(k,x,y+(1.08 if columns==3 else 1.52),width,.3,17,'ink',True)
        c.text(describe(token),x,y+(1.4 if columns==3 else 1.93),width,.42,11 if columns==3 else 13,'muted')
        manifest['key_gallery'].append({'token':token,'source_image':key_images[token],'crop':str(p.relative_to(ROOT))})
    c.text('hb = half-flat    b = ordinary flat    h# = half-sharp',.8,6.9,11.8,.25,12,'muted');finish(c)

c=Canvas('Dataset statistics','staff_dataset_arabic_large_2 / clean single-staff images',
 'Counts exclude saved distorted variants. Half-flat and half-sharp note counts include alterations inherited from key signatures; they are not counts of independently printed accidental signs. The source collection contains 302 clean rendered page images from 164 scores, converted into staff examples.')
table(c,['SET','STAFF IMAGES','HALF-FLAT NOTES','HALF-SHARP NOTES'],[
 ['Training','1,318','1,129','1,669'],['Validation','283','225','355'],['Testing','292','546','391'],['Total','1,893','1,900','2,415']],[3.1,2.8,2.9,3.0],step=.7,size=22)
c.text('Notes include those affected by a key signature.',.8,6.35,11.7,.4,18,'ink',True);finish(c)

c=Canvas('How many staves contain each key type?','Count of images containing microtonal key signatures',
 'A staff is counted once per key type even if the key changes within it. Individual signature occurrences are shown on the next two slides. The test minimum of 100 refers to notes of each accidental class, not 100 key-signature images. Half-sharp key staves are synthetic.')
table(c,['SET','HALF-FLAT KEYS','HALF-SHARP KEYS','TOTAL MICROTONAL'],[
 ['Training','281','50','331'],['Validation','52','13','65'],['Testing','131','17','148'],['Total','464','80','544']],[3.1,2.8,2.9,3.0],step=.7,size=22)
c.text('Test: 546 half-flat notes and 391 half-sharp notes; only 17 half-sharp-key images.',.8,6.35,11.7,.5,16,'ink',True);finish(c)

for title,keys in [('Half-flat key combinations in each set',HF),('Half-sharp key signatures in each set',HS)]:
    c=Canvas(title,'Signature occurrences / a staff may contain a key change',
      'These count reference key-signature tokens, not images. Consequently the half-flat occurrence total can exceed the number of half-flat-key staves. Four of the nine half-flat combinations appear in the test set; all seven half-sharp types appear in it.')
    rows=[]
    for k in keys:
        counts=[data[s]['key_signatures'].get('keySignature_'+k,0) for s in ['train','validation','test']]
        rows.append([k,*counts,sum(counts)])
    totals=[sum(row[j] for row in rows) for j in range(1,5)]
    rows.append(['Total',*totals])
    table(c,['SIGNATURE','TRAIN','VALIDATION','TEST','TOTAL'],rows,[4,1.8,2.2,1.8,2],y=1.56,step=.43 if len(keys)==9 else .52,size=16)
    c.text('hb = half-flat    b = ordinary flat    h# = half-sharp',.8,6.9,11.8,.25,12,'muted');finish(c)

c=Canvas('How the data were prepared','Recover key-signature staves, then keep source groups together',
 '487 of the 496 formerly excluded half-flat-key staves passed additional checks. The active split contains 464 after buffers and duplicates. Eighty accepted synthetic half-sharp-key variants remain in the same split as their source. Source blocks span 12 consecutive scanned page sides. Thirty-eight staff examples are buffered and six duplicate held-out images removed; no exact-image overlap remains. Musical composition boundaries are unverified.')
point(c,1.83,'Recover the previously excluded key-signature examples','464 recovered half-flat-key staves and 80 synthetic half-sharp-key staves are active.')
point(c,3.34,'Split by source-page blocks, not individual staff images','Keep nearby pages together; buffer training pages next to held-out blocks.')
point(c,4.85,'Keep training, validation and testing separate','No exact image overlap. Actual composition boundaries remain unverified.');finish(c)

c=Canvas('What was trained?','Original pretrained model / selected decoder layers updated',
 'Experiment 3 starts from original pretrained checkpoint 396. Accidental and rhythm token embeddings and output heads are trainable. Key signatures belong to the rhythm vocabulary. Encoder and transformer attention layers are frozen. Batch size 4, learning rate 0.001, maximum 60 epochs, early stopping patience 10. Training stopped at epoch 21; epoch 11 was selected by validation accuracy. Online training augmentations remain enabled; saved dataset counts are clean images only.')
point(c,1.8,'Trained: accidental and rhythm embeddings + output heads','The rhythm vocabulary contains the 16 new whole-key-signature tokens.')
point(c,3.3,'Frozen: encoder and decoder attention','We trained only parts of the decoder, not the complete decoder.')
point(c,4.8,'Best checkpoint: epoch 11 / training stopped at epoch 21','Chosen using validation; saved test predictions were produced afterward.');finish(c)

# Select exactly four successful held-out examples per variable.
selected={}
for marker,name in [('hb','half-flat notes'),('h#','half-sharp notes')]:
    candidates=[]
    for s in source:
        old=original[s['image']]
        if not(len(s['reference'])==len(s['predicted'])==len(old['predicted'])):continue
        hits=[i for i,(r,p,o) in enumerate(zip(s['reference'],s['predicted'],old['predicted'])) if r==p and r.split()[2]==marker and o!=r]
        if hits:candidates.append((s,hits[0]))
    candidates.sort(key=lambda z:(z[0]['ref_notes'],Path(z[0]['image']).name))
    chosen=[];seen=set()
    for item in candidates:
        score=Path(item[0]['image']).stem.split('_system')[0]
        if score not in seen:chosen.append(item);seen.add(score)
        if len(chosen)==4:break
    for item in candidates:
        if len(chosen)>=4:break
        if item not in chosen:chosen.append(item)
    assert len(chosen)==4,(name,len(chosen));selected[name]=chosen
for marker,name in [('hb','half-flat keys'),('h#','half-sharp keys')]:
    candidates=[(s,None) for s in source if s['key_signature_exact'] and any(marker in k for k in s['reference_key_signatures'])]
    candidates.sort(key=lambda z:(z[0]['reference_key_signatures'],z[0]['ref_notes']))
    chosen=[];seen=set()
    for item in candidates:
        key=tuple(item[0]['reference_key_signatures'])
        if key not in seen:chosen.append(item);seen.add(key)
    for item in candidates:
        if len(chosen)>=4:break
        if item not in chosen:chosen.append(item)
    assert len(chosen)>=4; selected[name]=chosen[:4]

for name,examples in selected.items():
    for page in range(2):
        iskey=name.endswith('keys')
        c=Canvas('Successful identification: '+name,f'Held-out testing / examples {page*2+1} and {page*2+2} of 4'+(' / same key combination' if name=='half-flat keys' else ''),
          'Selected success cases, not representative performance estimates. Key success means the complete key sequence matches; it does not imply all notes are correct. Note examples show the exact reference note and saved predictions at the same position; the original and trained note counts agree in these selected examples. Full file paths and positions are retained in the example manifest.')
        for j,(s,idx) in enumerate(examples[page*2:page*2+2]):
            y=1.65+j*2.55; old=original[s['image']]
            c.text(f'{page*2+j+1:02} / {short(s["image"])}',.82,y,10.8,.3,14,'muted',True)
            c.image(s['image'],.82,y+.31,11.65,1.08)
            if iskey:
                ref=' + '.join(describe(k) for k in s['reference_key_signatures'])
                crop=key_crop(s['image'],ASSETS/(Path(s['image']).stem+'_prefix.png'))
                c.image(crop,.85,y+1.45,1.65,.85)
                c.text('Reference = prediction',2.75,y+1.48,9.5,.32,17,'ink',True)
                c.text(ref,2.75,y+1.91,9.4,.36,18)
            else:
                r=s['reference'][idx];p=s['predicted'][idx];o=old['predicted'][idx]
                assert r==p and r.split()[2] in ['hb','h#']
                def friendly(n):
                    a=n.split(); dur=a[0].removeprefix('note_');return f'{a[1]} / {dur} / '+{'hb':'half-flat','h#':'half-sharp','b':'flat','#':'sharp','_':'natural'}.get(a[2],a[2])
                c.text(f'Note {idx+1} / reference = fine-tuned: {friendly(r)}',.85,y+1.49,11.5,.39,18,'ink',True)
                c.text('Original model: '+friendly(o),.85,y+1.98,11.5,.35,16,'muted')
            manifest['successful_examples'].append({'variable':name,'slide':len(prs.slides),'image':s['image'],'reference_note_position':idx+1 if idx is not None else None,'reference':s['reference'][idx] if idx is not None else s['reference_key_signatures'],'prediction':s['predicted'][idx] if idx is not None else s['predicted_key_signatures'],'whole_staff_complete_notes':s['complete'],'whole_staff_reference_notes':s['ref_notes']})
        c.text('Selected correct targets only; other notes on the same staff may still be wrong.',.82,6.93,11.7,.23,11,'muted');finish(c)

c=Canvas('Overall note results','A complete match requires correct pitch, duration and accidental',
 'These are complete-note recall and precision from saved evaluations. Training performance is measured on seen data. Validation selected the checkpoint; testing provides held-out comparison. Experiment 2 used a different test set, so its percentages must not be compared directly with experiment 3.')
rows=[]
for s in ['train','validation','test']:
    a,b=results[s]['original'],results[s]['trained'];rows.append([s.title(),percent(a['complete_note_recall']),percent(b['complete_note_recall']),percent(b['complete_note_precision'])])
table(c,['SET','ORIGINAL RECALL','TRAINED RECALL','TRAINED PRECISION'],rows,[2.4,3.1,3,3.3],step=.85,size=22)
c.text('Test recall: 82.70% → 91.81%',.85,5.85,11.5,.65,30,'ink',True)
c.text('Use test performance for headline claims; training results show fit to seen examples.',.85,6.62,11.5,.35,14,'muted');finish(c)

c=Canvas('Half-flat and half-sharp note results','Fine-tuned model / duration-sensitive alignment',
 'Recall is correct divided by reference notes. Precision is correct divided by predicted notes. A note must align by pitch and duration and have the correct accidental. The original model correctly recognized zero notes of either new accidental class. Class metric alignment can differ from global full-note matching when repeated sequences occur.')
rows=[]
for s in ['train','validation','test']:
    b=results[s]['trained']
    for t,label in [('hb','Half-flat'),('h#','Half-sharp')]:
        v=b[t];rows.append([s.title(),label,f"{v['correct']}/{v['reference_notes']}",percent(v['recall']),percent(v['precision'])])
table(c,['SET','CLASS','CORRECT / REF.','RECALL','PRECISION'],rows,[2.1,2.6,2.5,2.25,2.35],y=1.66,step=.61,size=18)
c.text('Recall: how many real targets we found. Precision: how many detections were right.',.8,6.77,11.8,.35,14,'muted');finish(c)

c=Canvas('Key-signature results','Exact match of the complete reference key-signature sequence',
 'Exact-match accuracy across staves is not note recall. A signature can be correct while individual notes are wrong. The original model had zero correct microtonal key signatures. All-key test accuracy, including ordinary keys, rose from 126/292 (43.15%) to 208/292 (71.23%). Microtonal-only test accuracy is 64/148 (43.24%).')
rows=[]
for s in ['train','validation','test']:
    k=results[s]['trained']['key_signatures'];f=k['half_flat_key'];h=k['half_sharp_key']
    rows.append([s.title(),f"{f['exact']}/{f['staffs']}",percent(f['accuracy']),f"{h['exact']}/{h['staffs']}",percent(h['accuracy'])])
table(c,['SET','HALF-FLAT CORRECT','ACCURACY','HALF-SHARP CORRECT','ACCURACY'],rows,[2,3,1.9,3,1.9],step=.85,size=20)
c.text('Combined microtonal test keys: 64 / 148 = 43.24%',.85,5.85,11.5,.6,28,'ink',True)
c.text('All 59 correct half-flat keys were B half-flat + E half-flat.',.85,6.58,11.5,.4,17,'ink',True);finish(c)

c=Canvas('A correct key is not a correct whole staff','Two separate evaluation targets',
 'For example, reference B half-flat plus E half-flat requires exactly those key alterations in the predicted signature. The key match does not certify note recognition or inherited pitches. Only affected B/E notes should have half-flat alterations; other pitches are unaffected unless modified elsewhere.')
point(c,1.85,'Key-signature accuracy','Did the model read the symbols at the beginning of the staff correctly?')
point(c,3.4,'Half-flat / half-sharp note recall','Did it correctly identify the affected notes, including their pitch and duration?')
c.text('B half-flat + E half-flat in the key does not make every note a half-flat.',.85,5.37,11.5,.85,24,'ink',True);finish(c)

c=Canvas('Half-sharps: high recall, lower precision','The model finds most targets, but also predicts extra half-sharps',
 'Test: 378 correct of 391 reference half-sharp notes, and 522 half-sharp predictions. Recall 96.68%, precision 72.41%. Therefore 144 predictions did not count as correct; they are not all visually ordinary sharps. Saved duration-and-pitch-aligned confusion pairs include 136 ordinary-sharp notes predicted as half-sharps. This suggests a bias toward the new class rather than uniformly reliable discrimination.')
c.text('96.68% recall',.85,1.95,5.7,.7,36,'ink',True);c.text('72.41% precision',6.9,1.95,5.5,.7,36,'ink',True)
c.line(.85,2.95,11.6,'ink',1.5)
point(c,3.25,'378 / 391 real half-sharps were found','But 144 of the 522 half-sharp predictions did not count as correct.')
point(c,4.9,'Ordinary sharps are a major source of confusion','136 aligned ordinary-sharp notes were predicted as half-sharps.');finish(c)

c=Canvas('Half-flats: many targets were missed','A weak result for notes as well as key signatures',
 'Test half-flat recall 318/546 = 58.24%, precision 318/380 = 83.68%. There are 228 reference half-flat notes without a correct duration-sensitive class match. Among aligned notes, 195 half-flats became ordinary flats and 31 became naturals. These confusion counts are observations, not proof that frozen image features alone caused the errors. Half-flat notes may inherit their alteration from an incorrectly read key.')
point(c,1.83,'Only 318 / 546 half-flat notes were correct','Recall 58.24%; precision 83.68%. Missing targets are the main weakness.')
point(c,3.38,'195 aligned half-flats became ordinary flats','Another 31 became naturals; the model often loses the microtonal alteration.')
point(c,4.93,'There may be more than one cause','Key errors, limited examples and frozen layers are possible contributors.');finish(c)

c=Canvas('Do wrong durations explain the missed notes?','Supplementary check / test predictions aligned by pitch alone',
 'The duration audit aligns notes by pitch only, using SequenceMatcher. It found one correctly recognized half-flat and one correctly recognized half-sharp whose duration was wrong. Repeated pitches can make this alignment ambiguous. This is supplementary evidence and does not replace the primary duration-sensitive metrics. The remaining losses are predominantly accidental errors, rather than simply correct accidentals with wrong durations.')
point(c,1.82,'One half-flat and one half-sharp had the right sign but wrong duration','Those notes do not count as complete correct notes in the main evaluation.')
point(c,3.38,'Duration errors do not explain most half-flat misses','The main observed confusion remains half-flat → ordinary flat.')
point(c,4.94,'Keep this as a supplementary check','Repeated pitches can make pitch-only alignment ambiguous.')
finish(c)

c=Canvas('Why did we freeze the encoder?','A cautious first experiment, not a proven best configuration',
 'The pretrained encoder already represents musical notation. Freezing it preserves its learned representation, reduces trainable parameters and compute, and limits the risk of overfitting with a relatively small dataset. Decoder attention was also frozen. Existing features might suffice for new output classes, which is why testing output-head adaptation first was reasonable. We could also have tested partial unfreezing from the start.')
point(c,1.82,'Preserve what the pretrained model already knows','Start by teaching the output layers to use the new accidental and key tokens.')
point(c,3.38,'Reduce the risk of memorizing a small training set','Fewer adjustable weights can reduce overfitting and make training faster.')
point(c,4.94,'Freezing was a starting choice','Partial unfreezing could have been tested earlier; freezing was not mandatory.');finish(c)

c=Canvas('Why try unfreezing some layers now?','Let the visual representation adapt to the new symbols',
 'This is a hypothesis to test, not a diagnosis established by the results. Fine distinctions between ordinary and microtonal symbols may need adaptation in late encoder layers or decoder attention, but training only output heads may be limiting. Encoder freezing cannot be declared the main cause without an ablation. Start with a few late encoder layers at a low learning rate and use validation for selection. More layers can be tested if justified.')
point(c,1.82,'Allow the model to adjust how it reads the image','This may help distinguish half-flats and half-sharps from ordinary signs.')
point(c,3.38,'Start with the last few encoder layers','Use a small learning rate; changing every layer risks overfitting and lost skills.')
point(c,4.94,'Check whether it actually improves validation','The results do not prove that the frozen encoder caused the errors.');finish(c)

c=Canvas('Why restart from the pretrained model?','Make the next experiment a fair comparison',
 'For a controlled comparison, start from the same original checkpoint 396, use the same split, preprocessing, head initialization, training budget and validation selection rule, and vary which layers train. Fine-tuning the experiment-3 model is a valid continuation experiment but confounds partial unfreezing with extra prior training. Longer training is not guaranteed to help. Repeated seeds would improve confidence; the current comparison is one run.')
point(c,1.82,'Same original starting point, different trainable layers','Keep the dataset and training conditions matched as closely as possible.')
point(c,3.38,'Continuing this checkpoint also adds extra training','Then improvement could come from extra training, unfreezing, or both.')
point(c,4.94,'More training does not guarantee better generalization','Select the best checkpoint using validation and stop when it stops improving.');finish(c)

c=Canvas('Reuse the dataset without misusing the test set','Training again is normal; testing does not update model weights',
 'Reusing the training split is not data leakage. Inference on the test set does not train the model. However, viewing test errors and repeatedly adapting the approach can indirectly overfit to the benchmark. The current test has already informed hypotheses, so reuse it only as an explicitly exploratory comparison. Tune on validation and reserve a genuinely untouched, source-separated test collection for final claims. Do not create a fresh test by moving previously trained images out of training.')
point(c,1.82,'Train again on the same training split','Keep validation and test examples out of weight updates.')
point(c,3.38,'Use validation to choose the next settings','We have already seen this test; repeated test-driven changes reduce independence.')
point(c,4.94,'Use untouched source material for final confirmation','The existing test can still support a clearly labeled comparison.');finish(c)

c=Canvas('What the next experiment should establish','A targeted comparison with clear limits',
 'No additional training was started for this presentation. Proposed next experiment: original checkpoint, same prepared split, matched training conditions, unfreeze late encoder layers and keep a frozen baseline. Track validation complete-note metrics, accidental precision/recall and key exact matches. Separately explore richer training examples, especially ordinary-vs-microtonal hard negatives and half-sharp keys. Generated labels need review, half-sharp keys are synthetic, and four of nine half-flat types appear in test. Supplemental pitch-only audit found one correctly identified note of each class with wrong duration; repeated-pitch alignment is ambiguous. See saved audit files.')
point(c,1.82,'Measure both missed targets and false detections','Improve half-flat recall without increasing false half-sharp predictions.')
point(c,3.38,'Measure key signatures separately','Only 17 test images contain half-sharp keys; examples are synthetic.')
point(c,4.94,'Confirm with broader, independently checked music','Generated labels and unverified composition boundaries limit generalization.');finish(c)

c=Canvas('Saved evidence','Experiment 3 / reproducible sources',
 'The editable deck was built from repository data by presentation/build_experiment3_ppt.py. Example manifest stores actual source paths and selected note positions. The PDF is a layout preview generated by Pillow, not a PowerPoint or LibreOffice rendering. Saved predictions are unchanged.')
for y,title,path in [(1.83,'Results and metrics','exp 3/results_summary.json'),(2.87,'Full held-out predictions','exp 3/final_test/original_model.json + trained_model.json'),(3.91,'Additional error checks','exp 3/final_test/key_signature_audit.json + duration_audit.json'),(4.95,'Dataset and presentation notes','staff_dataset_arabic_large_2/summary.json / presentation/Dataset_Notes_For_Later.md')]:
    c.text(title,.85,y,11.6,.36,21,'ink',True);c.text(path,.85,y+.48,11.6,.4,14,'muted')
finish(c)

assert len(manifest['successful_examples'])==16
assert Counter(s['variable'] for s in manifest['successful_examples'])=={k:4 for k in selected}
(ASSETS/'example_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
ppt=OUT/'Arabic_OMR_Experiment_3.pptx'; pdf=OUT/'Arabic_OMR_Experiment_3_Preview.pdf'
prs.save(ppt)
images=[Image.open(p).convert('RGB') for p in previews]
images[0].save(pdf,save_all=True,append_images=images[1:],resolution=SCALE)
for im in images:im.close()
print(f'{len(prs.slides)} slides: {ppt}\nPDF layout preview: {pdf}\nExamples: {ASSETS / "example_manifest.json"}')
