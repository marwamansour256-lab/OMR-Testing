"""Build a visual progress-report deck from the repository's saved evidence.

Run from the repository root with python-pptx and Pillow installed.
Slide PNGs and the PDF are layout previews; the PPTX has editable text and charts.
"""
from pathlib import Path
import json, math, textwrap, csv, hashlib
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'presentation'
ASSETS = OUT / 'assets'
PREVIEW = OUT / 'preview'
for p in (OUT, ASSETS, PREVIEW): p.mkdir(exist_ok=True)
BG='#F6F5EF'; NAVY='#132C3B'; TEAL='#087F8C'; GRAY='#657580'; LIGHT='#E3E8E8'; ORANGE='#BF5633'; WHITE='#FFFFFF'
SCALE=120
prs=Presentation(); prs.slide_width=Inches(13.333333); prs.slide_height=Inches(7.5)
prs.core_properties.title='Arabic OMR — Work in Progress'
prs.core_properties.author='Marwa Mansour'
prs.core_properties.subject='Dataset preparation, microtonal adaptation, and saved experimental results'
slides=[]; notes=[]; bounds=[]

def rgb(c): return RGBColor.from_string(c.strip('#'))
def px(x): return int(round(x*SCALE))
def font(size,bold=False):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',round(size*SCALE/72))
def load(p): return json.loads((ROOT/p).read_text())
def summary(p): return load(p)['summary']
def pc(x): return f'{100*x:.2f}%'

class Canvas:
    def __init__(self,title,section,source,note):
        self.s=prs.slides.add_slide(prs.slide_layouts[6]); self.n=len(prs.slides)
        self.im=Image.new('RGB',(1600,900),BG); self.d=ImageDraw.Draw(self.im)
        self.s.background.fill.solid(); self.s.background.fill.fore_color.rgb=rgb(BG)
        self.rect(.48,.40,.08,.25,TEAL)
        self.text(section.upper(),.72,.38,11.8,.3,11,TEAL,True)
        self.text(title,.7,.91,12,1,29,NAVY,True)
        self.rect(.7,7.04,11.94,.009,LIGHT)
        self.text(source,.7,7.12,11.1,.2,7.7,GRAY)
        self.text(f'{self.n:02d} / 10',11.95,7.11,.75,.23,9,GRAY)
        self.s.notes_slide.notes_text_frame.text=note+'\n\nEvidence: '+source
        notes.append((self.n,title,note,source))
    def rect(self,x,y,w,h,color,outline=None):
        sh=self.s.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
        sh.fill.solid();sh.fill.fore_color.rgb=rgb(color)
        sh.line.fill.background() if not outline else None
        if outline:sh.line.color.rgb=rgb(outline)
        self.d.rectangle((px(x),px(y),px(x+w),px(y+h)),fill=color,outline=outline)
        return sh
    def text(self,t,x,y,w,h,size=18,color=NAVY,bold=False):
        f=font(size,bold); lines=[]
        for para in str(t).split('\n'):
            line=''
            for word in para.split():
                candidate=(line+' '+word).strip()
                if self.d.textlength(candidate,font=f)>px(w) and line:
                    lines.append(line);line=word
                else:line=candidate
            lines.append(line)
        lineheight=size/72*1.18
        if len(lines)*lineheight>h+.09: bounds.append((self.n,t,len(lines)*lineheight,h))
        box=self.s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
        tf=box.text_frame;tf.clear();tf.margin_left=0;tf.margin_right=0;tf.margin_top=0;tf.margin_bottom=0;tf.word_wrap=False
        for i,line in enumerate(lines):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line
            p.font.name='DejaVu Sans';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=rgb(color)
            p.line_spacing=Pt(size*1.18);p.space_after=Pt(0);p.space_before=Pt(0)
            self.d.text((px(x),px(y+i*lineheight)),line,font=f,fill=color,anchor='lt')
        return box
    def pic(self,path,x,y,w,h):
        path=Path(path);im=Image.open(path).convert('RGB')
        # Embed only the resolution needed on the slide, especially for large scans.
        limit=(max(1,px(w)*2),max(1,px(h)*2))
        if im.width>limit[0] or im.height>limit[1]:
            im.thumbnail(limit,Image.Resampling.LANCZOS)
            optimized=ASSETS/('embedded_'+hashlib.sha1((str(path)+str(limit)).encode()).hexdigest()[:12]+'.png')
            im.save(optimized,optimize=True);path=optimized
        ratio=min(w/im.width,h/im.height); iw=im.width*ratio; ih=im.height*ratio
        xx=x+(w-iw)/2;yy=y+(h-ih)/2
        self.s.shapes.add_picture(str(path),Inches(xx),Inches(yy),width=Inches(iw),height=Inches(ih))
        self.im.paste(im.resize((px(iw),px(ih)),Image.Resampling.LANCZOS),(px(xx),px(yy)))
    def arrow(self,x,y,w=.35): self.text('→',x,y,w,.5,25,TEAL,True)
    def card(self,x,y,w,h): self.rect(x,y,w,h,WHITE)
    def stat(self,value,label,x,y,w=3,color=TEAL):
        self.text(value,x,y,w,.77,39,color,True);self.text(label,x,y+.85,w,.7,15,GRAY)
    def finish(self):
        self.im.save(PREVIEW/f'{self.n:02d}.png');slides.append(self.im)

def crop(source,name,box):
    im=Image.open(source).convert('RGB'); im=im.crop(tuple(int(b) for b in box));p=ASSETS/name;im.save(p);return p

def groupbars(c,groups,x,y,w,h):
    """Two editable bars per group; percentage scale always begins at zero."""
    labelw=1.45; plotw=w-labelw-.8
    for v in [0,25,50,75,100]:
        xx=x+labelw+plotw*v/100;c.rect(xx,y,.008,h-.35,LIGHT)
        c.text(str(v),xx-.10,y+h-.2,.5,.22,9,GRAY)
    rowh=(h-.6)/len(groups)
    for i,(label,a,b) in enumerate(groups):
        yy=y+.2+i*rowh;c.text(label,x,yy+.13,labelw-.05,.75,16,NAVY,True)
        for k,(val,col) in enumerate([(a,GRAY),(b,TEAL)]):
            by=yy+k*.35;c.rect(x+labelw,by,plotw*val/100,.24,col)
            c.text(f'{val:.2f}%',x+labelw+plotw*val/100+.07,by-.01,.9,.3,12,col,True)
    c.rect(x+labelw,y-.45,.14,.14,GRAY);c.text('Original',x+labelw+.23,y-.50,1.5,.3,12,GRAY)
    c.rect(x+labelw+1.9,y-.45,.14,.14,TEAL);c.text('Fine-tuned',x+labelw+2.13,y-.50,2,.3,12,TEAL)

train=summary('experiments/02_train/after_train.json'); val=summary('experiments/02_train/after_validation.json')
base_train=summary('experiments/baseline/train.json');base_val=summary('experiments/baseline/validation.json')
test=summary('experiments/final_test/trained_model.json');base_test=summary('experiments/final_test/original_model.json')
tiny0=summary('experiments/01_tiny_check/before.json');tiny1=summary('experiments/01_tiny_check/after.json')
scan=next((ROOT/'pages').glob('*00023_L.png'))
staff=ROOT/'staff_dataset/train/00023_L_s05.png'
errstaff=ROOT/'staff_dataset/test/00017_R_s10.png'
score=next((ROOT/'dataset_arabic/scores').glob('*00023_L*'))

# 1 — A visual opening, without an agenda slide.
c=Canvas('Teaching OMR to read Arabic accidentals','Progress report · Marwa Mansour · 10 November 2026',
 'Evidence: local OMR-Testing repository; saved experiments, dataset manifests, and score images.',
 'Today I will show the work from scanned Arabic scores through dataset creation and the first fine-tuning experiment. My focus is on half-flat and half-sharp accidentals. I have built a full-page synthetic dataset and a smaller single-staff pilot. The model can learn the new classes on training examples, and validation improves, but the held-out test result is mixed. This is a progress report, not a claim that the recognition problem is solved. The figures throughout are from saved runs, not experiments rerun for this presentation. About 35 seconds.')
c.text('From scanned scores to a first microtonal recognition pilot.',.75,1.9,10.8,.6,22,GRAY)
c.card(.7,2.8,11.95,2.15);c.pic(staff,.9,2.95,11.55,1.8)
c.stat('164','rendered source scores',.8,5.35,3.7)
c.stat('44','staff examples in pilot',5,5.35,3.5)
c.stat('Mixed','held-out test result',9,5.35,3.3,ORANGE);c.finish()

# 2 — Pipeline with real project images.
c=Canvas('What I built: a path from scan to experiment','01 · Workflow',
 'Sources: split_pages.py; run_homr.py; restore_arabic_accidentals.py; dataset_builder.py; staff_dataset.py; staff_tokens.py.',
 'The input is the scanned book The Collection of Classical Music in the Arab World. I split the scanned spreads and run homr to obtain an initial MusicXML transcription. I then restore missing half-flats using symbol shapes and page geometry. There are two outputs: a large rendered and augmented page dataset, and a small single-staff dataset used in the learning pilot. MusicXML from homr is a pseudo-label relative to the original scan. Re-rendering makes image-label pairs for the synthetic experiment, but does not prove that the original music was transcribed correctly. About 50 seconds.')
for x in [.7,4.85,9]:c.card(x,2.05,3.65,3.55)
c.pic(scan,.85,2.2,3.35,2.8);c.text('1  Scanned book page',.95,5.13,3.1,.35,16,NAVY,True)
c.text('<pitch>\n  <step>B</step>\n  <alter>-0.44</alter>\n</pitch>\n<accidental>\n  slash-flat\n</accidental>',5.05,2.5,3.25,2.35,16,TEAL)
c.text('2  Restored MusicXML',5.05,5.13,3.3,.35,16,NAVY,True)
c.pic(staff,9.18,2.5,3.3,1.1);c.text('note_16 B4 hb',9.35,4.03,3,.45,19,TEAL,True)
c.text('3  Image + token pairs',9.2,5.13,3.25,.35,16,NAVY,True)
c.arrow(4.43,3.55);c.arrow(8.57,3.55)
c.rect(.7,5.95,11.95,.65,NAVY);c.text('Two outputs: full-page robustness dataset  +  single-staff learning pilot',.98,6.10,11.35,.4,18,WHITE,True);c.finish()

# 3 — Microtones visibly illustrated, separate from model training.
c=Canvas('Recovering the half-flats in the source labels','02 · Arabic accidental restoration',
 'Sources: restore_arabic_accidentals.py; input_xml_arabic/report.csv. Counts are automated pipeline outputs.',
 'The original homr accidental vocabulary did not represent half-flats and half-sharps. For the source-label restoration step, I used visually reviewed shape prototypes with the detected staves and note positions. Corrections propagate through the key signature or through the rest of a measure as appropriate. Across 172 processed pages, the report records 556 detected half-flat signs and 2,256 note alterations. One sign can affect many notes, so these are different counts. Thirteen pages have staff-count mismatch flags. These are automated corrections that still need expert review. The -0.44 value is this project’s MuseScore slash-flat encoding, not a universal tuning claim. About 55 seconds.')
c.card(.7,2.0,11.95,1.65);c.pic(staff,.9,2.12,11.5,1.38)
c.text('The target: preserve the accidental, not just the note position.',.8,3.95,11.5,.55,22,NAVY,True)
c.card(.7,4.72,5.75,1.2);c.text('Ordinary flat   b',.95,4.95,5.2,.5,25,GRAY,True)
c.card(6.9,4.72,5.75,1.2);c.text('Half-flat   hb',7.15,4.95,5.2,.5,25,TEAL,True)
c.pic(crop(staff,'ordinary_flat_detail.png',(848,98,935,195)),5.03,4.84,1.05,.92)
c.pic(crop(staff,'half_flat_detail.png',(449,112,535,205)),11.18,4.84,1.05,.92)
c.text('172 pages processed',.85,6.28,3.9,.4,18,TEAL,True)
c.text('556 signs detected',5.0,6.28,3.8,.4,18,TEAL,True)
c.text('2,256 note alterations',9.05,6.28,3.6,.4,18,TEAL,True);c.finish()

# 4 — Six actual, aligned crops from the generated dataset.
c=Canvas('One score, many controlled image conditions','03 · Full-page synthetic dataset',
 'Sources: dataset_arabic/summary.json; manifest.jsonl; last_run.json; images from score 00023_L (page 1).',
 'This is the larger dataset-generation branch, separate from the 44-staff fine-tuning pilot. Here I show the same region of one rendered score under six saved conditions. There are 164 unique source scores, 297 clean pages, and 6,831 images in total. The manifest records eleven distortion families at mild and moderate strengths, plus the clean version. The labels stay fixed while the image changes. Variants of a score are correlated, not independent pieces, and must remain in the same split. Eight inputs failed rendering. The current fine-tuning results are on clean staff images; I have not demonstrated robustness across these distortions. About 55 seconds.')
conditions=[('clean','Clean'),('noise_moderate','Noise'),('blur_moderate','Blur'),('shadow_moderate','Shadow'),('ink_bleed_moderate','Ink bleed'),('book_scan_moderate','Combined scan effects')]
for i,(cond,label) in enumerate(conditions):
    p=score/'images'/cond/'page_001.png'; im=Image.open(p)
    # A fixed full-width band ensures comparisons use the same score region.
    band=crop(p,f'condition_{cond}.png',(700,700,2200,930))
    x=.7+(i%2)*6.15;y=2.03+(i//2)*1.28
    c.card(x,y,5.8,1.14);c.text(label,x+.15,y+.07,5.4,.3,13,TEAL,True);c.pic(band,x+.13,y+.39,5.54,.64)
c.text('164 scores',.85,6.22,3.5,.5,24,TEAL,True);c.text('297 clean pages',4.7,6.22,4.3,.5,24,TEAL,True);c.text('6,831 total images',9.0,6.22,3.6,.5,24,TEAL,True);c.finish()

# 5 — Split proportions and narrow training scope.
c=Canvas('The learning pilot uses 44 clean staff images','04 · Pilot dataset + model adaptation',
 'Sources: staff_dataset/staffs.csv; splits.json; experiments/02_train/run/settings.json; checkpoints/checkpoint-210/trainer_state.json.',
 'For the first learning experiment I prepared 44 clean, rendered single-staff examples: 26 training, eight validation, and ten test images. They come from 23, three, and four source book pages respectively. Splitting happens by source page before cropping, and pages next to validation or test pages are excluded from training. This reduces leakage but is not a verified split by musical composition. Half-sharps were synthetically inserted; staves with half-flat key signatures were excluded. I added hb and h# to the accidental vocabulary and trained only the accidental embedding and output head. The rest of the model was frozen. Settings were learning rate 0.001, batch size four, and at most 60 epochs; early stopping ended at epoch 30 and the selected checkpoint was epoch 20. About 65 seconds.')
x=.8;y=2.1;total=11.8
for label,n,col in [('TRAIN',26,TEAL),('VALIDATION',8,'#D4A343'),('TEST',10,NAVY)]:
    w=total*n/44;c.rect(x,y,w,.62,col);c.text(f'{label}  {n}',x+.12,y+.19,w-.2,.3,14,WHITE,True);x+=w
for i,(folder,name) in enumerate([('train','00023_L_s05'),('validation','00047_R_s04'),('test','00017_R_s10')]):
    yy=3.03+i*.72;c.text(folder.upper(),.8,yy+.15,1.7,.3,12,GRAY,True);c.pic(ROOT/f'staff_dataset/{folder}/{name}.png',2.4,yy,10.1,.6)
c.rect(.8,5.65,7.4,.75,LIGHT);c.text('Encoder + decoder backbone: frozen',1.04,5.88,7,.35,18,NAVY,True)
c.arrow(8.4,5.85)
c.rect(8.96,5.65,3.58,.75,TEAL);c.text('Accidental head: trained',9.13,5.9,3.3,.35,15,WHITE,True)
c.text('Page-based split  ·  synthetic half-sharps  ·  no distorted images in this pilot',.85,6.6,11.8,.3,12,GRAY);c.finish()

# 6 — Learning sanity check, visibly marked as training data.
c=Canvas('First check: can the new symbols be learned?','05 · Five-example sanity check',
 'Sources: experiments/01_tiny_check/before.json and after.json; staff_dataset/tiny_check.txt. Same training examples before/after.',
 'I first trained on just five staff examples and evaluated on those same examples. Complete-note recall rose from 88.52 percent to 98.36 percent. The model recovered all eight reference half-flat notes and all three half-sharp notes in this tiny set. Half-flat precision was eight out of nine, because one extra prediction remained. This is a learning and implementation sanity check: it tells us the new classes can be represented and fitted. It is not evidence of generalization. A complete-note match here requires duration, pitch and accidental to match. About 45 seconds.')
c.card(.7,2.05,11.95,1.55);c.pic(staff,.9,2.15,11.5,1.3)
c.stat(pc(tiny0['complete_note_recall']),'before training',.95,3.98,4.8,GRAY)
c.arrow(5.65,4.25,.6)
c.stat(pc(tiny1['complete_note_recall']),'after training',7.1,3.98,4.8,TEAL)
c.text('Complete-note recall on the same 5 training examples',.95,5.65,11.2,.45,19,NAVY,True)
c.rect(.8,6.32,11.75,.47,'#F2E2D7');c.text('Learning check only — not an unseen-data result',1.0,6.42,11.3,.3,14,ORANGE,True);c.finish()

# 7 — Validation improvement without conflating with generalization.
c=Canvas('Validation improves after the pilot fine-tuning','06 · Training + validation results',
 'Sources: experiments/baseline/{train,validation}.json; experiments/02_train/after_{train,validation}.json. Metric: complete-note recall.',
 'On the full pilot, training complete-note recall increased from 93.34 to 98.87 percent, while validation increased from 91.44 to 94.65 percent. That validation gain is 3.21 percentage points, or six additional complete-note matches out of 187 reference notes. On validation, half-flat recall is two out of five, and half-sharp recall is two out of three. Those are small denominators. Training performance is much stronger than performance on unseen pages, which motivates a separate test evaluation. These are complete-note recall scores on rendered staffs, not full-page scan accuracy or exact-piece accuracy. About 55 seconds.')
c.text('Complete-note recall (%)',.85,1.92,10,.4,16,GRAY)
groupbars(c,[('Train',base_train['complete_note_recall']*100,train['complete_note_recall']*100),('Validation',base_val['complete_note_recall']*100,val['complete_note_recall']*100)],.85,2.93,10.95,2.65)
c.rect(.8,6.02,11.75,.64,TEAL);c.text('+3.21 percentage points on validation',1.05,6.16,11.1,.42,23,WHITE,True);c.finish()

# 8 — Honest test report with numerators.
c=Canvas('The test result is mixed','07 · Held-out pages · 10 staff images',
 'Sources: experiments/final_test/original_model.{json,csv}; trained_model.{json,csv}. 248 reference notes, four source pages.',
 'The held-out test set has ten staff images from four source pages and 248 reference notes. Complete-note recall falls from 91.13 to 90.32 percent: 226 correct notes before versus 224 after. The fine-tuned model finds three of eight half-flat notes, but makes nine half-flat predictions overall, so precision is 33.33 percent. It correctly recognizes none of the four half-sharp notes; there is also one false half-sharp prediction. The original model emitted neither new accidental class. The useful finding is partial transfer of half-flats, but no overall test improvement and no demonstrated half-sharp transfer. Larger, reviewed test data are needed before drawing broad conclusions. About 65 seconds.')
groupbars(c,[('Test',base_test['complete_note_recall']*100,test['complete_note_recall']*100)],.85,2.6,11,1.6)
c.card(.8,4.47,5.7,1.48);c.stat('3 / 8','half-flat notes recovered',1.02,4.62,5.2,TEAL)
c.card(6.83,4.47,5.7,1.48);c.stat('0 / 4','half-sharp notes recovered',7.05,4.62,5.2,ORANGE)
c.text('Half-flat precision: 3 / 9 = 33.33%',.95,6.30,11.5,.45,21,ORANGE,True);c.finish()

# 9 — Real token error example, no fabricated predictions.
c=Canvas('A concrete failure: flats become half-flats','08 · Inspecting a saved test prediction',
 'Sources: staff_dataset/test/00017_R_s10.png; experiments/final_test/{original_model,trained_model}.json. Exact token excerpts.',
 'This is test staff 00017_R_s10. The fine-tuned model correctly identifies its two reference half-flat notes, but also turns six ordinary flat notes into half-flats. The excerpt shows the first predicted note: the reference is a sixteenth-note C5 with an ordinary flat, while the prediction changes the accidental to hb. On this staff, complete-note matches drop from 25 of 27 to 21 of 27. The overall improvement in detecting a rare class therefore comes with false positives on a related common class. I interpret this as a class-confusion and generalization problem, rather than treating recall alone as success. About 60 seconds.')
c.card(.7,2.0,11.95,1.95);c.pic(errstaff,.9,2.13,11.5,1.65)
c.text('First note in this staff',.85,4.25,11,.35,15,GRAY)
c.text('Reference',.85,4.86,2.0,.4,18,NAVY,True);c.text('note_16  C5  b',3.05,4.77,6,.55,28,NAVY,True)
c.text('Prediction',.85,5.65,2.0,.4,18,ORANGE,True);c.text('note_16  C5  hb',3.05,5.57,6,.55,28,ORANGE,True)
c.rect(9.3,4.47,3.2,1.7,'#F2E2D7');c.text('+6',9.55,4.6,2.7,.7,36,ORANGE,True);c.text('false half-flat notes',9.55,5.44,2.65,.5,14,ORANGE,True)
c.text('Same staff: 25 / 27 → 21 / 27 complete-note matches',.85,6.5,11.8,.35,16,GRAY);c.finish()

# 10 — Discussion support, not a dense conclusion.
c=Canvas('What is ready — and what I will improve next','09 · Progress + discussion',
 'Sources: repository scripts and saved outputs shown on slides 2–9. Next steps are proposals, not completed experiments.',
 'The completed work is a reproducible dataset-generation pipeline, a half-flat restoration approach, a 44-staff pilot, and an initial fine-tuning comparison with saved predictions. The main finding is that the new classes can be learned, but the current model does not yet improve the held-out test score. My next priorities are expert review of source labels, more diverse and balanced accidental examples, and a retraining comparison that monitors precision as well as recall. I also want verified piece-level splits, a fresh held-out set for the next iteration, and later real-scan and distortion evaluation. The modified homr checkout and training weights remain local, so packaging those code changes is still needed for full reproducibility. I would like to discuss the annotation priority with you. About 55 seconds.')
for i,(n,label,sub) in enumerate([('01','Pipeline built','Scans → labels → images'),('02','New tokens learned','Strong fit on seen examples'),('03','Test gap identified','False positives remain')]):
    x=.8+i*4.05;c.card(x,2.12,3.75,2.1);c.text(n,x+.2,2.30,3.2,.7,35,TEAL,True)
    c.text(label,x+.2,3.12,3.35,.4,19,NAVY,True);c.text(sub,x+.2,3.69,3.35,.4,13,GRAY)
c.text('NEXT',.85,4.8,1.4,.4,14,TEAL,True)
c.text('Review labels',.85,5.4,3.35,.65,25,NAVY,True);c.arrow(4.15,5.48)
c.text('Expand examples',4.8,5.4,3.75,.65,25,NAVY,True);c.arrow(8.55,5.48)
c.text('Retrain + retest',9.1,5.4,3.5,.65,25,NAVY,True)
c.text('Discussion: which accidental cases should I annotate first?',.85,6.43,11.7,.4,19,TEAL,True);c.finish()

if bounds: raise RuntimeError(f'Text exceeds reserved height: {bounds}')
assert len(prs.slides)==10
assert sum(s['ref_notes'] for s in load('experiments/final_test/trained_model.json')['staffs'])==248
prs.save(OUT/'Arabic_OMR_Progress_Report.pptx')
slides[0].save(OUT/'Arabic_OMR_Progress_Report.pdf',save_all=True,append_images=slides[1:],resolution=120)
sheet=Image.new('RGB',(1200,math.ceil(len(slides)/2)*338),'#DDE3E4')
for i,im in enumerate(slides):sheet.paste(im.resize((592,333)),((i%2)*600,(i//2)*338))
sheet.save(OUT/'Slide_Overview.jpg',quality=90)
md=['# Arabic OMR progress report — speaker notes','', '10 slides · approximately 9 minutes. Slides use saved results; no model reruns were performed.','']
for n,title,note,source in notes:md += [f'## {n}. {title}','',note,'',f'Evidence: {source}','']
md += ['## Extra details for questions','',
 '- Full dataset: 164 source scores, 297 clean pages, 6,831 total images. 11 distortion families × 2 strengths + clean = 23 condition groups per score. Eight renderer failures are listed in last_run.json.',
 '- Restoration: 172 rows, 556 detected half-flat signs, 80 of 91 inline signs matched, 571 key-half-flat staff assignments, 2,256 note changes, 13 staff-count mismatch flags. Automated counts do not establish correctness.',
 '- Split: 26/8/10 staff images from 23/3/4 actual source pages. Page separation and neighbour exclusion reduce leakage; distinct compositions have not been independently verified.',
 '- Fine-tuning: accidental embedding + accidental output head only. Learning rate 0.001; batch 4; maximum 60 epochs; patience 10; stopped epoch 30; selected checkpoint at epoch 20.',
 '- Complete-note recall is the number of exact aligned (duration, pitch, accidental) note matches divided by reference notes. Precision uses predicted notes as denominator. The scorer uses SequenceMatcher; these metrics are not page accuracy, piece accuracy, or independent expert transcription scores.',
 '- Accidental scoring uses sounding accidentals, including inheritance within measures; it does not count only visible glyphs.',
 '- On the tiny learning check, half-flat precision is 8/9 (88.89%); half-sharp precision is 3/3. Full training half-flat recall is 21/21; half-sharp recall is 11/13. Validation recall is 2/5 and 2/3. Test recall is 3/8 and 0/4.',
 '- Source labels originate from homr and automated restoration. Synthetic render-label consistency is not independent ground truth for the original scans. Half-sharps are synthetic, and half-flat key-signature staves are outside the pilot.',
 '- The GitHub repository currently excludes homr_source, including local modifications to vocabulary, parsing, XML generation, model loading, and training. Archive or export these modifications before claiming full reproducibility.',
 '- These slides summarize existing saved evidence. The full-page distortion dataset has not been shown to improve robustness by this pilot.', '',
 'Repository: https://github.com/marwamansour256-lab/OMR-Testing', '']
(OUT/'Speaker_Notes.md').write_text('\n'.join(md))
(OUT/'README.md').write_text('''# Visual progress presentation

- `Arabic_OMR_Progress_Report.pptx`: 10 slides with editable text, diagrams, bars, and embedded speaker notes.
- `Arabic_OMR_Progress_Report.pdf`: static layout preview for quick viewing.
- `Slide_Overview.jpg`: overview of all slides.
- `Speaker_Notes.md`: short narration and additional facts for questions.
- `build_presentation.py`: generator using the repository’s actual saved results and images.

The deck is designed for approximately 8–10 minutes with minimal on-slide text.
To regenerate, run `python presentation/build_presentation.py` from the repository root in an environment with python-pptx and Pillow. The local full dataset and scan images are needed to rebuild the image crops. The delivered PPTX/PDF embed those images and can be opened independently.

The PDF and slide PNGs mirror the generator layout; they are not a Microsoft PowerPoint rendering. Results were read from saved files, not rerun. This presentation is saved locally and has not been pushed to GitHub.
''')
print('Created 10 slides, PPTX, PDF, speaker notes, and overview.')
