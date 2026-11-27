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
PREVIEW = Path('/tmp/omr_large_presentation_preview')
PREVIEW.mkdir(exist_ok=True)
W, H, SCALE = 13.333333, 7.5, 144
COLORS = {'ink':'17293B', 'muted':'586B7A', 'teal':'15796D', 'light':'D9E3E3', 'red':'A34C45', 'white':'FFFFFF'}
FONT = '/usr/share/fonts/truetype/lato/Lato-Regular.ttf'
BOLD = '/usr/share/fonts/truetype/lato/Lato-Bold.ttf'
prs = Presentation(); prs.slide_width = Inches(W); prs.slide_height = Inches(H)
before = json.loads((ROOT / 'experiment 2/final_test/original_model.json').read_text())
after = json.loads((ROOT / 'experiment 2/final_test/trained_model.json').read_text())
split = json.loads((ROOT / 'staff_dataset_arabic_large/split_summary.json').read_text())
assert len(before['staffs']) == len(after['staffs']) == 146
assert split['splits']['train']['half_flat_notes'] == 1213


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


c=Canvas('From full pages to single staves','Larger Arabic OMR fine-tuning experiment',
 'The larger clean dataset has 164 source scores and 302 rendered page images. We use individual staves because the pretrained HOMR recognition transformer takes a single staff as its input. Each staff is rendered with a corresponding MusicXML label. These are synthetic rendered data, not human-verified ground truth.')
c.text('302',.82,2.05,2.2,.75,45,'teal',True);c.text('clean page images',.84,2.87,3.0,.45,18)
c.text('164 source scores',.84,3.35,3.0,.38,15,'muted')
c.line(.84,4.05,3.1)
c.text('Why single staves?',.84,4.34,3.7,.4,20,'ink',True)
c.text('The recognition model expects',.84,4.88,4.3,.36,17,'muted')
c.text('one staff image at a time.',.84,5.27,4.2,.36,17,'muted')
page=ROOT/'dataset_arabic/half_sharp_rendered/scores/the-collection-of-classical-music-in-the-arab-world-00014_L__d970eea4b802/images/clean/page_001.png'
staff=next((ROOT/'staff_dataset_arabic_large/test').glob('*00014_L*system_007.png'))
c.image(page,5.45,1.7,2.8,4.6);c.text('Full page',5.7,6.42,2.3,.3,13,'muted',align='center')
c.image(staff,8.7,2.55,3.65,1.55);c.text('Single staff',9.2,4.2,2.6,.3,13,'muted',align='center');finish(c)

c=Canvas('Which staves were kept?','Key-signature exclusions are counted per staff system, not per page',
 'The current model output vocabulary cannot represent a half-flat in a key signature. Therefore 496 systems with those signatures were excluded. The remaining exclusions comprise 49 multi-staff systems and 26 token or parsing issues. Half-flats and synthetic half-sharps next to individual notes remain in the usable dataset. Composition boundaries are not verified.')
c.text('1,943',.85,2.05,2.4,.65,38,'ink',True);c.text('staff systems prepared',.86,2.79,3.6,.36,17,'muted')
c.text('1,372',5.08,2.05,2.4,.65,38,'teal',True);c.text('passed the current checks',5.08,2.79,3.8,.36,17,'muted')
c.line(.86,3.55,11.0)
c.text('496 excluded',.86,3.91,3.4,.4,20,'ink',True)
c.text('Half-flat key signatures',.86,4.37,5.0,.36,17)
c.text('The model cannot represent them yet.',.86,4.77,5.4,.34,15,'muted')
c.text('75 other exclusions',6.84,3.91,4.2,.4,20,'ink',True)
c.text('49 multi-staff systems; 26 label issues',6.84,4.37,5.2,.36,17)
c.text('Half-flats beside notes remain included.',.86,6.25,9.5,.35,15,'teal',True);finish(c)

c=Canvas('Dataset split','Clean single-staff examples • counts are notes, not printed signs',
 'Split into source-page blocks before selecting the final training variants. Staves from the same page are kept together, and training pages adjacent to validation or test pages are buffered out. The composition boundaries have not been verified; this reduces but cannot rule out overlap. 19 staff examples are held out as a buffer. Training set lists 1070, but homr filtered one due to a ledger-line limit so 1069 were actually used.')
xs=[.85,4.18,7.02,10.0]; widths=[3.0,2.4,2.5,2.3]
row(c,1.95,['SET','STAFF IMAGES','HALF-FLATS','HALF-SHARPS'],xs,widths,True,'muted'); c.line(.85,2.46,11.65)
for y,vals in [(2.74,['Training','1,070','1,213','1,219']),(3.43,['Validation','137','24','157']),(4.12,['Test','146','15','100'])]:
 row(c,y,vals,xs,widths);c.line(.85,y+.51,11.65)
row(c,4.89,['Total','1,353','1,252','1,476'],xs,widths,True,'teal')
c.text('19 additional staff examples were set aside as a page buffer.',.85,6.12,11.2,.35,15,'muted')
c.text('Training loader used 1,069: one staff exceeded its ledger-line limit.',.85,6.54,11.2,.32,14,'muted');finish(c)

c=Canvas('Why this split and balance?','Keep held-out examples unchanged',
 'We split into 12-page blocks to keep nearby source pages together, because music may continue across adjacent pages. Training pages adjacent to validation or test are excluded. Then we added 1075 synthetic half-flat notes only in training. Validation and test retained their original labels and images. Half-sharps were synthetically inserted in the full-page scores. The test set has only 15 half-flat notes, making class-specific estimates uncertain.')
c.text('01',.86,1.98,.7,.48,25,'teal',True);c.text('Split by nearby source pages',1.68,1.99,9.8,.4,21,'ink',True)
c.text('Reduce overlap between training and held-out music.',1.68,2.45,10.1,.34,17,'muted')
c.line(1.68,3.08,10.55)
c.text('02',.86,3.38,.7,.48,25,'teal',True);c.text('Add half-flats only to training',1.68,3.39,9.8,.4,21,'ink',True)
c.text('1,075 synthetic half-flat notes added to improve balance.',1.68,3.86,10.3,.34,17,'muted')
c.line(1.68,4.48,10.55)
c.text('03',.86,4.79,.7,.48,25,'teal',True);c.text('Keep validation and test unchanged',1.68,4.80,10,.4,21,'ink',True)
c.text('Test the model on held-out examples.',1.68,5.27,10,.34,17,'muted')
c.text('Half-sharps were added synthetically before rendering.',1.68,6.25,10,.35,15,'muted');finish(c)

s0=before['summary'];s1=after['summary']
c=Canvas('Test results','146 held-out single-staff images • before and after fine-tuning',
 'Both results use the same 146 test staff images and 3174 reference notes. Complete-note recall requires duration, pitch and accidental to match. Before: 3008 out of 3174, 94.77%; after 3111 out of 3174, 98.02%. Half-flat recall 8 of 15, precision 8 of 10; half-sharp recall 99 of 100, precision 99 of 120. The half-flat denominator is small. The original model had zero correct predictions of both new classes.')
xs=[.85,5.12,8.02]; widths=[4.1,2.8,3.8]
row(c,1.94,['TEST METRIC','ORIGINAL','FINE-TUNED'],xs,widths,True,'muted');c.line(.85,2.46,11.65)
data=[('Complete-note recall',percent(s0['complete_note_recall']),percent(s1['complete_note_recall'])),
      ('Half-flat recall','0 / 15',f"{s1['hb']['correct']} / {s1['hb']['reference_notes']}   ({percent(s1['hb']['recall'])})"),
      ('Half-flat precision','—',f"{s1['hb']['correct']} / {s1['hb']['predicted_notes']}   ({percent(s1['hb']['precision'])})"),
      ('Half-sharp recall','0 / 100',f"{s1['h#']['correct']} / {s1['h#']['reference_notes']}   ({percent(s1['h#']['recall'])})"),
      ('Half-sharp precision','—',f"{s1['h#']['correct']} / {s1['h#']['predicted_notes']}   ({percent(s1['h#']['precision'])})")]
for i,vals in enumerate(data):
 y=2.68+i*.61;row(c,y,vals,xs,widths,False,'ink');c.line(.85,y+.45,11.65)
c.text('Recall = correct / reference     Precision = correct / predicted',.85,6.45,11.4,.3,14,'muted');finish(c)


def example(key,title,positions,interpretation):
    trained=next(s for s in after['staffs'] if key in s['image'])
    original=next(s for s in before['staffs'] if s['image']==trained['image'])
    assert trained['reference']==original['reference'] and len(trained['reference']) == len(trained['predicted']) == len(original['predicted'])
    short=key.split('__')[0]+' / '+key.split('system_')[-1]
    note_list=[]
    for n in positions:
        i=n-1; note_list.append((n,trained['reference'][i],original['predicted'][i],trained['predicted'][i]))
    c=Canvas(title,'Test example • source '+short,
             'A selected test staff, with the precise reference and predictions from the saved JSON. Note numbers index the note list rather than pixel locations. '+interpretation+' Original complete matches '+str(original['complete'])+' of '+str(original['ref_notes'])+'; fine-tuned '+str(trained['complete'])+' of '+str(trained['ref_notes'])+'.')
    c.image(Path(trained['image']),.84,1.52,11.6,1.58)
    c.text('NOTE',.86,3.27,1.0,.29,13,'muted',True)
    c.text('REFERENCE',2.15,3.27,2.8,.3,13,'muted',True)
    c.text('ORIGINAL',5.66,3.27,2.8,.3,13,'muted',True)
    c.text('FINE-TUNED',9.12,3.27,3.1,.3,13,'teal',True)
    c.line(.86,3.73,11.62)
    for index,(n,ref,orig,pred) in enumerate(note_list):
        y=3.93+index*.49
        c.text(f'{n:02}',.9,y,.75,.3,15,'muted',mono=True)
        c.text(ref,2.15,y,3.34,.30,14,'ink',mono=True)
        c.text(orig,5.66,y,3.34,.30,14,'muted',mono=True)
        c.text(pred,9.12,y,3.3,.30,14,'teal' if pred==ref else 'red',mono=True)
    c.line(.86,5.64,11.62)
    c.text(f'Complete notes   {original["complete"]} / {original["ref_notes"]} before     →     {trained["complete"]} / {trained["ref_notes"]} after',.86,5.91,11.6,.38,18,'ink',True)
    c.text(interpretation,.86,6.52,11.6,.35,15,'muted')
    finish(c)


example('00014_L__d970eea4b802_system_007','Test example: half-flat detected',[12],
        'The half-flat on A4 is now recognized correctly.')
example('00012_L__3c2b63350a0c_system_002','Test example: half-sharps detected',[4,7,26],
        'All three selected half-sharp notes are recognized correctly.')
example('00014_L__d970eea4b802_system_003','Test example: half-flats still missed',[5,8,15],
        'Two half-flats remain ordinary flats; the half-sharp is correct.')
example('00017_R__1814eb07094b_system_003','Test example: a false half-sharp',[6,8,14],
        'Some ordinary sharps are incorrectly predicted as half-sharps.')
example('00012_L__3c2b63350a0c_system_004','Correct half-sharp, wrong duration',[1],
        'The F4 half-sharp is correct, but its duration is too short.')

c=Canvas('What the test tells us','A stronger result, with a clear next step',
 'Fine-tuning improved complete-note recall on this rendered test set and recovered many microtonal notes. The half-flat test denominator is only 15, and synthetic half-sharps dominate the class examples. Twenty ordinary sharp notes were predicted as half-sharps. The 496 half-flat-key-signature systems were excluded because the vocabulary cannot represent them. Source labels remain generated pseudo-labels and should be independently verified. Test on original full pages requires separate evaluation.')
c.text('The model learned the new accidentals',.86,2.02,11.5,.5,23,'ink',True)
c.text('Test complete-note recall improved by 3.25 percentage points.',.86,2.56,11.2,.36,17,'muted')
c.line(.86,3.18,11.6)
c.text('Errors still matter',.86,3.49,11.4,.45,21,'ink',True)
c.text('Some ordinary sharps became half-sharps; 7 of 15 half-flats were missed.',.86,3.99,11.7,.35,16,'muted')
c.line(.86,4.62,11.6)
c.text('Not covered yet',.86,4.92,11.4,.45,21,'ink',True)
c.text('Half-flat key signatures and recognition on original full pages.',.86,5.43,11.4,.35,17,'muted')
c.text('Labels are generated and need independent review.',.86,6.30,10.4,.35,15,'muted');finish(c)

ppt=OUT/'Arabic_OMR_Larger_Training.pptx';pdf=OUT/'Arabic_OMR_Larger_Training_Preview.pdf'
prs.save(ppt)
images=[Image.open(p).convert('RGB') for p in previews]
images[0].save(pdf,save_all=True,append_images=images[1:],resolution=SCALE)
for im in images: im.close()
print(f'{len(prs.slides)} slides: {ppt}\nPreview: {pdf}\nImages: {PREVIEW}')
