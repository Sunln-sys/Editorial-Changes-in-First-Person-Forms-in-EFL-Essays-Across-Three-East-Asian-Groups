"""Render manuscript Figures 1–6 and A1 from aggregate CSV tables."""
import argparse
import os
from pathlib import Path
import csv,io,zipfile
import pypdfium2 as pdfium
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--csv-dir', type=Path, default=root/'results/csv')
parser.add_argument('--output-dir', type=Path, default=root/'results/figures')
parser.add_argument('--font-dir', type=Path, default=Path(os.environ.get(
    'IJLCR_FONT_DIR', str(Path(os.environ.get('WINDIR', 'C:/Windows'))/'Fonts'))))
args = parser.parse_args()
folder = args.output_dir.resolve()
folder.mkdir(exist_ok=True, parents=True)
def data(name):
    with (args.csv_dir/(name+'.csv')).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

for f, suffix in [('T',''),('B','bd'),('I','i'),('BI','bi')]:
    file = args.font_dir / ('times'+suffix+'.ttf')
    if not file.is_file():
        raise FileNotFoundError(f'Missing {file.name}. Supply a local Times New Roman folder via --font-dir.')
    pdfmetrics.registerFont(TTFont(f, str(file)))
navy,teal,red,gold='#203F59','#0D786F','#AE4137','#AB6210'
grey,light,black='#486072','#CDDAE1','#17232F'
W=420
def new(id,height):
 global c,h,key
 h=height;key=id
 c=canvas.Canvas(str(folder/(key+'.pdf')),pagesize=(W,h),invariant=1,initialFontName='T',initialFontSize=10)
 c.setTitle(key)
 c.setAuthor('')
 c.setFillColorRGB(1,1,1);c.rect(0,0,W,h,stroke=0,fill=1)
def finish():
 c.showPage();c.save()
 doc=pdfium.PdfDocument(str(folder/(key+'.pdf')))
 pg=doc[0]
 for dpi,suf in [(450,'.png'),(115,'_preview.png')]:
  bmp=pg.render(scale=dpi/72)
  image=bmp.to_pil()
  image.save(folder/(key+suf),dpi=(dpi,dpi))
  if dpi==450:image.save(folder/(key+'.tiff'),dpi=(dpi,dpi),compression='tiff_lzw')
  bmp.close()
 pg.close();doc.close()
def txt(x,y,s,align='l',font='T',sz=10,color=black):
 s=str(s)
 width=pdfmetrics.stringWidth(s,font,sz)
 pos=x-{'l':0,'r':width,'c':width/2}[align]
 assert pos>=0 and pos+width<=W+0.1,(key,s,x,pos+width)
 c.setFillColor(HexColor(color));c.setFont(font,sz);c.drawString(pos,h-y-sz*.32,s)
def rule(x,y,x1,y1,col=light,size=.55,dotted=False):
 c.setStrokeColor(HexColor(col));c.setLineWidth(size);c.setDash([2.3,2.3] if dotted else []);c.line(x,h-y,x1,h-y1)
def box(x,y,a,b,col):
 c.setFillColor(HexColor(col));c.rect(x,h-y-b/2,a,b,stroke=0,fill=1)
def mark(x,y,col,r=2.8,square=False):
 if square:box(x-r,y,2*r,2*r,col)
 else:
  c.setFillColor(HexColor(col));c.circle(x,h-y,r,fill=1,stroke=0)
def axis(x1,x2,top,bottom,lo,hi,ticks,legend):
 conv=lambda v:x1+(v-lo)*(x2-x1)/(hi-lo)
 for v in ticks:
  x=conv(v)
  rule(x,top,x,bottom,grey if v==0 else light,.7 if v==0 else .38,v==0)
  txt(x,bottom+9,str(v).replace('-','−'),'c','T',9,grey)
 rule(x1,bottom,x2,bottom)
 txt((x1+x2)/2,bottom+22,legend,'c','T',9.6,navy)
 return conv
def fmt(n,d=3,sign=False):
 return (format(n,('+' if sign and n!=0 else '')+'.'+str(d)+'f')).replace('-','−')
def forest(xx,y,est,lo,hi,col):
 rule(xx(lo),y,xx(hi),y,col,1.5)
 for val in [lo,hi]:rule(xx(val),y-2.7,xx(val),y+2.7,col,.9)
 mark(xx(est),y,col)
def val(r):return [float(r[k]) for k in ('delta','delta_lo','delta_hi')]
def label(r,n=3):
 z,l,u=val(r)
 return f'{fmt(z,n,True)}  [{fmt(l,n)}, {fmt(u,n)}]'
new('Figure_1',136)
for i,col in enumerate([navy,teal,gold,red]):
 x=113+57*i
 box(x,10,14,8,col);txt(x+19,10,'E'+str(i+1))
xx=axis(50,413,24,103,0,80,list(range(0,81,10)),'Essay pairs')
for i,group in enumerate(['CHN','JPN','KOR']):
 y=35+i*28
 txt(42,y,group,'r','T',10.5)
 a=0
 for j,col in enumerate([navy,teal,gold,red]):
  n=sum(int(r['pairs']) for r in data('original_by_country_editor') if r['group']=='Self_Mentions' and r['editor']=='E'+str(j+1) and r['country']==group)
  if n:
   box(xx(a),y,xx(a+n)-xx(a),17,col);txt(xx(a+n/2),y,n,'c','B',10,'#FFFFFF')
  a+=n
 assert a==80
finish()
new('Figure_2',371)
txt(3,8,'A   Essay pairs by type of change','l','B',10.8,navy)
for x,lab,col in [(181,'Gain',teal),(230,'Loss',red),(276,'Composition only',gold)]:
 box(x,8,12,7,col);txt(x+16,8,lab,'l','T',9.5)
xx=axis(115,406,21,112,0,70,list(range(0,71,10)),'Essay pairs')
for j,(r,name) in enumerate(zip(data('original_paradigm'),['Subject forms','Object forms','Possessive determiners','Independent possessives','Reflexives'])):
 y=30+18*j;txt(108,y,name,'r','T',9.5);left=0
 for k,col in [('up',teal),('down',red),('composition',gold)]:
  n=int(r[k])
  if n:box(xx(left),y,xx(n+left)-xx(left),10,col)
  left+=n
 txt(xx(left)+5,y,left,'l','B',9.4,navy)
rule(3,147,417,147)
txt(3,160,'B   Change in mean rate by form','l','B',10.8,navy)
txt(355,160,'Change [95% interval]','c','B',9.6,navy)
xx=axis(61,281,173,338,-.8,1.0,[-.8,-.4,0,.4,.8],'Edited minus original per 1,000 words')
means={r['measure']:r for r in data('version_means') if r['sample']=='all' and r['split']=='overall'}
for i,k in enumerate(['i','me','my','mine','myself','we','us','our','ours','ourselves']):
 y=181+i*16.5;r=means[k]
 txt(53,y,'I' if k=='i' else k,'r','I',10.4)
 forest(xx,y,*val(r),teal if val(r)[0]>0 else (red if val(r)[0]<0 else grey))
 txt(355,y,label(r,4),'c','T',9.5)
finish()
new('Figure_3',227)
ct=data('version_contrasts')
sel=[next(r for r in ct if r['sample']==g and r['split']=='topic' and r['measure']=='total') for g in ['all','same_editor','E3_both','switched']]
sel.extend([next(r for r in ct if r['sample']=='all' and r['split']=='adjusted_band' and r['measure']=='total' and r['contrast'].startswith(k)) for k in ['B1_1','B1_2','B2_0']])
for x,lab in [(124,'Original'),(168,'Edited'),(244,'Change'),(361,'Change [95% interval]')]:
 txt(x,9,lab,'c','B',9.4,navy)
rule(2,19,418,19)
txt(3,32,'A   Smoking minus jobs','l','B',10.3,navy)
txt(3,130,'B   Adjusted proficiency contrasts','l','B',10.3,navy)
rule(2,117,418,117)
xx=axis(194,301,25,193,-3.1,3.1,[-3,-1.5,0,1.5,3],'Change per 1,000 words')
for i,(r,l) in enumerate(zip(sel,['All writers (120)','Same editor (100)','E3 on both (51)','Different editors (20)','Lower B1 vs. A2','Upper B1 vs. A2','B2+ vs. A2'])):
 y=50+18*i+(26 if i>=4 else 0)
 txt(3,y,l,sz=9.5)
 for x,k in [(124,'orig'),(168,'edit')]:txt(x,y,fmt(float(r[k])),'c','T',9.5)
 forest(xx,y,*val(r),teal if i<4 else navy)
 txt(361,y,label(r),'c','T',9.4)
finish()
new('Figure_4',117)
xx=axis(61,286,21,85,-31,12,[-30,-20,-10,0,10],'Adjusted difference from A2 (percentage points)')
txt(353,10,'Difference [95% interval]','c','B',9.6,navy)
for j,(k,l) in enumerate(zip(['B1_1','B1_2','B2_0'],['Lower B1','Upper B1','B2+'])):
 r=data('original_exclusion')[0];v,low,hi=[100*float(r[k+suffix]) for suffix in ['','_lo','_hi']]
 y=31+21*j;txt(54,y,l,'r')
 forest(xx,y,v,low,hi,teal);txt(353,y,f'{fmt(v,2)}  [{fmt(low,2)}, {fmt(hi,2)}]','c')
finish()
new('Figure_5',160)
u=sorted([r for r in data('cancellation') if r['method']=='BOTH' and r['scope']=='unchanged'],key=lambda r:float(r['cut']))
assert len(u)==3
txt(3,9,'Difference detected','l','B',10,navy)
txt(356,9,'Sentence cutoff','c','B',10,navy)
for j,t in enumerate(['.50','.58','.70']):txt(317+j*39,24,t,'c','B' if j==1 else 'T',9.5,teal if j==1 else grey)
rule(3,33,417,33)
xx=axis(128,287,35,130,0,145,[0,35,70,105,145],'Essay pairs')
for j,(k,name) in enumerate(zip(['op','same_form_cancel','window1','window3','window5'],['Insertion or deletion','Both for the same form','Context (±1 token)','Context (±3 tokens)','Context (±5 tokens)'])):
 y=44+18*j+(5 if j>=2 else 0)
 if j==2:rule(3,y-11,417,y-11)
 txt(3,y,name,sz=10)
 arr=[int(r[k]) for r in u];rule(xx(min(arr)),y,xx(max(arr)),y,'#8AB9BA',4.5)
 mark(xx(arr[1]),y,teal,3.1)
 for i,n in enumerate(arr):txt(317+39*i,y,n,'c','B' if i==1 else 'T',10,teal if i==1 else black)
finish()
new('Figure_6',202)
cal=data('calibration_cells')
for j in range(5):txt(63+63*j,10,'C'+str(j+1),'c','B',10,navy)
txt(381,10,'Changed','c','B',10,navy)
for i in range(8):
 src='S'+str(i+1);y=29+18.5*i;txt(20,y,src,'c','B',10,navy)
 changed=0
 for j in range(5):
  r=next(q for q in cal if q['source']==src and q['editor']=='C'+str(j+1))
  delta=int(r['net']);ch=int(r['changed']);changed+=ch
  col=teal if delta>0 else red if delta<0 else gold if ch else '#E9EFF2'
  lab=f'{delta:+d}'.replace('-','−') if delta else '0*' if ch else '–'
  x=63+63*j;box(x-31,y,62,17.5,col);txt(x,y,lab,'c','B',10.5,'#FFFFFF' if ch else grey)
 txt(381,y,str(changed)+'/5','c','T',10.5,navy)
for x,lab,col in [(18,'Net gain',teal),(102,'Net loss',red),(183,'Composition only (0*)',gold),(317,'No change (–)','#E9EFF2')]:
 box(x,186,12,9,col);txt(x+16,186,lab,sz=9.7)
finish()
new('Figure_A1',174)
for i,(k,lab) in enumerate([('precision','A   Precision'),('recall','B   Recall')]):
 offset=i*211;txt(offset+4,10,lab,'l','B',10.8,navy)
 xx=lambda val:offset+44+(val-.5)*700
 yy=lambda val:133-(val-.3)*178
 for v in [.3,.4,.5,.6,.7,.8,.9]:
  rule(offset+31,yy(v),offset+200,yy(v),light,.55)
  txt(offset+25,yy(v),f'{v:.0%}','r','T',9.4,grey)
 for t in [.5,.58,.7]:txt(xx(t),145,f'{t:.2f}'.lstrip('0'),'c','T',9.5)
 txt(offset+113,161,'Sentence similarity cutoff','c','T',10,navy)
 for method,col,sq in [('SM',navy,False),('DP',red,True)]:
  rows=sorted([r for r in data('validation') if r['method']==method and r['mode']=='strict' and r['side']=='all'],key=lambda r:float(r['cut']))
  coords=[(xx(float(r['cut'])),yy(float(r[k]))) for r in rows]
  for l,r in zip(coords,coords[1:]):rule(*l,*r,col,1.3,sq)
  for x,y in coords:mark(x,y,col,2.9,sq)
  x=offset+119+sq*45;rule(x-8,10,x+8,10,col,1.2,sq);mark(x,10,col,2.5,sq);txt(x+11,10,method,sz=9.5)
finish()
with zipfile.ZipFile(folder/'IJLCR_Figures_v3.zip','w',zipfile.ZIP_DEFLATED) as archive:
    for ext in ['pdf','tiff']:
        for number in (1,2,3,4,5,6,'A1'):
            file=folder/f'Figure_{number}.{ext}'
            archive.write(file,ext.upper()+'/'+file.name)
print('Rendered seven figures in',folder)
