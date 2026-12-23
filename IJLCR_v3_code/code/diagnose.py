from base import *
import xml.etree.ElementTree as ET,zipfile
folder=a.calibration_folder()
files=sorted(folder.rglob('*.docx'))
coders=sorted(set(p.parent for p in files),key=lambda p:hashlib.sha256(p.name.encode()).digest())
keys=sorted([a.normalized(a.content(p)) for p in folder.rglob('*.txt')],key=lambda z:hashlib.sha256(repr(z).encode()).digest())
diag=[]
for p in files:
    with zipfile.ZipFile(p) as z:xml=ET.fromstring(z.read('word/document.xml'))
    views=[al.view(xml,old) for old in (True,False)]
    src='S'+str(keys.index(a.normalized(views[0][0]))+1);ed='C'+str(coders.index(p.parent)+1)
    static=[];tables=[];maps=[]
    for txt,mask in views:
        doc=a.nlp()(txt)
        fixed=[j for j,k in enumerate(mask) if k=='static']
        static.append(''.join(txt[i] for i in fixed));maps.append(fixed)
        loc={n:j for j,n in enumerate(fixed)}
        tables.append({(loc[t.idx],len(t.text)):t for t in doc if al.label(t)==s.SELF and all(k=='static' for k in mask[t.idx:t.idx+len(t.text)])})
    assert static[0]==static[1]
    for side in range(2):
        for (j,n),t in tables[side].items():
            if (j,n) in tables[1-side]:continue
            i=maps[1-side][j]
            txt,mask=views[1-side]
            other=a.nlp().make_doc(txt)
            token=next(q for q in other if q.idx<=i<q.idx+len(q.text))
            diag.append(dict(source=src,editor=ed,original_side=side==0,form=t.lower_,other_token_length=len(token.text),other_span_has_trace='trace' in mask[token.idx:token.idx+len(token.text)],token_boundary_changed=(token.idx!=i or len(token.text)!=n)))
print(diag)
out(diag,'static_boundary')

