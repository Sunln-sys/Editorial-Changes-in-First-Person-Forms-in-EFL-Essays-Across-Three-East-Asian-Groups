from base import *
from difflib import SequenceMatcher
import zipfile,xml.etree.ElementTree as ET
from collections import Counter
# All context strings and offsets stay private. Fixed before running comparisons.
cuts=al.plan['cuts']
windows=(1,3,5)
def dp(x,y):
    m,n=len(x),len(y)
    cost=[list(range(n+1))]
    for i in range(1,m+1):
        row=[i]; prev=cost[-1]
        for j in range(1,n+1):
            row.append(min(prev[j-1]+(x[i-1]!=y[j-1]),prev[j]+1,row[-1]+1))
        cost.append(row)
    i,j=m,n; steps=[]
    while i or j:
        if i and j and cost[i][j]==cost[i-1][j-1]+(x[i-1]!=y[j-1]):
            steps.append((i-1,j-1,x[i-1]==y[j-1]));i-=1;j-=1
        elif i and cost[i][j]==cost[i-1][j]+1: i-=1
        else:j-=1
    for r,t,equal in reversed(steps):
        if not equal:continue
        if r>i or t>j:yield ('replace' if r>i and t>j else 'delete' if r>i else 'insert',i,r,j,t)
        yield 'equal',r,r+1,t,t+1
        i,j=r+1,t+1
    if i<m or j<n:yield ('replace' if m>i and n>j else 'delete' if m>i else 'insert',i,m,j,n)
def role(t):
    if 'subj' in t.dep_:return 'subject'
    if t.dep_ in ('dobj','pobj','obj','iobj','dative'):return 'object'
    if t.dep_ in ('poss','det','predet'):return 'determiner'
    return 'other'
def key(t):return t.lower_ if t is not None and al.label(t)==s.SELF else ''
def info(t):
    tokens=[w for w in t.sent if not w.is_space]
    i=tokens.index(t)
    left=[w.lower_ for w in tokens[:i] if not w.is_punct]
    right=[w.lower_ for w in tokens[i+1:] if not w.is_punct]
    return dict(form=key(t),pos=t.pos_,dep=t.dep_,head=t.head.lower_,lemma=t.head.lemma_.lower(),headpos=t.head.pos_,role=role(t),idx=t.idx,sentpos=i+1,initial=i==0,left=left[-5:],right=right[:5],noun=t.dep_=='poss' and t.head.pos_=='NOUN' and t.head.is_alpha)
def kind(ts):
    if len(ts)==1:
        t=ts[0]
        if key(t):return key(t)
        return {'PRON':'other_pronoun','DET':'other_det','NOUN':'noun','PROPN':'proper'}.get(t.pos_,'other')
    if ts and any(t.pos_ in ['NOUN','PROPN'] for t in ts) and all(t.pos_ in ['NOUN','PROPN','DET','ADJ','NUM','PRON'] for t in ts):return 'NP_like'
    return 'complex' if ts else 'gap'
def process(pair,docs,topic,writer,editor,masks=None):
    cal=masks is not None
    desc=dict(dataset='cal' if cal else 'main',pair=pair,topic=topic,writer=writer,editor=editor)
    lookup=[];data=[]
    for side,doc in enumerate(docs):
        lookup.append({t.idx:t for t in doc})
        d={}
        for t in doc:
            if not key(t):continue
            rec=info(t)
            if cal:
                labels=set(masks[side][t.idx:t.idx+len(t.text)])
                rec['xml']=next(iter(labels)) if len(labels)==1 else 'mixed'
            d[t.idx]=rec
            annot.append(dict(**desc,side=side,**rec))
        data.append(d)
    def add(old,new,op,opp):
        if not (key(old) or key(new)):return
        i=old.idx if key(old) else -1;j=new.idx if key(new) else -1
        r=dict(**desc,method=method,similarity=sim,raw=op,old=key(old),new=key(new),i=i,j=j,opposite=opp)
        if op=='same':
            l,u=data[0][i],data[1][j]
            for col in ['head','lemma','headpos','role','dep','pos','initial']:
                r[col+'_diff']=int(l[col]!=u[col])
            for w in windows:r['win'+str(w)]=int(l['left'][-w:]!=u['left'][-w:] or l['right'][:w]!=u['right'][:w])
        events.append(r)
    for aa,bb,sim in al.sentences(*map(al.frame,docs)):
        X,Y=al.seq(aa),al.seq(bb)
        left=[lookup[0][i] for i in aa.pos];right=[lookup[1][i] for i in bb.pos]
        for method,steps in [('SM',SequenceMatcher(None,X,Y,autojunk=False).get_opcodes()),('DP',dp(X,Y))]:
            for tag,i,j,k,l in steps:
                u,v=left[i:j],right[k:l]
                if tag=='equal':
                    for t,q in zip(u,v):
                        if key(t) and key(q):add(t,q,'same','same')
                        elif key(t):add(t,None,'uncertain','case')
                        elif key(q):add(None,q,'uncertain','case')
                elif tag=='insert':
                    for q in v:add(None,q,'insert','gap')
                elif tag=='delete':
                    for t in u:add(t,None,'delete','gap')
                elif len(u)==len(v)==1 and al.label(u[0]) and al.label(v[0]) and sim>=.8:
                    add(u[0],v[0],'sub',kind(v) if key(u[0]) else kind(u))
                else:
                    for t in u:add(t,None,'uncertain',kind(v) if len(u)==1 and sim>=.8 else 'complex')
                    for q in v:add(None,q,'uncertain',kind(u) if len(v)==1 and sim>=.8 else 'complex')
if __name__=='__main__':
    annot=[];events=[]
    x=a.read_master();model=a.nlp()
    docs=dict(zip(x.essay_id,model.pipe(map(a.content,x.text_path),batch_size=32),strict=True))
    for r in a.validate(x).itertuples():
        process(r.pair_id,[docs[r.pair_id+'_'+v] for v in ['ORIG','EDIT']],r.topic,r.participant_id,r.editor)
    print('main sites',len(annot),flush=True)
    folder=a.calibration_folder()
    keys=sorted([a.normalized(a.content(p)) for p in folder.rglob('*.txt')],key=lambda z:hashlib.sha256(repr(z).encode()).digest())
    files=sorted(folder.rglob('*.docx'))
    coders=sorted(set(p.parent for p in files),key=lambda p:hashlib.sha256(p.name.encode()).digest())
    for p in files:
        with zipfile.ZipFile(p) as z:xml=ET.fromstring(z.read('word/document.xml'))
        (l,m),(r,n)=[al.view(xml,old) for old in (True,False)]
        src='S'+str(keys.index(a.normalized(l))+1); ed='C'+str(coders.index(p.parent)+1)
        process(src+ed,list(model.pipe([l,r])),'PTJ0',src,ed,[m,n])
    for name,rows in [('sites',annot),('events',events)]:
        pd.DataFrame(rows).to_pickle(P/(name+'.pkl'))
    print('all sites',len(annot),flush=True)

