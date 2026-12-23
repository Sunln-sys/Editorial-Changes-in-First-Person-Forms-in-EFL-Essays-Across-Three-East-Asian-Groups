"""Align paired texts, compare against tracked changes, and summarize form contexts."""
import os
from pathlib import Path
from importlib import import_module

for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'

import numpy as np
import pandas as pd

data=import_module('01_data_preprocessing')
check=data.check
save=data.save
P=data.WORK
T=data.TABLES
tables=data.EXTENSION
CATS=data.CATS
SCORES=data.SCORES
SELF='Self_Mentions'
pid='participant_id'

from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
import xml.etree.ElementTree as ET
import zipfile

freq=import_module('02_frequency_analysis')
stats=import_module('03_statistical_analysis')
ci=stats.ci
index_boot=stats.index_boot
tab=stats.tab
write=freq.write
local=P
nlp=data.nlp
normalized=data.normalized
content=data.content
lex=freq.LEX
plan={'cuts': [0.5, 0.58, 0.7], 'main_cut': 0.58, 'forms': {'subject': ['i', 'we'], 'object': ['me', 'us'], 'determiner': ['my', 'our'], 'independent': ['mine', 'ours'], 'reflexive': ['myself', 'ourselves']}}
form={k:c for c,keys in plan['forms'].items() for k in keys}
# Use freq.LEX above, as in the supplementary analysis.
check(set(form)=={k for k,v in lex.items() if v==SELF},'form definitions')

def seq(g):
    return list(g.token.str.lower())


def sentences(a,b):
    # Monotone sentence alignment. A skipped sentence has no reliable counterpart.
    left = [g for _,g in a.groupby('sentence')]
    right = [g for _,g in b.groupby('sentence')]
    u,v = list(map(seq,left)),list(map(seq,right))

    @lru_cache(None)
    def best(i,j):
        if i==j==0:
            return 0,[]
        paths = []
        for di,dj in [(1,1),(1,0),(0,1)]:
            if i<di or j<dj:
                continue
            val,steps = best(i-di,j-dj)
            score = SequenceMatcher(None,u[i-1],v[j-1],autojunk=False).ratio() if di*dj else 0
            paths.append((val+score-.22*di*dj,steps+[(i-1 if di else None,j-1 if dj else None,score)]))
        return max(paths,key=lambda z:z[0])
    for i,j,score in best(len(u),len(v))[1]:
        yield left[i] if i is not None else a.iloc[:0],right[j] if j is not None else b.iloc[:0],score

def align_pairs(x,h):
    found={(r.essay_id,r.offset):r.group for r in h.itertuples()}
    groups={}
    for r,doc in zip(x.itertuples(),nlp().pipe(map(content,x.text_path),batch_size=32),strict=True):
        groups[r.pair_id,r.version]=pd.DataFrame([(i,t.text,t.idx,found.get((r.essay_id,t.idx),''))
             for i,s in enumerate(doc.sents) for t in s if not t.is_space],columns=['sentence','token','pos','cat'])
    out=[];units=[]
    for p in x.pair_id.unique():
        for num,(a,b,s) in enumerate(sentences(groups[p,'ORIG'],groups[p,'EDIT'])):
            units.append((p,num,s,len(a),len(b)))
            def add(u,v,kind):
                out.append((p,num,s,kind,u.pos if u else -1,v.pos if v else -1,
                    u.cat if u else '',v.cat if v else '',u.token.lower() if u else '',v.token.lower() if v else ''))
            for tag,i,j,k,l in SequenceMatcher(None,seq(a),seq(b),autojunk=False).get_opcodes():
                left=list(a.iloc[i:j].itertuples())
                right=list(b.iloc[k:l].itertuples())
                if tag=='equal':
                    for u,v in zip(left,right):
                        if u.cat and u.cat==v.cat:
                            add(u,v,'retained')
                        else:
                            if u.cat: add(u,None,'uncertain')
                            if v.cat: add(None,v,'uncertain')
                elif len(left)==len(right)==1 and left[0].cat and right[0].cat and s>=.8:
                    add(left[0],right[0],'same_group' if left[0].cat==right[0].cat else 'cross_group')
                else:
                    for u in left:
                        if u.cat: add(u,None,'deleted' if tag=='delete' else 'uncertain')
                    for v in right:
                        if v.cat: add(None,v,'added' if tag=='insert' else 'uncertain')
    t=pd.DataFrame(out,columns=['pair_id','block','similarity','candidate','old_offset','new_offset',
         'old_group','new_group','old_form','new_form'])
    for ver,side in [('ORIG','old'),('EDIT','new')]:
        obs=t[t[side+'_offset']>=0]
        target=h[h.version==ver]
        check(sorted(zip(obs.pair_id,obs[side+'_offset'],obs[side+'_group']))==
              sorted(zip(target.pair_id,target.offset,target.group)),'alignment coverage '+ver)
    rows=[]
    for cut in [.50,.70,.58]:
        t['operation']=t.candidate.where(t.similarity>=cut,'uncertain')
        for side in ['old','new']:
            for c in CATS:
                sub=t[t[side+'_group']==c]
                n=sub.operation.value_counts()
                rows.append(dict(threshold=cut,side=side,group=c,total=len(sub),
                    unresolved_share=n.get('uncertain',0)/len(sub),
                    **{k:n.get(k,0) for k in ['retained','added','deleted','same_group','cross_group','uncertain']}))
    save(t,P/'edit_operations.csv')
    write(rows,'alignment')
    q=pd.DataFrame(units,columns=['pair','unit','score','old','new'])
    write([dict(threshold=cut,units=len(q),unmatched=((q.old*q.new)==0).sum(),
        below_cut=(q.score<cut).sum(),accepted=(q.score>=cut).sum()) for cut in [.50,.58,.70]],'alignment_units')
    # Compare local alignment evidence with count changes, without treating either as a gold standard.
    a=pd.read_csv(P/'pairs.csv')
    details=[]
    for c in CATS:
        g=t[(t.old_group==c)|(t.new_group==c)]
        d=a[a.group==c]
        ops=g[~g.operation.isin(['retained','uncertain'])].pair_id
        unc=g[g.operation=='uncertain'].pair_id
        for (changed,located,amb),n in d.groupby(['changed',d.pair_id.isin(ops).rename('located'),
                      d.pair_id.isin(unc).rename('uncertain')]).size().items():
            details.append(dict(group=c,changed=changed,located=located,uncertain=amb,pairs=n))
    write(details,'alignment_vs_counts')

def unpack(node,old,state='static'):
    """Character provenance in a rejected/accepted view of main document text."""
    key=node.tag.rsplit('}',1)[-1]
    if key in (('ins','moveTo') if old else ('del','moveFrom')):return
    if key in ('del','ins'):state='trace'
    if key in ('moveFrom','moveTo'):state='move'
    if key in ('t','delText'):yield node.text or '',state
    if key in ('tab','br','cr'):yield ' ',state
    for child in node:
        yield from unpack(child,old,state)
    if key=='p':yield '\n','static'

def view(doc,old):
    pieces=list(unpack(doc,old))
    s=''.join(t for t,_ in pieces)
    mask=[k for t,k in pieces for _ in t]
    check(len(mask)==len(s),'character coverage')
    return s,mask

def label(t):
    return lex.get(t.lower_,'') if t.text!='US' else ''

def frame(doc):
    return pd.DataFrame([(i,t.text,t.idx,label(t)) for i,s in enumerate(doc.sents) for t in s if not t.is_space],
                        columns=['sentence','token','pos','cat'])
def algorithm(before,after):
    # Same pure-gap / abstention rules as forms-1.2. Single-word replacements are non-positives.
    ans={}
    for a,b,sim in sentences(before,after):
        for tag,i,j,k,l in SequenceMatcher(None,seq(a),seq(b),autojunk=False).get_opcodes():
            left=list(a.iloc[i:j].itertuples());right=list(b.iloc[k:l].itertuples())
            simple=tag=='replace' and len(left)==len(right)==1 and left[0].cat and right[0].cat and sim>=.8
            for side,us,vs in [('orig',left,right),('edit',right,left)]:
                for num,t in enumerate(us):
                    if t.cat!=SELF:continue
                    op='uncertain'
                    if tag=='equal' and vs[num].cat==t.cat:op='same'
                    if tag in ('insert','delete'):op='gap'
                    if simple:op='substitution'
                    check((side,t.pos) not in ans,'duplicate position')
                    ans[side,t.pos]=(op,sim)
    return ans

def confusion(g):
    valid=g[g.xml!='mixed']
    positive=valid.xml.eq('trace')
    found=valid.output.eq('gap')
    tp=int((positive&found).sum());fp=int((~positive&found).sum())
    tn=int((~positive&~found).sum());fn=int((positive&~found).sum())
    div=lambda x,y:x/y if y else np.nan
    return dict(n=len(valid),xml_positive=int(positive.sum()),tp=tp,fp=fp,tn=tn,fn=fn,
        precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),accuracy=div(tp+tn,len(valid)))

def calibration(x,h):
    folder=data.calibration_folder()
    orig={normalized(content(r.text_path)):r for r in x[x.version=='ORIG'].itertuples()}
    edits={r.pair_id:normalized(content(r.text_path)) for r in x[x.version=='EDIT'].itertuples()}
    # Stable anonymous source and editor codes; not main-sample editor identifiers.
    import hashlib
    keys=sorted([normalized(content(p)) for p in folder.rglob('*.txt')],key=lambda a:hashlib.sha256(repr(a).encode()).digest())
    files=sorted(folder.rglob('*.docx'))
    coders=sorted(set(p.parent for p in files),key=lambda p:hashlib.sha256(p.name.encode()).digest())
    check(len(keys)==len(set(keys))==8 and len(files)==40 and len(coders)==5,'calibration layout')
    hist=h[h.group==SELF].groupby('essay_id').entry.agg(Counter)
    rows=[];tokens=[];writers=set();overlap=set()
    for path in files:
        with zipfile.ZipFile(path) as z:root=ET.fromstring(z.read('word/document.xml'))
        check(not {v.tag.split('}')[-1] for v in root.iter()}&{'moveFrom','moveTo','tbl','txbxContent'},'unsupported XML')
        (u,m),(v,n)=[view(root,b) for b in (True,False)]
        check(normalized(u) in keys and normalized(v),'source mismatch')
        source=orig[normalized(u)]
        if normalized(v)==edits[source.pair_id]:overlap.add(source.pair_id)
        writers.add(source.participant_id)
        sc='S'+str(1+keys.index(normalized(u)));ed='C'+str(1+coders.index(path.parent))
        a,b=list(nlp().pipe([u,v]))
        ca,cb=[Counter(t.lower_ for t in doc if label(t)==SELF) for doc in (a,b)]
        check(ca==hist[source.essay_id],'first-person counts mismatch')
        op=algorithm(frame(a),frame(b))
        check(len(op)==ca.total()+cb.total(),'site coverage')
        rows.append(dict(source=sc,editor=ed,before=ca.total(),after=cb.total(),net=cb.total()-ca.total(),
                gain=(cb-ca).total(),loss=(ca-cb).total(),changed=int(ca!=cb),
                **{'delta_'+k:cb[k]-ca[k] for k in form}))
        for side,doc,mask in [('orig',a,m),('edit',b,n)]:
            for t in doc:
                if label(t)!=SELF:continue
                segment=set(mask[t.idx:t.idx+len(t.text)])
                what,sim=op[side,t.idx]
                tokens.append(dict(source=sc,editor=ed,side=side,offset=t.idx,word=t.lower_,
                    xml=next(iter(segment)) if len(segment)==1 else 'mixed',operation=what,sim=sim))
    d=pd.DataFrame(rows).sort_values(['source','editor'])
    check(len(writers)==8 and not d.duplicated(['source','editor']).any() and len(overlap)==4,'overlap')
    save(d,local/'calibration_details.csv')
    check(writers==set(pd.read_csv(local/'exclude.csv')[pid]),'Calibration writers disagree with stage 01')
    tab(d[['source','editor','net','gain','loss','changed']],'calibration_cells')
    tab(d.groupby('source').agg(changed=('changed','sum'),net_min=('net','min'),net_max=('net','max'),
        positive=('net',lambda t:(t>0).sum()),negative=('net',lambda t:(t<0).sum()),
        composition=('net',lambda t:((t==0)&(d.loc[t.index,'changed']==1)).sum())).reset_index(),'calibration_sources')
    tab(d.groupby('editor').agg(changed=('changed','sum'),net=('net','sum'),gain=('gain','sum'),loss=('loss','sum')).reset_index(),'calibration_editors')
    t=pd.DataFrame(tokens)
    save(t,local/'word_positions.csv')
    scores=[];by_source=[]
    for cut in plan['cuts']:
        t['output']=t.operation.where(t.sim>=cut,'uncertain')
        for which in ('all','orig','edit'):
            y=t if which=='all' else t[t.side==which]
            for mode in ['strict','decided']:
                g=y if mode=='strict' else y[y.output!='uncertain']
                scores.append(dict(cut=cut,side=which,mode=mode,total=len(y),mixed=int((y.xml=='mixed').sum()),
                    abstained=int(((y.output=='uncertain')&(y.xml!='mixed')).sum()),
                    abstained_trace=int(((y.output=='uncertain')&(y.xml=='trace')).sum()),**confusion(g)))
        if cut==plan['main_cut']:
            for s,g in t.groupby('source'):
                by_source.append(dict(source=s,**confusion(g)))
            tab(t.groupby(['side','xml','output']).size().reset_index(name='sites'),'xml_crosswalk')
    tab(scores,'validation')
    tab(by_source,'validation_sources')
    print('Calibration sources, documents, overlapping edits:',len(keys),len(files),len(overlap))

def language(x,h,d):
    hh=h[h.group==SELF]
    z=hh.groupby(['pair_id','version','entry']).size().unstack(fill_value=0)
    z=z.reindex(columns=list(form),fill_value=0)
    a,b=[z.xs(v,level='version').reindex(d.pair_id,fill_value=0) for v in ('ORIG','EDIT')]
    check(np.array_equal(a.sum(axis=1),d.n_orig) and np.array_equal(b.sum(axis=1),d.n_edit),'form totals')
    result=[];strata=[]
    for group,keys in plan['forms'].items():
        dif=b[keys]-a[keys]
        net=dif.sum(axis=1)
        changed=dif.ne(0).any(axis=1)
        q=d[['pair_id','proficiency','topic',pid,'pattern']].copy()
        q['changed']=changed.to_numpy(int)
        w=q.groupby(pid).agg(pattern=('pattern','first'),y=('changed','mean'))
        low,high=ci(w.y.to_numpy()[index_boot(w)].mean(axis=1))
        result.append(dict(category=group,orig=a[keys].sum().sum(),edit=b[keys].sum().sum(),net=net.sum(),
            changed=changed.sum(),distinct_writers=(w.y>0).sum(),up=(net>0).sum(),down=(net<0).sum(),
            composition=(changed&(net==0)).sum(),rate=w.y.mean(),low=low,high=high))
        for k,sub in q.groupby(['proficiency','topic']):
            strata.append(dict(category=group,level=k[0],topic=k[1],pairs=len(sub),changed=sub.changed.sum()))
    tab(result,'paradigm');tab(strata,'paradigm_cells')
    annotations=[];frames={}
    for r,doc in zip(x.itertuples(),nlp().pipe(map(content,x.text_path),batch_size=32),strict=True):
        frames[r.pair_id,r.version]=frame(doc)
        for t in doc:
            if label(t)!=SELF:continue
            head=t.head
            nxt=next((u for u in doc[t.i+1:t.sent.end] if not u.is_space),None)
            noun=head.lemma_.lower() if head.pos_=='NOUN' and t.dep_=='poss' and head.is_alpha else ''
            right=nxt.lower_ if nxt is not None and nxt.is_alpha and nxt.pos_!='PROPN' else ''
            annotations.append(dict(essay_id=r.essay_id,offset=t.idx,form=t.lower_,writer=r.participant_id,
                pair=r.pair_id,version=r.version,dep=t.dep_,noun=noun,right=right))
    df=pd.DataFrame(annotations)
    old=pd.read_csv(P/'edit_operations.csv')
    look={'retained':'same','same_group':'substitution','cross_group':'substitution',
          'added':'gap','deleted':'gap','uncertain':'uncertain'}
    previous={(r.pair_id,side,getattr(r,k+'_offset')):look[r.operation] for r in old.itertuples()
        for k,side in [('old','orig'),('new','edit')] if getattr(r,k+'_group')==SELF}
    current={(p,side,off):(op if sim>=plan['main_cut'] else 'uncertain') for p in x.pair_id.unique()
        for (side,off),(op,sim) in algorithm(frames[p,'ORIG'],frames[p,'EDIT']).items()}
    check(current==previous and len(current)==len(df),'main algorithm parity')
    tab([dict(positions=len(df),matches=len(current),threshold=plan['main_cut'])],'main_parity')
    check(sorted(zip(df.essay_id,df.offset,df.form))==sorted(zip(hh.essay_id,hh.offset,hh.entry)),'nlp coverage')
    tab(df.groupby(['form','dep','version']).size().unstack(fill_value=0).reset_index(),'syntax')
    rows=[]
    for kind in ['noun','right']:
        sub=df[df.form.isin(['my','our']) & df[kind].ne('')]
        for (word,lemma),g in sub.groupby(['form',kind]):
            if g.writer.nunique()<5:continue
            v=g.groupby(['pair','version']).size().unstack(fill_value=0).reindex(columns=['ORIG','EDIT'],fill_value=0)
            rows.append(dict(relation=kind,form=word,associate=lemma,writers=g.writer.nunique(),
                orig=v.ORIG.sum(),edit=v.EDIT.sum(),net=(v.EDIT-v.ORIG).sum(),changed_pairs=v.EDIT.ne(v.ORIG).sum()))
    tab(rows,'associates')


def main():
    check((P/'pairs.csv').exists(),'Run stage 02 first')
    x,p,_,h=freq.inputs()
    align_pairs(x,h)
    calibration(x,h)
    language(x,h,p[p.group==SELF].copy())
    print('Completed alignment, revision trace checks and form-level summaries.')

if __name__=='__main__':
    main()
