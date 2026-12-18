"""Count forms under four rules and separate count changes from denominator effects."""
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
from patsy import dmatrix
import statistics

OUT=data.DESIGN
LOCAL=P
BASE=data.BASE
WORD=data.WORD
C=data.C
nlp=data.nlp
content=data.content
sha=data.sha
validate=data.validate
cfg={"version":"forms-1.0","primary":"surface","sensitivity":["word","lemma","restricted"],
     "model":"delta_rate ~ C(proficiency) + C(stratum)","min_changed_authors":20,"min_changed_per_level":5}
# These lists are lexical candidates. The counts do not identify discourse functions.
TERMS={'Hedges': ['may', 'might', 'perhaps', 'possibly', 'probably', 'likely', 'seem', 'appear', 'suggest', 'generally', 'arguably', 'approximately', 'somewhat'], 'Boosters': ['certainly', 'definitely', 'clearly', 'obviously', 'undoubtedly', 'indeed', 'surely', 'demonstrate', 'prove', 'show'], 'Attitude': ['important', 'interesting', 'remarkable', 'surprising', 'unfortunately', 'fortunately', 'prefer', 'agree', 'disagree', 'appropriate', 'necessary'], 'Self_Mentions': ['i', 'me', 'my', 'mine', 'myself', 'we', 'us', 'our', 'ours', 'ourselves']}
LEX={word:category for category,words in TERMS.items() for word in words}
def candidate(t,r):
    w = t.lower_
    if t.text=='US' or t.pos_=='PROPN' or any(q.is_quote for q in t.sent):
        return False
    if r['category']=='Self_Mentions':
        return w in ('i','me','my','mine','myself') and t.pos_ in ('PRON','DET')
    if w in ('may','might'):
        return t.tag_=='MD' and t.head.lemma_ in ('be','cause','lead','affect','result','have','become')
    if r['category']=='Attitude':
        if w in ('fortunately','unfortunately'):
            return t.pos_=='ADV'
        return any(q.lower_ in ('i','my','personally') for q in t.sent) or (
            t.pos_=='ADJ' and t.head.lemma_=='be' and any(q.lower_=='it' for q in t.sent))
    if t.pos_=='VERB':
        return any(q.dep_ in ('ccomp','xcomp') for q in t.children)
    return t.pos_ in ('ADV','ADJ') and t.dep_ in ('advmod','acomp','attr')

def extract(doc, lex):
    # A token maps to at most one entry per specification. US never denotes the pronoun here.
    for t in doc:
        if t.is_space or t.text=='US':
            continue
        w = t.lower_
        if w in lex:
            yield 'surface', w, t.idx
        k = w if w in lex else t.lemma_.lower()
        if k not in lex or (w!=k and lex[k]=='Self_Mentions'):
            continue
        yield 'lemma', k, t.idx
        if candidate(t,{'category':lex[k]}):
            yield 'restricted', k, t.idx
    for m in WORD.finditer(doc.text):
        w = m.group()
        if w!='US' and w.lower() in lex:
            yield 'word', w.lower(), m.start()

def turnover(before,after):
    gain = sum((after-before).values())
    loss = sum((before-after).values())
    check(gain-loss==after.total()-before.total(),'Count identity failed')
    return gain,loss


def design(a,cfg):
    mat=dmatrix(cfg['model'].split('~')[1],a,eval_env=-1)
    rank=int(np.linalg.matrix_rank(mat))
    check(rank==mat.shape[1],'Rank-deficient design')
    shared=a[a.editor=='E3']
    return dict(pairs=len(a),authors=a.participant_id.nunique(),strata=a.stratum.nunique(),
                columns=mat.shape[1],rank=rank,shared_pairs=len(shared),
                shared_authors=shared.participant_id.nunique(),
                shared_both=int(shared.groupby('participant_id').size().eq(2).sum()))

def count():
    lex=LEX
    check(len(lex)==44,'Unexpected dictionary size')
    modes=[cfg['primary']]+cfg['sensitivity']
    x=data.read_master()
    a=validate(x)
    info=design(a,cfg)
    texts=[]
    for r in x.itertuples():
        check(sha(Path(r.text_path))==r.digest,'File digest changed')
        s=content(r.text_path)
        check(len(WORD.findall(s.lower()))==r.word_count and r.word_count>0,'Invalid word count')
        texts.append(s)
    counts={}
    hits=[]
    model=nlp()
    for row,doc in zip(x.itertuples(),model.pipe(texts,batch_size=32),strict=True):
        for mode in modes:
            for cat in CATS:
                counts[row.pair_id,row.version,mode,cat]=Counter()
        for mode,key,pos in extract(doc,lex):
            cat=lex[key]
            counts[row.pair_id,row.version,mode,cat][key]+=1
            hits.append((row.essay_id,mode,pos,key,cat))
    h=pd.DataFrame(hits,columns=['essay_id','rule','offset','entry','group'])
    check(not h.duplicated(['essay_id','rule','offset']).any(),'Duplicate match')
    keys={m:set(zip(g.essay_id,g.offset,g.entry)) for m,g in h.groupby('rule')}
    check(keys['restricted']<=keys['lemma'] and keys['surface']<=keys['lemma'],'Unexpected extraction rule overlap')
    lens=x.set_index(['pair_id','version']).word_count
    pairs=[]
    for row in a.itertuples():
        p=row.pair_id
        for mode in modes:
            for cat in CATS:
                u,v=[counts[p,k,mode,cat] for k in ['ORIG','EDIT']]
                inc,dec=turnover(u,v)
                pairs.append(dict(pair_id=p,participant_id=row.participant_id,proficiency=row.proficiency,
                    stratum=row.stratum,rule=mode,group=cat,n_orig=u.total(),n_edit=v.total(),
                    words_orig=lens[p,'ORIG'],words_edit=lens[p,'EDIT'],gain=inc,loss=dec))
    y=pd.DataFrame(pairs)
    check(y.n_orig.sum()+y.n_edit.sum()==len(h),'Pair totals disagree with token counts')
    y['delta_rate']=1000*(y.n_edit/y.words_edit-y.n_orig/y.words_orig)
    support=[]
    for (m,c),g in y.groupby(['rule','group']):
        change=g[(g.gain+g.loss)>0]
        by=change.groupby('proficiency').participant_id.nunique().reindex(C['levels'],fill_value=0)
        n=change.participant_id.nunique()
        support.append(dict(rule=m,group=c,tokens_both_versions=int(g.n_orig.sum()+g.n_edit.sum()),
            pairs_with_form_change=len(change),authors_with_form_change=n,
            pairs_length_only=int(((g.gain+g.loss==0)&(g.delta_rate!=0)).sum()),
            **{'authors_'+k:int(v) for k,v in by.items()},
            total_support=bool(n>=cfg['min_changed_authors']),
            level_support=bool(n>=cfg['min_changed_authors'] and by.min()>=cfg['min_changed_per_level'])))
    OUT.mkdir(parents=True,exist_ok=True)
    LOCAL.mkdir(parents=True,exist_ok=True)
    save(h,LOCAL/'positions.csv')
    save(y,LOCAL/'paired_counts.csv')
    s=pd.DataFrame(support)
    save(s,OUT/'support.csv')
    save(pd.crosstab(a.stratum,a.proficiency).reset_index(),OUT/'strata.csv')

def write(rows,name):
    df=pd.DataFrame(rows)
    save(df,T/(name+'.csv'))
    return df

def inputs():
    x=data.read_master()
    a=validate(x)
    a['flag']=a.pair_id.isin(x[x.replacement_chars>0].pair_id)
    a['pattern']=a[pid].map(a.sort_values('topic').groupby(pid).stratum.agg('/'.join))
    for c in SCORES+['edit_distance']:
        a[c]=pd.to_numeric(a[c])
    a=a[['pair_id','info_cefr','editor','country','topic','flag','pattern','edit_distance']+SCORES]
    allp=pd.read_csv(LOCAL/'paired_counts.csv').merge(a,on='pair_id',validate='m:1').sort_values([pid,'topic'])
    allp['changed']=((allp.gain+allp.loss)>0).astype(int)
    h=pd.read_csv(LOCAL/'positions.csv')
    h=h[h.rule=='surface'].merge(x[['essay_id','pair_id','version']],on='essay_id',validate='m:1')
    p=allp[allp.rule=='surface'].copy()
    p['orig_rate']=1000*p.n_orig/p.words_orig
    p['edit_rate']=1000*p.n_edit/p.words_edit
    p['fixed_delta']=1000*(p.n_edit-p.n_orig)/p.words_orig
    p['length_component']=p.delta_rate-p.fixed_delta
    p['direction']=np.select([p.n_edit>p.n_orig,p.n_edit<p.n_orig,p.changed.eq(1),p.n_orig.eq(0)],
                            ['up','down','composition','both_zero'],'same_positive')
    check((p.gain-p.loss==p.n_edit-p.n_orig).all(),'net identity')
    return x,p,allp,h


def summarize(p):
    """Use exact cross products to classify the direction of the normalized rate."""
    counts=[]
    directions=[]
    components=[]
    for group,g in p.groupby('group'):
        check(len(g)==g.pair_id.nunique()==240,'Expected one row per pair per list')
        counts.append(dict(group=group,n_orig=g.n_orig.sum(),n_edit=g.n_edit.sum(),gain=g.gain.sum(),loss=g.loss.sum(),
            changed=g.changed.sum(),length_only=((g.changed==0)&(g.delta_rate!=0)).sum(),
            zero_orig=(g.n_orig==0).sum(),zero_edit=(g.n_edit==0).sum(),**g.direction.value_counts().to_dict()))
        grid={k:[0,0,0] for k in ('gain','loss','mix','same')}
        values=[]
        for row in g.itertuples():
            a,b,m,n,gain,loss=row.n_orig,row.n_edit,row.words_orig,row.words_edit,row.gain,row.loss
            check(gain-loss==b-a,'Net count mismatch')
            key='gain' if b>a else 'loss' if b<a else 'mix' if gain+loss else 'same'
            num=b*m-a*n
            grid[key][1+(num>0)-(num<0)]+=1
            u,v,t=1000*(b-a)/m,1000*(b-a)/n,1000*num/(m*n)
            check(abs(t-row.delta_rate)<1e-8,'Rate mismatch')
            values.append([u,t-u,v,t-v,(u+v)/2,t-(u+v)/2,t])
        for k,(down,same,up) in grid.items():
            directions.append(dict(group=group,counts=k,rate_down=down,rate_same=same,rate_up=up,pairs=down+same+up))
        labels='count_at_orig length_at_edit_count count_at_edit length_at_orig_count count_symmetric length_symmetric total'.split()
        components.append(dict(group=group,**dict(zip(labels,map(statistics.mean,zip(*values))))))
    write(pd.DataFrame(counts).fillna(0),'counts')
    save(pd.DataFrame(directions),data.ROOT/'reports/extension/measurement.csv')
    save(pd.DataFrame(components),data.ROOT/'reports/extension/decomposition.csv')

if __name__=='__main__':
    count()
    _,pairs,_,_=inputs()
    save(pairs,P/'pairs.csv')
    summarize(pairs)
    first=pairs[pairs.group==SELF]
    print('Pairs with changes in first-person forms:',first.changed.sum(),'of',len(first))
