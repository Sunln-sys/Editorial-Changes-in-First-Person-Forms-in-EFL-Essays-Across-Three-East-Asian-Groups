from base import *
import json
me=pd.read_csv(T/'version_means.csv')
c=pd.read_csv(T/'version_contrasts.csv')
g=me.query("sample=='all' and split=='overall'")
print(c.query("sample=='all' and split=='topic' and measure in ['my','our','determiner','i','we']")[['measure','orig','edit','delta','delta_lo','delta_hi']])
sites=pd.read_pickle(P/'sites.pkl').query("dataset=='main'")
events=pd.read_pickle(P/'events.pkl').query("dataset=='main'")
pairs=pd.read_csv(P/'paired_changes.csv')
# Disjoint breakdown, without exporting pair identifiers
out(pairs.groupby(['method','direction','op','unresolved','window3','same_form_cancel']).size().reset_index(name='pairs'),'pair_profiles')
h=events[(events.raw=='same') & (events.similarity>=.58)]
rows=[]
for side,idx in [(0,'i'),(1,'j')]:
    cols=['role','pos','dep','headpos','noun','form','pair','idx']
    y=sites[sites.side==side][cols].rename(columns={'idx':idx})
    h=h.merge(y,on=['pair',idx],validate='m:1',suffixes=('_orig','_edit'))
out(h.groupby(['method','form_orig','role_orig','role_edit','dep_orig','dep_edit']).size().reset_index(name='n'),'role_transitions')
# Separate self-head labels from target words with a syntactic head; compare context within each prompt
for (m,t,k),b in h.groupby(['method','topic','old']):
    rows.append(dict(method=m,topic=t,form=k,retained=len(b),noun_both=(b.noun_orig&b.noun_edit).sum(),noun_gained=(~b.noun_orig&b.noun_edit).sum(),noun_lost=(b.noun_orig&~b.noun_edit).sum(),noun_lemma_change=(b.noun_orig&b.noun_edit&b.lemma_diff.eq(1)).sum(),context_change=b.win3.sum(),role_change=b.role_diff.sum()))
out(rows,'retained_by_prompt')
# Strict events on 8 x 5 design
ev=pd.read_pickle(P/'events.pkl').query("dataset=='cal'")
ev['op']=ev.raw.where(ev.similarity>=.58,'uncertain')
rows=[]
for (m,src,ed),b in ev.groupby(['method','writer','editor']):
    t=b[b.old.isin(['my','our'])|b.new.isin(['my','our'])]
    rows.append(dict(method=m,source=src,editor=ed,ins=(b.op=='insert').sum(),dele=(b.op=='delete').sum(),sub=(b.op=='sub').sum(),uncertain_old=((b.op=='uncertain')&(b.i>=0)).sum(),uncertain_new=((b.op=='uncertain')&(b.j>=0)).sum(),det_ins=(t.op=='insert').sum(),det_del=(t.op=='delete').sum(),det_lemma=t.loc[t.op=='same','lemma_diff'].sum(),det_window3=t.loc[t.op=='same','win3'].sum()))
out(rows,'calibration_operations')
print('raw rates',me.query("sample=='all' and measure=='total'")[['cell','orig','edit','delta']])
print('form comp',pd.read_csv(T/'cancellation.csv').query("cut==.58 and scope=='unchanged'").to_string(index=False))
print('calibration checks',pd.read_csv(T/'quality.csv').tail(2))

