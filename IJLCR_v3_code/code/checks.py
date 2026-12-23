from base import *
from duplicates import clean
import json,zipfile
x=a.read_master()
a.survey(x,survey)
q=a.validate(x);h=pd.read_csv(a.WORK/'word_positions.csv')
c=pd.read_csv(T/'calibration_cells.csv')
r=pd.read_csv(a.TABLES/'sensitivity.csv').iloc[0]
d=pd.read_csv(a.WORK/'pairs.csv').query("group=='Self_Mentions'")
z=pd.read_pickle(P/'sites.pkl');e=pd.read_pickle(P/'events.pkl')
orig=pd.read_csv(a.WORK/'edit_operations.csv')
orig=orig[(orig.old_group==s.SELF)|(orig.new_group==s.SELF)]
sm=e.query("dataset=='main' and method=='SM'").copy()
sm['op']=sm.raw.where(sm.similarity>=.58,'uncertain').replace({'insert':'added','delete':'deleted','same':'retained'})
assert sorted(zip(sm.pair,sm.i,sm.j,sm.op))==sorted(zip(orig.pair_id,orig.old_offset,orig.new_offset,orig.operation))
for_ver=lambda k:x[x.version==k]
stats=[('写作者',120,x.participant_id.nunique()),('原稿篇数',240,len(for_ver('ORIG'))),('编辑稿篇数',240,len(for_ver('EDIT'))),('原稿词数',53521,d.words_orig.sum()),('编辑稿词数',53999,d.words_edit.sum()),('原稿目标次数',1967,d.n_orig.sum()),('编辑稿目标次数',1988,d.n_edit.sum()),('原稿篇均每千词',36.92,d.orig_rate.mean()),('编辑稿篇均每千词',36.88,d.edit_rate.mean()),('计数向量变化',95,d.changed.sum()),('向量不变',145,(d.changed==0).sum()),('物主限定词净增',43,pd.read_csv(T/'forms.csv').query("form in ['my','our']").net.sum()),('置换检验 p',.5802,r.p_perm),('校准文档',40,len(c)),('校准源作文',8,c.source.nunique()),('有标记位置',76,(h.xml=='trace').sum()),('严格检出位置',36,pd.read_csv(T/'validation.csv').query("cut==0.58 and method=='SM' and side=='all' and mode=='strict'").tp.item())]
out([dict(metric=k,manuscript=y,observed=w,status='一致' if round(w,2 if '千词' in k else 6)==y else '有差异') for k,y,w in stats],'replication')
out([dict(item=k,n=n,unit=m) for k,n,m in [
('EE 解压文件',len(pd.read_csv(P/'inventory.csv')),'文件'),('两版本编号唯一',x.essay_id.nunique(),'文本'),('完整配对',x.pair_id.nunique(),'对'),('WE 唯一匹配',q[pid].nunique(),'人'),('每个群体与水平组合',q.groupby(['country','proficiency'])[pid].nunique().min(),'人'),('五项评分有效',q[a.SCORES].notna().sum().sum(),'项 / 1200'),('替代水平编码冲突',q.loc[q.info_cefr!=q.proficiency,pid].nunique(),'人'),('替换字符涉及文本',(x.replacement_chars>0).sum(),'篇'),('原稿文件哈希重复',q.digest.duplicated().sum(),'篇'),('原稿标准化精确重复',q.text_path.map(lambda t:clean(a.content(t))).duplicated().sum(),'篇'),('校准与主样本重叠',len(pd.read_csv(a.WORK/'exclude.csv')),'人'),('基线重算目标位置',len(sm)+sm.raw.eq('same').sum(),'处'),('校准混合位置',(h.xml=='mixed').sum(),'处')]],'quality')
# Site-level balance within each essay and each form, independently of the paper aggregates
vectors=pd.read_csv(P/'vectors.csv').set_index('pair_id')
for method,b in e[e.dataset=='main'].groupby('method'):
    for side,col in [('orig','old'),('edit','new')]:
        calc=b.groupby(['pair',col]).size().unstack(fill_value=0).reindex(index=vectors.index,columns=forms,fill_value=0)
        assert np.array_equal(calc,vectors[[side+'_'+k for k in forms]])
# Word trace balances do not assume revision history corresponds one-to-one to token changes.
tr=h[h.xml=='trace'].groupby(['source','editor','word','side']).size().unstack(fill_value=0)
both=tr[(tr.orig>0)&(tr.edit>0)].reset_index()
ct=h[h.xml=='trace'].groupby(['source','editor','side']).size().unstack(fill_value=0).reset_index()
u=c.merge(ct,how='left').fillna(0)
u['same_form']=pd.MultiIndex.from_frame(u[['source','editor']]).isin(pd.MultiIndex.from_frame(both[['source','editor']]))
u['trace_any']=(u.orig+u.edit)>0
u['trace_net']=u.edit-u.orig
u['net_mismatch']=u.trace_net!=u.net
out(u[['source','editor','changed','net','orig','edit','trace_net','trace_any','same_form','net_mismatch']],'trace_cells')
print(u.groupby('changed')[['trace_any','same_form','net_mismatch','orig','edit']].sum())
print(u.query('changed==0 and trace_any').source.nunique())
# Extended diagnostic: trace-positive sites among kept, abstaining or predicted-gap positions
for k in ['source','editor']:
    out(u.groupby(k).agg(documents=('changed','size'),changed=('changed','sum'),positive=('net',lambda x:(x>0).sum()),negative=('net',lambda x:(x<0).sum()),zero=('net',lambda x:(x==0).sum()),traced=('trace_any','sum'),same_form=('same_form','sum'),unchanged_traced=('trace_any',lambda x:(x & (u.loc[x.index,'changed']==0)).sum())).reset_index(),'trace_by_'+k)
site=z[z.dataset=='main'].copy()
site['position']=pd.cut(site.sentpos,[0,1,5,10,100000],labels=['1','2-5','6-10','11+'])
out(site.groupby(['form','side','position'],observed=True).size().reset_index(name='n'),'sentence_positions')
# Phrase-level cues, without reclassifying the original algorithm's uncertain sites
possible=e.query("dataset=='main' and raw=='uncertain' and similarity>=.8 and opposite in ['noun','other_pronoun','other_det','proper','NP_like']")
g=possible[~possible.duplicated(['pair','i','j','opposite'],keep=False)]
print('Possible counterpart site disagreements',len(g))
b=possible[possible.method=='SM'].copy()
b['side']=(b.i<0).astype(int);b['idx']=b[['i','j']].max(axis=1)
y=b.merge(site,on=['pair','side','idx'],validate='1:1')
out(y.groupby(['form','side','opposite','dep','headpos']).size().reset_index(name='n'),'counterpart_structure')
# Do not include any non-aggregated writer-level rows or original free text.
for directory in [a.TABLES,a.DESIGN,a.EXTENSION,O/'reports/extension']:
    for p in directory.glob('*.csv'):
        df=pd.read_csv(p).rename(columns={'offset':'model_offset'})
        assert not set(df.columns)&{'essay_id','participant_id','pair_id','text_path','offset','writer'}
        out(df,'original_'+p.stem)
print('verified')

