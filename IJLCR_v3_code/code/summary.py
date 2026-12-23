from base import *
from sites import cuts,windows
z=pd.read_pickle(P/'sites.pkl');e=pd.read_pickle(P/'events.pkl')
v=pd.read_csv(P/'vectors.csv').set_index('pair_id')
cal=pd.read_csv(a.WORK/'calibration_details.csv')
out(cal,'calibration_cells')
out(cal.groupby('editor')[['before','after','net','gain','loss','changed']+['delta_'+k for k in forms]].sum().reset_index(),'calibration_editors')
assert len(z)==3955+963
def table(g,keys,name):
    return out(g.groupby(keys,dropna=False).size().reset_index(name='n'),name)
main=z.query("dataset=='main'")
table(main,['form','side','pos','dep','role','headpos','initial'],'syntax')
table(main,['form','side','role'],'roles')
poss=main[main.form.isin(['my','our'])]
table(poss,['form','side','dep','headpos','noun'],'possessives')
heads=[]
for scope,g in [('all',main),*main.groupby('topic')]:
    for kind,q in [('noun',g[g.noun]),('left',g),('right',g)]:
        q=q.copy()
        q['item']=q.lemma if kind=='noun' else q[kind].map(lambda l:(l[-1] if kind=='left' else l[0]) if l else '')
        q=q[q['item'].str.fullmatch('[a-z]{2,20}') & q.form.isin(['my','our'])]
        for (form,word),b in q.groupby(['form','item']):
            if b.writer.nunique()<5:continue
            # Never release names, by keeping only noun lemmas and repeated neighbor words appearing as common noun heads.
            if kind!='noun' and not word in set(main[main.noun].lemma):continue
            n0=(b.side==0).sum();n1=len(b)-n0
            heads.append(dict(scope=scope,form=form,relation=kind,lemma=word,writers=b.writer.nunique(),orig=n0,edit=n1,net=n1-n0))
out(heads,'associates')
agg=[];balance=[];coverage=[];cx=[];scores=[];ops=[];possible=[];calops=[];pairdata=[];sub=[];failure=[];struc=[];sources=[]
for cut in cuts:
    E=e.copy()
    E['op']=E.raw.where(E.similarity>=cut,'uncertain')
    ids=['pair','i','j','op','opposite']
    both=E.duplicated(ids,keep=False)&E.method.eq('SM')&E.op.ne('uncertain')
    E=pd.concat([E,E[both].assign(method='BOTH')],ignore_index=True)
    for (dataset,method),r in E.groupby(['dataset','method']):
        meta=dict(method=method,cut=cut)
        parts=[]
        for side,(off,col) in enumerate([('i','old'),('j','new')]):
            u=r[r[off]>=0][['pair',off,'op','opposite','similarity','raw']].rename(columns={off:'idx'}).assign(side=side)
            parts.append(u)
        g=z[z.dataset==dataset].merge(pd.concat(parts),on=['pair','idx','side'],how='left',validate='1:1')
        if method!='BOTH':assert g.op.notna().all()
        g['op']=g.op.fillna('uncertain')
        g['output']=g.op.replace({'insert':'gap','delete':'gap','sub':'substitution'})
        if dataset=='cal':
            for side,block in [('all',g),('orig',g[g.side==0]),('edit',g[g.side==1])]:
                for mode in ['strict','decided']:
                    u=block if mode=='strict' else block[block.output!='uncertain']
                    cf=al.confusion(u)
                    scores.append(dict(**meta,side=side,mode=mode,total=len(block),abstained=(block.output=='uncertain').sum(),abstention_share=(block.output=='uncertain').mean(),abstained_trace=((block.output=='uncertain')&(block.xml=='trace')).sum(),miss_share=1-cf['recall'],false_share=1-cf['precision'],**cf))
            if cut==.58:
                for src,b in g.groupby('writer'):
                    sources.append(dict(method=method,source=src,**al.confusion(b)))
                for editor,b in g.groupby('editor'):
                    det=b[b.form.isin(['my','our'])]
                    eq=r[(r.editor==editor)&(r.op=='same')&r.old.isin(['my','our'])]
                    calops.append(dict(method=method,editor=editor,insertions=(b.op=='insert').sum(),deletions=(b.op=='delete').sum(),sub_sites=(b.op=='sub').sum(),uncertain=(b.op=='uncertain').sum(),det_insert=(det.op=='insert').sum(),det_delete=(det.op=='delete').sum(),det_orig_noun=((det.side==0)&det.noun).sum(),det_edit_noun=((det.side==1)&det.noun).sum(),det_retained=len(eq),det_window3=eq.win3.sum(),det_lemma_change=eq.lemma_diff.sum(),det_dep_change=eq.dep_diff.sum()))
            continue
        if cut==.58:
            for (op,side,form,role,pos,dep,hp),b in g.groupby(['op','side','form','role','pos','dep','headpos']):
                struc.append(dict(method=method,op=op,side=side,form=form,role=role,pos=pos,dep=dep,headpos=hp,n=len(b),noun=b.noun.sum()))
            if method!='BOTH':
                uncertain=g[g.op=='uncertain'].copy()
                uncertain['reason']=np.select([uncertain.similarity==0,uncertain.similarity<cut,uncertain.opposite.isin(['other_pronoun','other_det','NP_like','noun','proper'])],['zero_or_unmatched','below_cut','possible_counterpart'],default='other_complex')
                for (side,reason),b in uncertain.groupby(['side','reason']):failure.append(dict(method=method,side=side,reason=reason,n=len(b)))
                u=uncertain[uncertain.reason=='possible_counterpart']
                for (k,side,opp),b in u.groupby(['form','side','opposite']):possible.append(dict(method=method,form=k,side=side,opposite=opp,n=len(b),pairs=b.pair.nunique()))
        eq=r[r.op=='same']
        for k,b in [('all',eq),*eq.groupby('old')]:
            cx.append(dict(**meta,form=k,retained=len(b),**{col:int(b[col].sum()) for col in ['win1','win3','win5','head_diff','lemma_diff','role_diff','dep_diff','pos_diff','initial_diff']}))
        for (op,old,new),b in r[r.op!='uncertain'].groupby(['op','old','new']):
            sub.append(dict(**meta,op=op,old=old,new=new,n=len(b)))
        for k in forms:
            b=g[g.form==k]
            def n(side,op):return int(((b.side==side)&(b.op==op)).sum())
            delta=len(b[b.side==1])-len(b[b.side==0])
            known=n(1,'insert')+n(1,'sub')-n(0,'delete')-n(0,'sub')
            amb=n(1,'uncertain')-n(0,'uncertain')
            assert delta==known+amb and delta==v['edit_'+k].sum()-v['orig_'+k].sum()
            balance.append(dict(**meta,form=k,retained=n(0,'same'),added=n(1,'insert'),deleted=n(0,'delete'),sub_in=n(1,'sub'),sub_out=n(0,'sub'),unresolved_old=n(0,'uncertain'),unresolved_new=n(1,'uncertain'),resolved_net=known,unresolved_net=amb,net=delta,residual=delta-known-amb))
        q=r[r.op=='sub']
        agg.append(dict(**meta,retained=len(eq),insertions=(r.op=='insert').sum(),deletions=(r.op=='delete').sum(),substitutions=len(q),number_switch=((q.old!='')&(q.new!='')&(q.old.isin(s.sing)!=q.new.isin(s.sing))).sum(),unresolved_old=((g.side==0)&(g.op=='uncertain')).sum(),unresolved_new=((g.side==1)&(g.op=='uncertain')).sum()))
        # vector changes and local changes have different denominators
        q=pd.DataFrame(index=v.index)
        q['direction']=v.direction
        q['different_forms']=(v[[f'edit_{k}' for k in forms]].values-v[[f'orig_{k}' for k in forms]].values>0).any(axis=1)&(v[[f'edit_{k}' for k in forms]].values-v[[f'orig_{k}' for k in forms]].values<0).any(axis=1)
        for col,sel in [('op',g.op.isin(['insert','delete','sub'])),('unresolved',g.op=='uncertain')]:q[col]=q.index.isin(g.loc[sel,'pair'])
        change=g[g.op.isin(['insert','delete'])].groupby(['pair','form']).side.nunique()
        q['same_form_cancel']=q.index.isin(change[change==2].index.get_level_values(0))
        for w in windows:
            q['window'+str(w)]=q.index.isin(eq.loc[eq['win'+str(w)]==1,'pair'])
            q['local'+str(w)]=q.op|q['window'+str(w)]
        if cut==.58:pairdata.append(q.reset_index().assign(method=method))
        for scope,b in [('all',q),('unchanged',q[v.changed==0]),('changed',q[v.changed==1]),('mix_only',q[v.direction=='composition'])]:
            coverage.append(dict(**meta,scope=scope,pairs=len(b),**b.drop(columns='direction').sum().to_dict(),op_and_uncertain=(b.op&b.unresolved).sum(),only_uncertain=(~b.op&~b.window3&b.unresolved).sum()))
out(agg,'operations');out(balance,'balance');out(cx,'context');out(coverage,'cancellation');out(calops,'editor_operations');out(possible,'possible_substitutions');out(struc,'site_structure');out(sub,'operation_forms');out(failure,'unresolved');out(sources,'validation_by_source')
a.save(pd.concat(pairdata),P/'paired_changes.csv')
validation=out(scores,'validation')
ref=pd.read_csv(a.EXTENSION/'validation.csv')
check=validation[validation.method=='SM'].merge(ref,on=['cut','mode','side'],validate='1:1')
for col in ['tp','fn','fp','tn','abstained','abstained_trace']:assert (check[col+'_x']==check[col+'_y']).all()
assert len(check)==18
print('Word cross-check passed')
