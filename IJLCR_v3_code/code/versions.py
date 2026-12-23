from base import *
from itertools import combinations
from duplicates import candidates,thresholds
x,p,_,hits=f.inputs()
d=p[p.group==s.SELF].copy().reset_index(drop=True)
h=hits[hits.group==s.SELF]
z=h.groupby(['version','pair_id','entry']).size().unstack(fill_value=0)
u,v=[z.loc[k].reindex(index=d.pair_id,columns=forms,fill_value=0).reset_index(drop=True) for k in ['ORIG','EDIT']]
assert (u.sum(axis=1)==d.n_orig).all() and (v.sum(axis=1)==d.n_edit).all()
out([dict(form=k,original=u[k].sum(),edited=v[k].sum(),net=(v[k]-u[k]).sum(),mean_orig=(u[k]/d.words_orig).mean()*1000,mean_edit=(v[k]/d.words_edit).mean()*1000,pooled_orig=u[k].sum()/d.words_orig.sum()*1000,pooled_edit=v[k].sum()/d.words_edit.sum()*1000,up=(u[k]<v[k]).sum(),down=(u[k]>v[k]).sum(),same=(u[k]==v[k]).sum(),changed_writers=d.loc[u[k]!=v[k],pid].nunique(),any_writers=d.loc[u[k]+v[k]>0,pid].nunique()) for k in forms],'forms')
a.save(pd.concat([d[['pair_id','direction','pattern','changed']],u.add_prefix('orig_'),v.add_prefix('edit_')],axis=1),P/'vectors.csv')
groups={'total':forms,**{k:[k] for k in forms},**al.plan['forms'],'singular':s.sing,'plural':s.plural}
props={'singular_pct':(s.sing,forms),'plural_pct':(s.plural,forms),'I_pct':(['i'],['i','we']),'my_pct':(['my'],['my','our'])}
def measure(t,words):
    rate=np.column_stack([1000*t[kk].sum(axis=1)/words for kk in groups.values()])
    num=np.column_stack([t[k].sum(axis=1)*100 for k,_ in props.values()])
    den=np.column_stack([t[k].sum(axis=1) for _,k in props.values()])
    return np.c_[rate,num],np.c_[np.ones_like(rate),den]
num,den=[np.stack(m,axis=-1) for m in zip(measure(u,d.words_orig),measure(v,d.words_edit))]
names=list(groups)+list(props)
results=[];contrasts=[];ranks=[];rob=[]
def store(table,base,arr):
    for k,m in enumerate(names[:arr.shape[1]]):
        zz=arr[:,k,:]
        vals=np.c_[zz,zz[:,1]-zz[:,0]]
        low,hi=s.ci(vals[1:])
        row=dict(**base,measure=m,valid=np.isfinite(vals[1:,2]).sum())
        for j,key in enumerate(['orig','edit','delta']):
            row.update({key:vals[0,j],key+'_lo':low[j],key+'_hi':hi[j]})
        if table is contrasts:row['reversal']=bool(vals[0,0]*vals[0,1]<0)
        table.append(row)
same=d.groupby(pid).editor.transform('nunique')==1
samples={'all':d,'same_editor':d[same],'E3_both':d[same & (d.editor=='E3')],'E3_any':d[d.editor=='E3'],'switched':d[~same]}
samples.update({'pattern_'+str(i+1):g for i,(_,g) in enumerate(d.groupby('pattern'))})
for tag,g in samples.items():
    w=g.groupby(pid).agg(pattern=('pattern','first'),level=('proficiency','first'))
    ix=s.index_boot(w)
    weights=np.vstack([np.ones(len(w)),np.array([np.bincount(row,minlength=len(w)) for row in ix])])
    def vals(b):
        wt=weights[:,w.index.get_indexer(b[pid])]
        with np.errstate(invalid='ignore',divide='ignore'):
            return ((wt@num[b.index].reshape(len(b),-1))/(wt@den[b.index].reshape(len(b),-1))).reshape(len(weights),-1,2)
    def emit(col,key,b):
        y=vals(b)
        store(results,dict(sample=tag,split=col,cell=key,writers=b[pid].nunique(),pairs=len(b)),y)
        return y
    emit('overall','all',g)
    for col in ('topic','proficiency','country'):
        levels={key:emit(col,key,b) for key,b in g.groupby(col)}
        if len(levels)<2:continue
        for k,m in enumerate(names):
            orders=[' > '.join(sorted(levels,key=lambda z:-levels[z][0,k,i])) for i in (0,1)]
            ranks.append(dict(sample=tag,split=col,measure=m,orig_order=orders[0],edit_order=orders[1],changed=orders[0]!=orders[1],ties=any(len(set(y[0,k,i] for y in levels.values()))<len(levels) for i in (0,1))))
        for l,r in combinations(levels,2):
            if col=='topic' and tag=='E3_any':continue
            sub=g[g[col].isin([l,r])]
            store(contrasts,dict(sample=tag,split=col,contrast=r+' - '+l,writers=sub[pid].nunique(),pairs=len(sub)),levels[r]-levels[l])
    if tag in ['all','same_editor','E3_both']:
        X=np.asarray(s.dmatrix('C(level)+C(pattern)',w,eval_env=-1))
        Y=(num[g.index,:len(groups)].reshape(len(w),2,-1).mean(axis=1))
        def fit(j):
            b,_,rank,_=np.linalg.lstsq(X[j],Y[j],rcond=None)
            return b[1:4] if rank==X.shape[1] else np.full_like(b[1:4],np.nan)
        coef=np.stack([fit(j) for j in [np.arange(len(w)),*ix]]).reshape(len(ix)+1,3,-1,2)
        for i,k in enumerate(s.L[1:]):
            store(contrasts,dict(sample=tag,split='adjusted_band',contrast=k+' - A2',writers=len(w),pairs=len(g)),coef[:,i])
    rob.append(dict(sample=tag,pattern='|'.join(sorted(g.pattern.unique())),writers=len(w),pairs=len(g),changed=g.changed.sum(),net=(g.n_edit-g.n_orig).sum(),det_net=(v.loc[g.index,['my','our']]-u.loc[g.index,['my','our']]).sum().sum(),delta=g.delta_rate.mean()))
sim=pd.read_csv(P/'similarity.csv')
for cut in thresholds:
    hit=candidates(sim,cut);sub=d[~d[pid].isin(set(hit.left)|set(hit.right))]

    rob.append({**s.primary(sub,'drop_candidates_'+str(cut)),'writers':sub[pid].nunique(),'changed':sub.changed.sum(),'net':(sub.n_edit-sub.n_orig).sum(),'det_net':(v.loc[sub.index,['my','our']]-u.loc[sub.index,['my','our']]).sum().sum(),'delta':sub.delta_rate.mean()})
out(results,'version_means');out(contrasts,'version_contrasts');out(ranks,'rankings');out(rob,'robustness')
print('version tables ready')

