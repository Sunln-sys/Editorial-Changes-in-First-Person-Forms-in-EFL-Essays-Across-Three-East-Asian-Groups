from base import *
import unicodedata,re,itertools
def clean(txt):
    return ' '.join(''.join(' ' if unicodedata.category(c).startswith('P') else c for c in unicodedata.normalize('NFKC',txt).casefold()).split())
def prep(seq):
    d={}
    for i,c in enumerate(seq):d[c]=d.get(c,0)|(1<<i)
    return seq,d
def ratio(a,b):
    # Exact length-normalized LCS (bit-parallel recurrence)
    seq,_=a; v,d=b; q=0
    for c in seq:
        x=d.get(c,0)|q
        q=x&~(x-((q<<1)|1))
    return 2*q.bit_count()/(len(seq)+len(v))
def gram(w,k):return set(zip(*(w[i:] for i in range(k))))
def jac(a,b):
    k=len(a&b)
    return k/(len(a)+len(b)-k)
def candidates(z,t):
    return z[(z.char>=t)|(z.word>=t)|(z.J3>=t-.2)|(z.J5>=t-.3)]
thresholds=[.7,.8,.9]
if __name__=='__main__':
    x=a.validate(a.read_master())
    q={};norm=[]
    for r in x.itertuples():
        c=clean(a.content(r.text_path));w=c.split()
        norm.append(c)
        q[r.pair_id]=(prep(c),prep(w),gram(w,3),gram(w,5))
    print('raw & clean duplicates',x.digest.duplicated().sum(),len(norm)-len(set(norm)))
    rows=[]
    for topic,g in x.groupby('topic'):
        for i,j in itertools.combinations(g.itertuples(),2):
            u,v=q[i.pair_id],q[j.pair_id]
            k=sum(t.country=='KOR' and t.proficiency=='A2' for t in (i,j))
            rows.append(dict(topic=topic,left=i.participant_id,right=j.participant_id,KOR_A2=k,char=ratio(u[0],v[0]),word=ratio(u[1],v[1]),J3=jac(u[2],v[2]),J5=jac(u[3],v[3])))
    z=pd.DataFrame(rows)
    assert len(z)==14280
    a.save(z,P/'similarity.csv')
    rows=[]
    for scope,g in [('all',z),('KOR_A2_within',z[z.KOR_A2==2]),('KOR_A2_either',z[z.KOR_A2>0])]:
        for prompt,b in [('all',g),*g.groupby('topic')]:
            for t in thresholds:
                hit=candidates(b,t)
                rows.append(dict(scope=scope,prompt=prompt,comparisons=len(b),threshold=t,flagged=len(hit),writers=len(set(hit.left)|set(hit.right)),**{col+'_max':b[col].max() for col in ('char','word','J3','J5')}))
    print(out(rows,'duplicates').query("prompt=='all'").to_string(index=False))
