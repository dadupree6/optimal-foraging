"""Frozen-agent replay. Every routine runs from the project root."""
import numpy as np, pandas as pd
from pathlib import Path
B=24
grid=np.array([1,45,50,75,100,150,200,300,500,800,1200])
g=pd.read_csv('data/stream.csv.gz')
o=pd.read_csv('data/detector.csv')
assert (o.id==np.arange(len(o))).all() and o.margin.std()>0
names=sorted(g.scenario.unique())
groups=[h.iloc[:len(h)//B*B] for _,h in g.groupby('scenario')]
x=pd.concat(groups,ignore_index=True)
I=x.id.values.reshape(-1,B)
Y=x.label.values.reshape(-1,B).astype(bool)
F=np.repeat(np.arange(8),[len(g)//B for g in groups])
P=Y.any(1).astype(int)
C=o.tokens.values[I].cumsum(1); S=o.margin.values[I]
N=len(P); A=np.arange(1,B+1)[None,:]; R=np.arange(N)
first=np.ones_like(Y); linked=Y.copy()
for i in range(1,B):
 same=I[:,i,None]==I[:,:i]
 first[:,i]=~same.any(1)
 linked[:,i]&=~(same&Y[:,:i]).any(1)
pools=[[np.flatnonzero((F==a)&(P==b)) for b in [0,1]] for a in range(8)]
assert all(len(v) for u in pools for v in u)
def cutoff(j):
 # Same training-row criterion and tie handling as the previous experiment.
 q=np.unique(S[F!=j]);q=np.r_[q,q.max()+1];w=0
 for a in range(8):
  if a==j:continue
  for b in [0,1]:
   v=np.sort(S[(F[:,None]==a)&(Y==b)])
   left=np.searchsorted(v,q)/len(v)
   w=w+(left if b==0 else 1-left)
 return q[w.argmax()]
def fields(j):
 flag=S>=cutoff(j);recent=first&flag;act=linked&flag
 lag=C-np.maximum.accumulate(C*recent,axis=1)
 actual=C-np.maximum.accumulate(C*act,axis=1)
 checks=A-np.maximum.accumulate(A*recent,axis=1)
 rewards=act.cumsum(1)
 return dict(gut=lag,true_gut=actual,dry_checks=checks,tokens=C,reward=rewards,
             detected=(rewards>0).astype(int),flagged=np.maximum.accumulate(flag,1).astype(int),
             capped=(np.broadcast_to(A,Y.shape)==B).astype(int))
def stop(lag,h):
 q=lag>=h
 return np.where(q.any(1),q.argmax(1),B-1)
def arm_table(f):
 end=np.stack([stop(f['gut'],h) for h in grid])
 return {k:v[R,end] for k,v in f.items()}
def test(j,table):
 return {k:np.stack([v[:,pool].mean(1) for pool in pools[j]]) for k,v in table.items()}
def mix(v,p):
 return (1-p)*v[0]+p*v[1]
def metrics(tab,p,dry=.5):
 return dict(gut=mix(tab['gut'],dry),true_gut=mix(tab['true_gut'],dry),
             checks=mix(tab['dry_checks'],dry),cap=mix(tab['capped'],dry),
             tokens=mix(tab['tokens'],p),findings=mix(tab['reward'],p),
             recall=tab['detected'][1],fpr=tab['flagged'][0],
             accuracy=p*tab['flagged'][1]+(1-p)*(1-tab['flagged'][0]),
             efficiency=mix(tab['reward'],p)*1e4/(100+mix(tab['tokens'],p)))


# One option under the previous policy processes an alternative lead until GUT >= 50 or exhaustion.
H=2000
def weights(j,held,p):
 w=np.zeros(N)
 scenarios=[j] if held else [k for k in range(8) if k!=j]
 for k in scenarios:
  for z in [0,1]:
   idx=pools[k][z]; w[idx]=(p if z else 1-p)/len(scenarios)/len(idx)
 assert np.isclose(w.sum(),1)
 return w
def alt_dp(f,j,held,p,end,budget):
 # Expected counts in a queue with b remaining units. Each paid prefix can yield findings.
 # Full lead duration d permits a fresh queue with b-d remaining.
 w=weights(j,held,p)
 duration=np.bincount(100+C[R,end],weights=w)
 mask=A<=end[:,None]+1
 prices=(100+C)[mask]
 flag=f['flagged']
 firstseen=np.diff(flag,axis=1,prepend=0)
 additions={'findings':np.diff(f['reward'],axis=1,prepend=0),
   'hit':np.diff(f['detected'],axis=1,prepend=0),'fp':firstseen*(1-P[:,None]),
   'good':firstseen*(2*P[:,None]-1)}
 additions['good'][:,0]+=1-P
 columns=[np.bincount(prices,weights=(w[:,None]*q)[mask],minlength=budget+1) for q in additions.values()]
 new=np.bincount(100+C[:,0],weights=w,minlength=budget+1)
 columns+=[new,np.bincount(100+C[:,0],weights=w*P,minlength=budget+1)]
 total=np.cumsum(np.stack(columns,axis=1),axis=0)
 d=np.flatnonzero(duration);prob=duration[d]
 for b in range(d[0],budget+1):
  total[b]+=prob@total[np.maximum(0,b-d)]
 return total
def play(j,held,p,mm,dp,budget):
 w=weights(j,held,.3)
 left=budget-100-mm['tokens'];assert left.min()>=0
 exp=np.einsum('ijk,j->ik',dp[left],w)
 flag=mm['flagged']
 for i,v in enumerate([mm['reward'],mm['detected'],flag*(1-P),flag==P,np.ones_like(flag),np.broadcast_to(P,flag.shape)]):
  exp[:,i]+=v@w
 findings,hits,fp,good,n,pos=exp.T
 return dict(total=findings,combined_accuracy=good/n,combined_recall=hits/pos,combined_fpr=fp/(n-pos),
             leads=n,positive_leads=pos,hits=hits,false_alarms=fp,correct=good)
def sample(rng,j,shape,levels):
 z=rng.choice(np.delete(np.arange(8),j),size=shape)
 u=rng.random(shape); q=rng.random(shape)
 # flat lookup by scenario and class
 lengths=np.array([len(pool) for item in pools for pool in item])
 lookup=np.concatenate([pool for item in pools for pool in item])
 off=np.cumsum(lengths)-lengths
 for p in levels:
  b=2*z+(u<p)
  ix=lookup[off[b]+(q*lengths[b]).astype(int)]
  assert not (F[ix]==j).any()
  yield ix
def learn(f,j,end,mm):
 rng=np.random.default_rng(3750+j);nr=128;K=len(grid);levels=[.1,.3,.5]
 totals=np.zeros((3,nr,K));actions={}
 for t in range(0,1000,10):
  shape=(nr,10,K)
  ix=next(sample(rng,j,shape,[.3]))
  a=np.arange(K)
  left=H-100-mm['tokens'][a,ix]
  rem=np.stack([left.copy() for _ in levels])
  score=np.stack([mm['reward'][a,ix].copy() for _ in levels])
  while rem.max()>=140:
   for i,z in enumerate(sample(rng,j,shape,levels)):
    v=end[z];d=100+C[z,v]
    enough=rem[i]>=d
    score[i]+=f['reward'][z,v]*enough
    partial=(~enough)&(rem[i]>=140)
    if partial.any():
     r=z[partial];b=rem[i][partial]
     k=(C[r]+100<=b[:,None]).sum(1)
     score[i][partial]+=np.where(k>0,f['reward'][r,k-1],0)
    rem[i]-=d
  totals+=score.sum(2)
  if t+10 in [10,100,1000]:
   # random tie priorities shared within each paired run
   winner=(totals+rng.random((nr,K))*1e-5).argmax(2)
   actions[(t+10)*K]={p:winner[i] for i,p in enumerate(levels)}
 return actions

def replay():
    # Train on seven scenarios and evaluate on the eighth. Keep only the essay's budget.
    rows = []
    for j, scenario in enumerate(names):
        print('Holding out',scenario,flush=True)
        f = fields(j)
        mm = arm_table(f)
        end = stop(f['gut'],50)
        target = metrics(test(j,mm),.3,.3)
        choices = learn(f,j,end,mm)
        for p in (.1,.5):
            dp = alt_dp(f,j,True,p,end,4000)
            scores = play(j,True,p,mm,dp,H)
            for episodes, selected in choices.items():
                for rule, indexes in [('pooled',selected[.3]),('variable',selected[p])]:
                    rows.append(dict(episodes=episodes,prevalence=p,rule=rule,scenario=scenario,
                                     gut=target['gut'][indexes].mean(),
                                     **{k:scores[k][indexes].mean() for k in
                                        ('total','hits','combined_accuracy','leads','false_alarms')}))
    keys = ['episodes','prevalence','rule','scenario']
    result = pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)
    saved = pd.read_csv('data/training.csv').sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(result,saved,rtol=1e-7,atol=1e-9)
    print('Reproduced all',len(result),'training rows.')
if __name__ == '__main__':
    replay()
