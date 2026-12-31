# By: Sameer Ali | Contact: sameer43786@gmail.com
"""Paired, post hoc forecast diagnostic. Run from this directory. No solver required."""
import os
for v in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[v]='1'
from pathlib import Path
import numpy as np, pandas as pd, json, time
import generate_experiment as gen
def tensor(a,field):
    return np.array([[[a[field][u][s][r] for r in a['RESOURCES']] for s in a['SLICES']] for u in a['USERS']],dtype=int)
def episode(seed,x,event,load,capacity):
    # 100 users, 3 slices, 25 resources. BubbleRAN provides the exogenous activity proxy.
    # Pre-draw on/off uniforms independently of attack labels. During the
    # event all 20 simulated attackers remain active. The controller sees
    # eligible requests, excluding synthetic risk and any ground truth.
    g=np.random.default_rng(seed+8181)
    active=g.random((24,100))<np.minimum(1,load*(.35+.60*x[:,None]))
    risk=np.zeros(100);last=np.zeros((100,3,25),int);counts=[];cases=[]
    for t in range(24):
        on=bool(event=="attack" and 12<=t<24)
        a,_=gen.make_instance(100,3,25,seed,.2 if on else 0.,10,.60,.90,t+1,attack_active=on,security_mode='dynamic_hard')
        for i,u in enumerate(a['USERS']):
            if not active[t,i] and not a['malicious'][u]:
                for s in a['SLICES']:
                    a['demand'][u][s]=0
                    a['request_allowed'][u][s]={r:0 for r in a['RESOURCES']}
        # Vary capacity in the actual AMPL input, independent of forecast noise.
        a['capacity']={r:capacity for r in a['RESOURCES']}
        a['meta'].update(activation_multiplier=load,capacity_units=capacity,scenario=event)
        if event=='burst' and t>=12:
            # Ten legitimate requests converge on the first resource. All
            # other users keep exactly their clean requests and activations.
            for u in a['USERS'][:10]:
                sl=a['SLICES'][0]
                a['demand'][u][sl]=1
                a['request_allowed'][u][sl]={r:int(r==a['RESOURCES'][0]) for r in a['RESOURCES']}
        now=tensor(a,'request_allowed')
        # Persistence baseline: Jaccard overlap, zero for two empty sets.
        score=(now&last).sum((1,2))/np.maximum(1,(now|last).sum((1,2)))
        risk=.9*risk+.1*score
        for i,u in enumerate(a['USERS']):
            a['instant_risk'][u]=float(score[i]);a['risk_score'][u]=float(risk[i]);a['risk_flag'][u]=int(risk[i]>=.60)
        counts.append(now.sum(0).reshape(-1));last=now
        if t>=8:cases.append(a)
    c=np.array(counts)
    f=np.stack([c[i:i+16]/4 for i in range(8)]+[np.broadcast_to(x[7:23,None],(16,75))],-1)
    return f.reshape(-1,9),c[8:].ravel(),cases

def run():
    # Use the frozen model and original forecast noise. Never tune on test observations.
    d=Path('inputs')
    with np.load(d/'model.npz',allow_pickle=False) as m:
        W,b,U,v=[m[f'arr_{i}'] for i in range(4)]
    offset=json.loads((d/'config.json').read_text())['offset']
    windows=pd.read_csv(d/'windows.csv',float_precision='round_trip')
    ref=pd.read_csv(d/'lab.csv').set_index(['seed','arm','policy','second']).sort_index()
    out=[]; last=time.monotonic(); k=0
    for ix,w in windows.groupby('index'):
        x=w.sort_values('second').x_secondary.to_numpy()
        for j in range(3):
            seed=32000+10*ix+j
            for arm,event in [('clean','clean'),('base','attack'),('burst','burst')]:
                ctx,y,_=episode(seed,x,event,1.,18)
                ctx=ctx.reshape(16,75,9)[4:12]
                y=y.reshape(16,75)[4:12]
                hist=4*ctx[:,:,:8]
                # Empirical upper quantile using all pairs and separately for each pair.
                pooled=np.quantile(hist.reshape(8,600),.95,method='higher',axis=1)[:,None]
                single=np.quantile(hist,.95,method='higher',axis=2)
                z=np.random.default_rng(seed+30000).normal(size=(16,75*64))[4:12].reshape(-1).copy()
                c=np.repeat(ctx.reshape(-1,9),64,axis=0)
                for step in range(8):
                    h=np.tanh(np.column_stack([c,np.full(len(z),step/8),z])@W+b)
                    z+=((h@U+v).ravel())/8
                q=np.quantile(np.clip(4*z.reshape(8,75,64),0,100),.95,axis=2)
                # Compare archived deployed limits and first-pair counts before scoring raw quantiles.
                for p,cap in [('Flow95',np.clip(np.ceil(q+offset),1,100)),('Pooled95',np.maximum(1,pooled))]:
                    orig=ref.loc[(seed,arm,p)].loc[12:19]
                    np.testing.assert_array_equal(orig.pair_requests,y[:,0])
                    np.testing.assert_array_equal(orig.pair_cap,cap[:,0])
                for name,pred in [('CFM',q),('Pooled95',pooled),('Pair95',single)]:
                    # Pinball loss in requests. Overprediction costs 0.05, underprediction 0.95.
                    err=y-pred
                    loss=np.maximum(.95*err,-.05*err)
                    out.append([ix,w.file.iloc[0].split('/')[2],seed,arm,name,err.size,loss.mean(),(err<=0).mean()])
                k+=1
                if time.monotonic()-last>=30 or k in [1,351]:
                    print(f'{100*k/351:.1f}% | {k}/351 episodes',flush=True);last=time.monotonic()
    t=pd.DataFrame(out,columns=['window','family','seed','arm','predictor','n','loss','coverage'])
    assert len(t)==1053 and t.family.nunique()==9
    t.to_csv('forecast_by_episode.csv',index=False)
    m=t.groupby(['arm','predictor','family'])[['loss','coverage']].mean().groupby(level=[0,1]).mean()
    m.to_csv('forecast_summary.csv')
    print(m)
if __name__=='__main__': run()
