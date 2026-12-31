# By: Sameer Ali | Contact: sameer43786@gmail.com
"""Frozen-model budget computation and check against archived first-pair limits."""
from forecast import np,pd,Path,time,json,episode
def check(ok, label):
    if not ok: raise ValueError(label)
def budgets(ctx,W,cfg,seed,actual):
    # One-second ahead, no future counts or targets. Identical noise for
    # both scenarios. The pooled comparator uses 8 x 75 past observations.
    g=np.random.default_rng(seed)
    # Bounded variants only change the next history update. All start
    # with the same eight raw seconds. Use identical noise for each policy.
    obs=actual.reshape(16,75)
    raw=ctx.reshape(16,75,9)
    plans={'Fixed95':np.full((16,75),cfg['fixed']),'Fixed5':np.full((16,75),5)}
    pool=np.quantile(raw[:,:,:8].reshape(16,-1)*4,.95,axis=1,method='higher')
    plans['Pooled95']=np.maximum(1,np.repeat(pool[:,None],75,axis=1))
    noise=g.normal(size=(16,75*64))
    saved={};times={}
    for policy,extra in [('Flow95',None),('Bound0',0),('Bound1',1)]:
        history=raw[0,:,:8].copy()*4
        caps=[];draws=[];inputs=[];elapsed=[]
        for i in range(16):
            start=time.perf_counter()
            f=np.column_stack([history/4,raw[i,:,8]])
            if extra is None:check(np.array_equal(f,raw[i]),'history alignment')
            inputs.append(f)
            x=np.repeat(f,64,axis=0);z=noise[i].copy()
            for j in range(8):
                hidden=np.tanh(np.column_stack([x,np.full(len(x),j/8),z])@W[0]+W[1])
                z+=((hidden@W[2]+W[3]).ravel())/8
            arr=np.clip(4*z.reshape(75,64),0,100)
            check(np.isfinite(arr).all(),'draws')
            cap=np.clip(np.ceil(np.quantile(arr,.95,axis=1)+cfg['offset']),1,100).astype(int)
            draws.append(arr);caps.append(cap)
            # Update after the forecast. Never clip demand or requests in AMPL.
            update=obs[i] if extra is None else np.minimum(obs[i],cap+extra)
            history=np.column_stack([history[:,1:],update])
            elapsed.append(time.perf_counter()-start)
        plans[policy]=np.array(caps)
        saved['draws_'+policy]=np.array(draws)
        saved['features_'+policy]=np.array(inputs)
        times[policy]=elapsed
    for p in ('Bound0','Bound1'):
        check(np.array_equal(plans[p][0],plans['Flow95'][0]),'initial budget')
    return {k:v.astype(int).reshape(16,3,25) for k,v in plans.items()},saved,times

def validate(full=False):
    # Replicate a deterministic selection by default, or all primary laboratory runs.
    d=Path('inputs')
    cfg=json.loads((d/'config.json').read_text())
    with np.load(d/'model.npz',allow_pickle=False) as m:
        W=[m[f'arr_{i}'] for i in range(4)]
    windows=pd.read_csv(d/'windows.csv',float_precision='round_trip')
    ref=pd.read_csv(d/'lab.csv').set_index(['seed','arm','policy','second']).sort_index()
    count=0
    for ix,w in windows.groupby('index'):
        if not full and ix not in (0,38): continue
        x=w.sort_values('second').x_secondary.to_numpy()
        for j in range(3 if full else 1):
            seed=32000+10*ix+j
            for arm,event in [('clean','clean'),('base','attack'),('burst','burst')]:
                ctx,y,_=episode(seed,x,event,1.,18)
                plans,_,_=budgets(ctx,W,cfg,seed+30000,y)
                for name,limits in plans.items():
                    orig=ref.loc[(seed,arm,name)].loc[12:23]
                    np.testing.assert_array_equal(orig.pair_cap,limits[4:,0,0])
                    count+=12
        if full: print(f'{100*(ix+1)/39:.1f}% | history replay',flush=True)
    print('First-pair limit checks passed:',count)
