# By: Sameer Ali | Contact: sameer43786@gmail.com
"""Recreate the benign training and calibration windows from the supplied UCC archive."""
from forecast import np,pd,Path,episode,json
from history import check
import csv,io,os,zipfile,datetime,tempfile
root=Path(__file__).resolve().parent
os.chdir(root)

def recordings(index):
    source=Path(os.environ.get('UCC_ZIP','data/UCC.zip'))
    if not source.is_file():raise FileNotFoundError('Place the UCC trace archive in data/UCC.zip or set UCC_ZIP.')
    expected={row['id']:row for row in csv.DictReader(Path(index).read_text().splitlines())}
    seen=set()
    with zipfile.ZipFile(source) as archive:
        for path in sorted(archive.namelist()):
            k=Path(path).stem
            if k not in expected or '__' in path: continue
            check(k not in seen,'Duplicate recording: '+k)
            seen.add(k)
            row=expected[k];d={}
            with archive.open(path) as f:
                for a in csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig')):
                    try:
                        t=datetime.datetime.strptime(a['Timestamp'],'%Y.%m.%d_%H.%M.%S')
                        v=float(a['DL_bitrate'])
                    except ValueError:continue
                    if v>=0 and np.isfinite(v):d.setdefault(t,[]).append(v)
            buf=[];last=None
            for t in sorted(d):
                gap=0 if last is None else int((t-last).total_seconds())
                if gap>3:buf=[]
                elif gap>1:buf.extend([buf[-1]]*(gap-1))
                buf.append(float(np.mean(d[t])));last=t
                if len(buf)>=24:break
            check(len(buf)>=24,k+' short trace')
            check(str(last-datetime.timedelta(seconds=len(buf)-1))==row['start'],'window start '+k)
            yield k,row['role'],np.log1p(buf[:24])
    check(seen==set(expected),'Missing UCC recordings: '+str(sorted(set(expected)-seen)))

def train():
    Path('work').mkdir(exist_ok=True)
    run=Path(tempfile.mkdtemp(dir='work',prefix='fit_'))
    raw=sorted(recordings('inputs/stage4_split.csv'))
    scale=np.quantile(np.concatenate([v for _,r,v in raw if r=='fit']),.95)
    data=[(k,r,np.clip(v/scale,0,1)) for k,r,v in raw]
    print('Training output',run,flush=True)
    def stack(which):
        pairs=[episode(3000+i,x,"clean",1.,18)[:2] for i,(_,r,x) in enumerate(data) if r==which]
        return [np.concatenate(v) for v in zip(*pairs)]
    X,Y=stack('fit');Y=Y/4
    C,D=stack('cal')
    check(len(Y)==58800 and len(D)==14400,'feature count')
    np.savez_compressed(run/'training.npz',X=X,Y=Y,C=C,D=D)
    g=np.random.default_rng(42)
    W=[g.normal(size=(11,48))*.25,np.zeros(48),g.normal(size=(48,1))*.12,np.zeros(1)]
    m=[np.zeros_like(w) for w in W];v=[w.copy() for w in m]
    def forward(x,t,z):
        a=np.column_stack([x,t,z]);h=np.tanh(a@W[0]+W[1])
        return a,h,(h@W[2]+W[3]).ravel()
    loss=[]
    for i in range(1,401):
        ix=g.integers(len(Y),size=512);y=Y[ix];z=g.normal(size=len(ix));t=g.random(len(ix))
        a,h,p=forward(X[ix],t,z*(1-t)+t*y)
        err=p-(y-z);loss.append(float(np.mean(err**2)));dy=2*err[:,None]/len(ix)
        dh=(dy@W[2].T)*(1-h*h)
        for j,d in enumerate([a.T@dh,dh.sum(0),h.T@dy,dy.sum(0)]):
            m[j]=.9*m[j]+.1*d;v[j]=.999*v[j]+.001*d*d
            W[j]-=.003*(m[j]/(1-.9**i))/(np.sqrt(v[j]/(1-.999**i))+1e-8)
        if i%100==0:print(f"{i/4:.0f}% of Adam steps complete",flush=True)
    check(np.isfinite(loss).all(),'loss')
    np.savez(run/'model.npz',*W,scale=scale,loss=loss)
    def draw(x,seed):
        # 64 samples per pair, eight integration steps and bounded count support.
        genrng=np.random.default_rng(seed);batch=[]
        for start in range(0,len(x),256):
            f=np.repeat(x[start:start+256],64,axis=0);z=genrng.normal(size=len(f))
            for j in range(8):z+=forward(f,np.full(len(f),j/8),z)[2]/8
            batch.append(np.clip(4*z.reshape(-1,64),0,100))
        samples=np.vstack(batch)
        check(np.isfinite(samples).all(),'draws')
        return samples,np.quantile(samples,.95,axis=1)
    samples,p=draw(C,7);np.save(run/'calibration_draws.npy',samples)
    offset=float(np.quantile(D-p,.95,method='higher'))
    fixed=int(max(1,np.quantile(D,.95,method='higher')))
    observed=dict(offset=offset,fixed=fixed,scale=scale)
    (run/'calibration.json').write_text(json.dumps(observed,indent=2))
    cfg=json.loads(Path('inputs/config.json').read_text())
    for k,v in observed.items():np.testing.assert_allclose(v,cfg[k],atol=1e-7,rtol=1e-7)
    with np.load('inputs/model.npz',allow_pickle=False) as ref:
        for i,w in enumerate(W):np.testing.assert_allclose(w,ref['arr_'+str(i)],atol=1e-6,rtol=1e-6)
    np.testing.assert_allclose(loss,pd.read_csv('inputs/stage4_loss.csv').mse,atol=1e-6,rtol=1e-6)
    print('PASS | fitted parameters and calibration match the supplied checkpoint')
if __name__=='__main__':train()
