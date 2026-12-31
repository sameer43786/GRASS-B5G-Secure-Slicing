# By: Sameer Ali | Contact: sameer43786@gmail.com
"""Verify the trace extraction using the source laboratory CSV files."""
from forecast import np,pd,Path,json
from history import check
import hashlib,csv,io,zipfile,os
os.chdir(Path(__file__).resolve().parent)
def external(scale):
    raw=Path('data/BubbleRAN.zip')
    def kbps(v):
        # Source is bps with decimal SI suffixes. UCC inputs use kbit/s.
        v=v.strip()
        m={'k':1e3,'K':1e3,'M':1e6,'G':1e9}.get(v[-1],1.)
        value=float(v[:-1] if m>1 else v)*m/1000
        check(np.isfinite(value) and value>=0,'rate')
        return value
    audit=[];series=[];seen={};windows=[]
    with zipfile.ZipFile(raw) as z:
        for name in sorted(i for i in z.namelist() if i.endswith('.csv')):
            with z.open(name) as f:
                rates=[r['dl_bitrate'] for r in csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig'))]
            # One fixed central window per source file. The first 120 rows
            # are exclusively a scale reference for a secondary sensitivity run.
            start=(len(rates)-24)//2
            check(start>=120,'overlap with reference prefix')
            y=np.array([kbps(v) for v in rates[start:start+24]])
            digest=hashlib.sha256(y.astype('<f8').tobytes()).hexdigest()
            duplicate=digest in seen
            audit.append(dict(file=name,n=len(rates),first_zero_based=start,hash=digest,duplicate_of=seen.get(digest,'')))
            if duplicate:continue
            seen[digest]=name
            pre=np.array([kbps(v) for v in rates[:120]])
            x=np.clip(np.log1p(y)/scale,0,1)
            # Secondary normalization changes the input scale only, never weights.
            scale2=max(1.,float(np.quantile(np.log1p(pre),.95)))
            alt=np.clip(np.log1p(y)/scale2,0,1)
            idx=len(series);series.append((name,x,alt))
            for t in range(24):
                windows.append(dict(index=idx,file=name,second=t,kbps=y[t],original_scale=scale,x=x[t],prefix_scale=scale2,x_secondary=alt[t]))
    Path('work').mkdir(exist_ok=True)
    pd.DataFrame(audit).to_csv('work/windows_audit.csv',index=False)
    check(len(audit)==41 and len(series)==39,'window count')
    pd.testing.assert_frame_equal(pd.DataFrame(windows),pd.read_csv('inputs/windows.csv'),rtol=1e-9,atol=1e-10)
    print('PASS | 41 laboratory sources, 39 unique windows')
if __name__=='__main__': external(json.loads(Path('inputs/config.json').read_text())['scale'])
