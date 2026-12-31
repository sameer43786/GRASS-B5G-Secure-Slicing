# By: Sameer Ali | Contact: sameer43786@gmail.com
"""Run the GRASS review analysis from frozen model and allocation logs."""
import os,sys,hashlib,argparse
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
import forecast,history
import pandas as pd,numpy as np
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--quick',action='store_true',help='Use saved forecast losses instead of replaying CFM.')
parser.add_argument('--all-history',action='store_true',help='Validate six policies on every diagnostic episode.')
args=parser.parse_args()
if not __debug__: raise RuntimeError('Use regular Python without -O to enable audit checks.')
for entry in Path('SHA256SUMS').read_text().splitlines():
    sha,name=entry.split('  ',1)
    if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=sha: raise ValueError('File changed: '+name)
print('Integrity checks passed. Validating allocations.',flush=True)
p=Path('inputs')
d=pd.read_csv(p/'policies.csv')
assert len(d)==144672 and d.key.nunique()==13152 and not d.duplicated(['key','policy']).any() and d.policy.nunique()==11
assert (d.gap==0).all() and (d.grants==d.hits+d.legit).all()
assert d.groupby('key')[['demand','targets','flagged','pair_requests']].nunique().max().max()==1
a=d.pivot(index='key',columns='policy',values='objective')
assert (np.diff(a[['Fixed'+str(i) for i in range(3,9)]+['NoC14']],axis=1)>=-1e-5).all()
w=d[d.second.between(12,19)]
print('flags',w.flagged.max())
print(w.groupby(['dataset','arm']).size())
c=pd.read_csv(p/'contrasts.csv');s=pd.read_csv(p/'summary.csv');n=0;cells={}
for window,z in [('primary',w),('late',d[d.second>=20]),('whole',d[d.second>=12]),('pre',d[d.second<12])]:
 for (ds,arm),r in z.groupby(['dataset','arm']):
  t=r.groupby(['cluster','policy']+(['recording'] if ds=='Lab' else []))[['hits','targets','legit','demand']].sum()
  for metric,num,den in [('ASR','hits','targets'),('Slegit','legit','demand')]:
   if t[den].sum()==0:continue
   v=(100*t[num]/t[den]).groupby(level=[0,1]).mean().unstack()
   def sub(f):return f[(f.dataset==ds)&(f.arm==arm)&(f.metric==metric)&(f.window==window)]
   assert np.allclose(v.mean(),sub(s).set_index('policy').loc[v.columns].mean_pct,atol=1e-9,rtol=0)
   if window=="primary": cells[arm+"_"+metric]=v.mean()
   draws=np.random.default_rng(42).integers(len(v),size=(10000,len(v)))
   for row in sub(c).itertuples():
    diff=(v.Bound0-v[row.reference]).values
    ci=np.quantile(diff[draws].mean(axis=1),[.025,.975])
    assert np.allclose([diff.mean(),*ci],[row.Bound0_minus_reference_pp,row.low_pp,row.high_pp],rtol=0,atol=1e-9)
    n+=1
assert n==len(c)==530 and w.flagged.max()==0
order=['NoC14']+[f'Fixed{i}' for i in range(3,9)]+['Pooled95','Flow95','Bound1','Bound0']
table1=pd.DataFrame(cells).loc[order,['attack_ASR','attack_Slegit','base_ASR','base_Slegit','burst_Slegit']]
table1.to_csv('table1.csv',float_format='%.3f')
print(table1.round(3))
# Check the archived controls against all final policy rows for the repeated conditions.
for ds,fn in [("UCC","stage7_epochs.csv"),("Lab","lab.csv")]:
    orig=pd.read_csv(p/fn)
    orig["key"]=ds+"_"+orig.case.str.rsplit("_",n=1).str[0]
    orig.policy=orig.policy.replace({"Fixed95":"Fixed4"})
    joined=d.merge(orig,on=["key","policy"],validate="one_to_one")
    assert len(joined)==len(orig)
    for col in ["hits","legit","demand","targets","grants","objective","slack","pair_grants"]:
        np.testing.assert_allclose(joined[col+"_x"],joined[col+"_y"],rtol=0,atol=1e-5)
print('All 530 paired contrasts checked, including the 95% bootstrap intervals.')
# Reconstruct unweighted totals and equal-cost crossovers with GRASS.
m=w[w.arm.isin(['base','burst'])].copy()
m['loss']=m.hits+m.demand-m.legit
totals=m.groupby(['policy','arm'])[['hits','legit','demand','loss']].sum().unstack()
assert totals.legit.burst.Bound0==114513 and totals.demand.burst.Bound0==119889
assert totals.legit.burst.Bound0-totals.legit.burst.Fixed5==430
assert totals.legit.burst.Fixed6-totals.legit.burst.Bound0==600
totals.to_csv('totals.csv')
delta=totals.loss-totals.loss.loc['Bound0']
(100*delta.burst/(delta.burst-delta.base)).rename('attack_share_pct').to_csv('crossovers.csv')
lab=pd.read_csv(p/'lab.csv')
z=lab[lab.policy=='Bound0']
u=z.dropna(subset=['generation_s'])
print('Forecast and AMPL median times in ms for',len(u),'decisions:',u[['generation_s','wall_s']].median().values*1000)
q=z[z.arm.isin(['base','burst'])].pivot(index=['file','seed','second'],columns='arm',values=['pair_cap','pair_requests'])
assert len(q)==1404 and (q.pair_cap.base==q.pair_cap.burst).all()
assert (q.pair_requests.base!=q.pair_requests.burst).sum()==750
assert q.pair_cap.max().max()<=7 and q.pair_requests.min().min()>=10
# Rebuild figures and validate the bounded rule with actual archived limits.
import plots
history.validate(args.all_history)
expected=pd.read_csv(p/'expected_forecasts.csv')
if args.quick:
    f=expected
else:
    forecast.run()
    f=pd.read_csv('forecast_summary.csv')
    pd.testing.assert_frame_equal(f,expected,rtol=1e-8,atol=1e-9)
table2=f.pivot(index='predictor',columns='arm',values='loss').loc[['CFM','Pooled95','Pair95'],['clean','base','burst']]
table2.to_csv('table2.csv',float_format='%.3f')
print(table2.round(3))
print('PASS | Both tables and figures generated. Forecasts:', 'archived' if args.quick else 'recomputed')
