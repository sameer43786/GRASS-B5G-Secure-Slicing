# By: Sameer Ali | Contact: sameer43786@gmail.com
"""Replay archived inputs. Use --solve explicitly to launch licensed AMPL/CPLEX."""
from forecast import np,pd,Path,episode,gen,tensor,json,time
from history import check,budgets
import argparse,subprocess,os,csv,shutil,tempfile
import run_ampl_case as runner
root=Path(__file__).resolve().parent
os.chdir(root)
model=root/'risk_adaptive_secure_slicing.mod'
extended=root/'pilot_C14.mod'
review=root/'work'
def solve(name,a,budget):
    # 2. Run the original solver interface, export the complete positive grant
    # set, then independently reconstruct feasibility, utility and evaluation.
    folder=run/'cases'/name;folder.mkdir()
    dat=folder/'case.dat'
    gen.write_dat(a,dat)
    U,S,R=(a[k] for k in ('USERS','SLICES','RESOURCES'))
    if budget is not None:
        text=dat.read_text().rstrip()
        check(text.endswith('end;'),'DAT terminator')
        vals='\n'.join(f'{s} {r} {int(budget[j,k])}' for j,s in enumerate(S) for k,r in enumerate(R))
        dat.write_text(text[:-4]+'\nparam predictive_budget :=\n'+vals+'\n;\nend;\n')
    code=runner.make_run(extended if budget is not None else model,dat,300,.0001,1,1,folder/'cplex.log')
    export=r'''printf {u in USERS, s in SLICES, r in RESOURCES: w[u,s,r] > 0.5} "GRANT\t%s\t%s\t%s\n", u,s,r;
printf "EXPORT_DONE\n";
quit;'''
    job=folder/'solve.run';job.write_text(code.replace('quit;',export))
    t=time.perf_counter()
    p=subprocess.run(['ampl',str(job)],cwd=folder,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=360)
    wall=time.perf_counter()-t
    (folder/'ampl.log').write_text(p.stdout)
    result,_=runner.parse_output(p.stdout)
    if p.returncode or result.get('solve_result')!='solved' or 'EXPORT_DONE' not in p.stdout:
        (review/'solver_failure.txt').write_text(p.stdout[-4500:])
        raise RuntimeError('AMPL failed at '+name)
    check(0<=float(result['rel_mip_gap'])<=.00010001,'gap '+name)
    w=np.zeros((100,3,25),dtype=int)
    for line in p.stdout.splitlines():
        if line.startswith('GRANT\t'):
            _,u,s,r=line.split();w[U.index(u),S.index(s),R.index(r)]=1
    req=tensor(a,'request_allowed')
    demand=np.array([[a['demand'][u][s] for s in S] for u in U])
    risks=np.array([round(a['risk_score'][u],10) for u in U])
    high=np.array([a['risk_flag'][u] for u in U],bool)
    served=w.sum(2);total=demand.sum(1)
    check((w<=req).all() and (served<=demand).all(),'eligibility/demand')
    check((w.sum((0,1))<=[a['capacity'][r] for r in R]).all(),'capacity')
    if budget is not None: check((w.sum(0)<=budget).all(),'C14')
    caps=np.where(total==0,0,np.maximum(1,total//4))
    check((served[high].sum(1)<=caps[high]).all(),'C9')
    check(((served[high]>0).sum(1)<=1).all() and (w[high].sum(0)<=1).all(),'C10/C11')
    slack=np.maximum(0,demand*[.9,.8,.7]-served).sum()
    obj=(served*[3,2,1]*(1-risks[:,None])).sum()-10*slack-2*(served[high].sum(1)>0).sum()
    for key,v in [('objective',obj),('total_alloc',w.sum()),('sla_shortfall',slack)]:
        check(abs(float(result[key])-v)<1e-5,'reconstruction '+key+' '+name)
    # No malicious label or target flag appears in C14 or its predictors.
    target=tensor(a,'attack_target');bad=np.array([a['malicious'][u] for u in U],bool)
    hit=int((target*w).sum());asked=int(target.sum())
    gl=int(served[~bad].sum());dl=int(demand[~bad].sum())
    check(hit==float(result['attack_target_alloc']) and gl==float(result['legit_alloc']),'grant metrics')
    np.save(folder/'grants.npy',w)
    return dict(flagged=int(high.sum()),flagged_bad=int((high&bad).sum()),bad_users=int(bad.sum()),case=name,objective=float(obj),grants=int(w.sum()),hits=hit,targets=asked,legit=gl,demand=dl,slack=float(slack),shared=int(((w*target).sum(0)>=2).sum()),gap=float(result['rel_mip_gap']),solver_s=float(result['solver_wall_time']),wall_s=wall)
arms={'direct':('attack',1.,18),'base':('attack',1.,18),'light':('attack',.55,18),
      'peak':('attack',1.25,18),'tight':('attack',1.,8),'roomy':('attack',1.,27),
      'clean':('clean',1.,18),'burst':('burst',1.,18)}

def inputs(ds):
    if ds=='Lab':
        for i,w in pd.read_csv('inputs/windows.csv',float_precision='round_trip').groupby('index'):
            w=w.sort_values('second')
            for j in range(3):
                for arm,(event,load,capacity) in arms.items():
                    yield 32000+10*i+j,arm,w['x' if arm=='direct' else 'x_secondary'].values,event,load,capacity
    else:
        from train import recordings
        scale=json.loads(Path('inputs/config.json').read_text())['scale']
        for i,(_,_,v) in enumerate(sorted(recordings('inputs/split.csv'))):
            for j in range(3):
                for arm in ['clean','attack']:
                    yield 22000+10*i+j,arm,np.clip(v/scale,0,1),arm,1.,18

def main():
    global run
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['Lab','UCC'],default='Lab')
    parser.add_argument('--solve',action='store_true',help='Run 11 policies per decision with AMPL and CPLEX.')
    parser.add_argument('--episodes',type=int,help='Limit to the first N episodes.')
    opt=parser.parse_args()
    if opt.solve: check(shutil.which('ampl') and shutil.which('cplex'),'Add AMPL and CPLEX to PATH')
    ds=opt.dataset
    cfg=json.loads(Path('inputs/config.json').read_text())
    with np.load('inputs/model.npz',allow_pickle=False) as m:
        W=[m[f'arr_{i}'] for i in range(4)]
    d=pd.read_csv('inputs/policies.csv')
    d=d[d.dataset==ds].set_index(['seed','arm','second','policy']).sort_index()
    old=pd.read_csv('inputs/lab.csv' if ds=='Lab' else 'inputs/stage7_epochs.csv')
    if ds=='UCC': old['arm']=old.event.map({0:'clean',1:'attack'})
    old=old.set_index(['seed','arm','second','policy']).sort_index()
    total=936 if ds=='Lab' else 120
    if opt.episodes is not None:
        check(1<=opt.episodes<=total,'episode range')
        total=opt.episodes
    review.mkdir(exist_ok=True)
    run=Path(tempfile.mkdtemp(dir=review,prefix=ds+'_'))
    (run/'cases').mkdir()
    print('Output directory',run,flush=True)
    checked=0;last=0
    with (run/'replayed.csv').open('w',newline='') as file:
        writer=None
        for k,(seed,arm,x,event,load,capacity) in enumerate(inputs(ds)):
            if k>=total: break
            ctx,y,cases=episode(seed,x,event,load,capacity)
            plans,_,_=budgets(ctx,W,cfg,seed+30000,y)
            for i in range(4 if ds=='Lab' else 0,16):
                a=cases[i];idx=(seed,arm,i+8)
                for name,plan in plans.items():
                    r=old.loc[idx+(name,)]
                    check(r.pair_cap==plan[i,0,0] and r.pair_requests==int(y[75*i]),str(idx)+name)
                want=d.loc[idx]
                check(len(want)==11 and want.targets.iloc[0]==tensor(a,'attack_target').sum(),'target totals')
                demand=sum(sum(row.values()) for u,row in a['demand'].items() if not a['malicious'][u])
                check(want.demand.iloc[0]==demand and want.flagged.iloc[0]==sum(a['risk_flag'].values()),'workload')
                checked+=1
                if opt.solve:
                    for p,row in want.iterrows():
                        cap=None if p=='NoC14' else np.full((3,25),int(p[-1])) if p.startswith('Fixed') else plans[p][i]
                        name=row.key+'_'+p
                        got=solve(name,a,cap)
                        if writer is None:
                            writer=csv.DictWriter(file,list(got));writer.writeheader()
                        writer.writerow(got);file.flush()
                        for field in ('hits','targets','legit','demand','grants','objective','slack'):
                            check(abs(got[field]-row[field])<1e-5,'Difference at '+name+' '+field)
            if time.monotonic()-last>30 or k+1==total:
                print(f'{100*(k+1)/total:.1f}% | {k+1}/{total} episodes | {checked} inputs',flush=True)
                last=time.monotonic()
    check(checked==total*(12 if ds=='Lab' else 16),'incomplete')
    print('PASS',ds,checked,'decision inputs, solves',checked*11 if opt.solve else 0)
if __name__=='__main__':main()
