import sys,json,time
import os
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','scripts'))
import numpy as np,pandas as pd
import GCASSM_Milestone8_1_Weakness_Fixes as m
t0=time.time();np.random.seed(0);TB,VB,XB=m.split_bases(0);log=[]
for s,l,kw in m.make_split(TB,150): m.run_episode(m.ExploratoryBehavior(np.random.default_rng([s,9])),s,m.SimParams(**kw),None,log)
pred,pm=m.train_predictor(log,0);print('trained',time.time()-t0,flush=True)
R={}
S0,B0=m.Student,m.Belief
class S(S0):
    def __init__(s,*a): super().__init__(*a);R['s']=s;R['ev']=[];R['t']=-1;R['m0']=s.misc.copy()
    def drift(s): super().drift();R['t']+=1;R['ev'].append(dict(t=R['t'],f=float(s.state[1]),mu=None,acts=[]))
    def attempt(s,c,u):
        r=super().attempt(c,u);R['ev'][-1]['acts'].append(['ask',int(c),bool(r)]);return r
    def apply(s,a,c,u):
        o=super().apply(a,c,u)
        if R['ev'] and a!='exit_note':
            R['ev'][-1]['acts'].append([a,None if c is None else int(c),o['landed']]);R['ev'][-1]['f2']=float(s.state[1])
            R['ev'][-1]['q']=[float(x) for x in s.misc]
        elif a=='exit_note': R['ev'][-1].setdefault('notes',0);R['ev'][-1]['notes']+=1
        return o
class B(B0):
    def update(b,o):
        super().update(o)
        if R['ev'] and R['ev'][-1]['mu'] is None:R['ev'][-1]['mu']=float(b.mu[1])
m.Student,m.Belief=S,B
G=dict(tau_land=.7,tau_frus=.7,max_age=5)
P=[('imm',m.ImmediateCorrection()),('lie',m.WhiteLieThenCorrect(**G)),('nog',m.DeferNoGuarantee(tau_defer=.5,tau_calm=.6)),('gc',m.GCASSMDeferred(**G))]
ref=pd.read_csv('/tmp/w/m8/heldout_episode_results.csv');ref=ref[ref.pseed==0]
nm={'imm':'1. Immediate correction','lie':'2m. White lie, GCASSM params','nog':'3. Defer, no guarantee','gc':'4. GCASSM deferred correction'}
out={}
for k,p in P:
    rows=[]
    rr=ref[ref.policy==nm[k]].set_index('seed');bad=0
    for s,l,kw in m.make_split(XB,6):
        r=m.run_course(p,s,m.SimParams(**kw),pred,1,'persist')
        x=rr.loc[s];ok=abs(x.post_test-r['post_test'])<1e-6 and x.dropout==r['dropout'];bad+=not ok
        rows.append(dict(seed=s,T=kw['n_turns'],lab=l,ev=R['ev'],drop=int(r['dropout']),persist=float(r['misconception_persistence']),post=float(r['post_test']),trust=float(r['trust_final']),fr=float(r['mean_frustration']),J=float(r['J']),lies=int(r['false_confirms']),unres=int(r['unresolved_end']),lost=int(r['lost'])))
    out[k]=rows;print(k,'mismatch',bad,'drop',np.mean([r['drop'] for r in rows]),'persist',np.mean([r['persist'] for r in rows]),'post',np.mean([r['post'] for r in rows]),'trust',np.mean([r['trust'] for r in rows]),'J',np.mean([r['J'] for r in rows]))
json.dump(out,open('tr.json','w'),default=lambda o:o.item())
