"""Exact rank probability averaged over independent uniform phase masks.
Small p only. This is not a full coherent state simulation or success measurement.
"""
import numpy as np,json,math
from pathlib import Path
from offline_sim import H,phase
d=Path(__file__).parent
r=json.loads((d/'soem_results.json').read_text())
def rank_distribution(vals,m,steps):
    p=int(math.log2(len(vals)));U=1<<p
    zprob=np.mean([np.abs(H(phase(vals,l)/math.sqrt(U)))**2 for l in range(1<<m)],axis=0)
    assert abs(zprob.sum()-1)<1e-10
    states={1:1.0};records={}
    for i in range(1,max(steps)+1):
        nxt={}
        for bits,w in states.items():
            span=[x for x in range(U) if bits>>x&1]
            for z,prob in enumerate(zprob):
                if prob==0:continue
                bs=bits
                for x in span:bs|=1<<(x^z)
                nxt[bs]=nxt.get(bs,0)+w*prob
        states=nxt
        if i in steps:
            records[i]=[sum(w for s,w in states.items() if s.bit_count()==1<<rr) for rr in range(p+1)]
    return records
result=[]
for x in r['tests']:
    pd=x['problem'];p,k,m=pd['p'],pd['k'],pd['m'];marks=pd['marked'];K=1<<k
    tau=tau_r=1;gamma=math.log2(8/5)
    M=math.ceil((p+k+2*tau+4)/gamma);Mr=math.ceil((p-1+tau_r)/gamma)
    R=x['iterations'];theta=math.asin(math.sqrt(2/K))
    steps=[4,5,7,10,M,Mr,14]
    steps=sorted(set(steps))
    rd=[rank_distribution(v,m,steps) for v in pd['H']]
    rows=[]
    for M0 in steps:
        wrong=np.array([sum(rd[j][M0][:-1]) for j in range(K) if j not in marks])
        eps=float(wrong.mean())
        # Ideal Grover has equal probabilities on all wrong candidates.
        # On each ideal pre-iteration state, sum wrong weights times mean epsilon.
        # Hybrid uses E distance <=2 sqrt(eps * wrong_probability).
        hybrid=float(sum(2*math.sqrt(eps)*abs(math.cos((2*i+1)*theta)) for i in range(R)))
        rows.append(dict(M=M0,false_mark_avg=eps,false_mark_max=float(wrong.max()),hybrid_bound=hybrid,
              ideal_success=math.sin((2*R+1)*theta)**2,success_lower=max(0,math.sin((2*R+1)*theta)**2-hybrid)))
    recovery=[1-rd[j][Mr][p-1] for j in marks]
    rec=dict(case=x['case'],R=R,M_theorem=M,Mr_theorem=Mr,rows=rows,recovery_failure_at_Mr=recovery)
    result.append(rec)
    print('DP',x['case']['n'],x['case']['p'], 'M',M,'Mr',Mr, 'result',next(v for v in rows if v['M']==M),'rank failure',recovery,flush=True)
(d/'soem_rank_dp.json').write_text(json.dumps(result,indent=2))
print('PASS DP',flush=True)
