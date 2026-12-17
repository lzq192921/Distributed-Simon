"""Repeated toy key-recovery trials from actual Aer search probabilities.
Candidate sampling uses the Born distribution returned by the coherent Aer
circuit; fresh independent recovery banks use actual Aer measurement shots.
This factored simulation is equivalent to separating the independent banks,
not a single monolithic distributed circuit and not a network experiment.
"""
from pathlib import Path
import json,numpy as np
from qiskit import QuantumCircuit,transpile
from qiskit_aer import AerSimulator
from qiskit.circuit.library import DiagonalGate
from offline_sim import rank,phase,PARITY
from soem_check import verify
d=Path(__file__).parent
r=json.loads((d/'soem_results.json').read_text()); rng=np.random.default_rng(2026121703)
be=AerSimulator(method='statevector',max_parallel_threads=1)
tests=[]
for rec in r['tests']:
    pd=rec['problem'];p,k,m=pd['p'],pd['k'],pd['m'];n=rec['case']['n'];t=rec['case']['t'];N=n-t
    P1=np.array(rec['P1']);P2=np.array(rec['P2']);X=np.arange(1<<n);k1,k2=rec['key']
    E=P1[X^k1]^P2[X^k2]^k1^k2
    c=dict(p=p,N=N,K2=1<<N,n=n,t=t,P=1<<t,P1=P1,P2=P2,E=E)
    pr=np.array(rec['candidate_probs']);pr/=pr.sum()
    T=200;Mr=7
    # Independent online masks sampled before sampling candidate outputs.
    masks=rng.integers(0,1<<m,(T,Mr))
    js=rng.choice(1<<k,size=T,p=pr)
    groups={};rows=[[] for _ in js]
    for i,j in enumerate(js):
        for lam in masks[i]:groups.setdefault((int(j),int(lam)),[]).append(i)
    cs=[]
    for j,lam in groups:
        q=QuantumCircuit(p,p)
        q.h(range(p));q.append(DiagonalGate(phase(pd['G'],lam).astype(complex)),range(p))
        q.append(DiagonalGate(phase(pd['B'][j],lam).astype(complex)),range(p));q.h(range(p));q.measure(range(p),range(p));cs.append(q)
    # Use independently sampled memory entries for banks with the same circuit.
    shots=max(map(len,groups.values()))
    rr=be.run(transpile(cs,be,optimization_level=0,num_processes=1),shots=shots,memory=True,seed_simulator=2026121704+n).result();assert rr.success
    for i,((j,l),indices) in enumerate(groups.items()):
        for target,z in zip(indices,rr.get_memory(i)):rows[target].append(int(z,2))
    records=[];correct=wrong=rank_fail=verify_fail=0
    for i,j in enumerate(js):
        zs=rows[i];assert len(zs)==Mr;rrank=rank(zs,p);s=None;matches=[]
        if rrank!=p-1:rank_fail+=1;status='rank fail'
        else:
            s=next(d0 for d0 in range(1,1<<p) if all(PARITY(z&d0)==0 for z in zs))
            matches=verify(c,int(j),s,pd['delta'])
            if len(matches)!=1:verify_fail+=1;status='verify fail'
            elif matches[0]==(k1,k2):correct+=1;status='correct'
            else:wrong+=1;status='wrong'
        records.append(dict(j=int(j),masks=masks[i].tolist(),rows=zs,rank=rrank,period=s,matches=matches,status=status))
    x=dict(case=rec['case'],trials=T,search_samples=rec['search_samples'],recovery_samples=Mr,marked_candidates=sum(int(j in pd['marked']) for j in js),correct=correct,wrong=wrong,rank_fail=rank_fail,verify_fail=verify_fail,circuit_count=len(cs),used_shots=T*Mr,records=records)
    tests.append(x);print('factored end-to-end trials',n,{k:v for k,v in x.items() if k not in ['records','case']},flush=True)
(d/'soem_endtoend.json').write_text(json.dumps(tests,indent=2))
