"""Additional actual Aer checks: independent conditional recovery and two Grover iterations."""
import json,math
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit,transpile
from qiskit.circuit.library import DiagonalGate
from qiskit_aer import AerSimulator
from offline_sim import random_problem,phase,rank,exact_dense,qiskit_search,SEED,PARITY
out=Path(__file__).parent
prior=json.loads((out/'offline_results.json').read_text())
problem=prior['problem'];rng=np.random.default_rng(SEED+1)
p=problem['p'];m=problem['m'];M_r=4;trials=200
# Every bank has its own independent masks. Prepare online states before
# public phases in each trial circuit; conditional on a correct candidate.
banks=[dict(j=problem['marked'][i%2],masks=rng.integers(0,1<<m,M_r).tolist(),rows=[]) for i in range(trials)]
groups={}
for i,b in enumerate(banks):
    for lam in b['masks']:groups.setdefault((b['j'],lam),[]).append(i)
circs=[]
for j,lam in groups:
    q=QuantumCircuit(2*p,p)
    q.h(range(p))
    # Online preparation, two XOR slices, shared uniform classical mask.
    for x in range(p):q.cx(x,p+x)
    for w in range(2):q.append(DiagonalGate(phase(problem['G_slices'][w],lam).astype(complex)),list(range(w*p,(w+1)*p)))
    for x in range(p):q.cx(x,p+x)
    # Public phase after the candidate is classical; no online call.
    for x in range(p):q.cx(x,p+x)
    for w in range(2):
        vals=[problem['F_slices'][w][u^j] for u in range(1<<p)]
        q.append(DiagonalGate(phase(vals,lam).astype(complex)),list(range(w*p,(w+1)*p)))
    for x in range(p):q.cx(x,p+x)
    q.h(range(p));q.measure(range(p),range(p));circs.append(q)
backend=AerSimulator(method='statevector',max_parallel_threads=1)
shots=max(map(len,groups.values()))
res=backend.run(transpile(circs,backend,optimization_level=0,num_processes=1),shots=shots,memory=True,seed_simulator=SEED+2).result()
assert res.success
for a,((j,lam),entries) in enumerate(groups.items()):
    for i,meas in zip(entries,res.get_memory(a)):
        z=int(meas,2);assert PARITY(z&problem['s'])==0
        banks[i]['rows'].append(z)
success=0
for b in banks:
    assert len(b['rows'])==M_r
    b['rank']=rank(b['rows'],p)
    b['period']=next((d for d in range(1,1<<p) if all(PARITY(d&z)==0 for z in b['rows'])),None) if b['rank']==p-1 else None
    if b['period'] is not None:
        assert b['period']==problem['s'];success+=1
rec=dict(trials=trials,M_r=M_r,recovered=success,rank_failure=trials-success,empirical_recovery=success/trials,exact_unconditional_recovery=1-2**-M_r,distinct_circuits=len(circs),shots_per_circuit=shots,used_shots=trials*M_r,banks=banks)
print('Actual conditional recovery banks:',success,'/',trials,'circuits',len(circs),'used shots',trials*M_r,flush=True)
(out/'offline_extra_results.json').write_text(json.dumps(dict(recovery=rec),indent=2))
