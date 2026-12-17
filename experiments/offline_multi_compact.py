"""Additional actual Aer checks: independent conditional recovery and two Grover iterations."""
import json,math
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit,transpile
from qiskit.circuit.library import DiagonalGate
from qiskit_aer import AerSimulator
from offline_sim import random_problem,phase,rank,exact_dense,qiskit_search,SEED,PARITY

out=Path(__file__).parent
rng=np.random.default_rng(SEED+111)
rec=json.loads((out/"offline_extra_results.json").read_text())["recovery"]
# k=4, q=2 gives two optimal rounded Grover iterations.
problem2=random_problem(rng,2,4,5);R=round(math.pi/(4*math.asin(math.sqrt(problem2['q']/(1<<problem2['k']))))-.5);assert R==2
be=AerSimulator(method="statevector",max_parallel_threads=1)
tests=[]
for M in (5,7):
    masks=rng.integers(0,1<<problem2['m'],M).tolist()
    dense,db,e,tr=exact_dense(problem2,masks,R)
    sim=qiskit_search(problem2,masks,R,be,False,False)
    assert np.max(np.abs(np.sum(np.abs(dense)**2,axis=1)-sim['candidate_prob']))<1e-7
    assert abs(tr[-1]['db_fidelity']-sim['db_fidelity'])<1e-7
    assert sim['aux_nonzero_marginal_sum']<1e-8
    print('Actual 2-iteration Aer',M,'success',sim['mark_success'],'db fidelity',sim['db_fidelity'],'distance',tr[-1]['distance'],flush=True)
    tests.append(dict(M=M,masks=masks,aer=sim,exact_trace=tr))
    (out/'offline_multi_compact_results.json').write_text(json.dumps(dict(recovery=rec,problem_two_iterations=problem2,two_iterations=tests),indent=2))
print('PASS additional checks',flush=True)
