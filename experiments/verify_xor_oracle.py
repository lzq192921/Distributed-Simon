"""Check real reversible truth-table XOR queries against diagonal phase abstraction."""
import json
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit,transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from offline_sim import phase,SEED
out=Path(__file__).parent
problem=json.loads((out/'offline_results.json').read_text())['problem']
p,k,m=problem['p'],problem['k'],problem['m'];lam=19
# Workers' input addresses have p data bits + k candidate bits.
# Full truth-table reversible oracle, not synthesized in a real cipher.
addr=list(range(p+k));copy=list(range(p+k,2*(p+k)))
y0=list(range(2*(p+k),2*(p+k)+m));y1=list(range(2*(p+k)+m,2*(p+k)+2*m))
q=QuantumCircuit(2*(p+k)+2*m)
q.h(addr)
for x,y in zip(addr,copy):q.cx(x,y)
for w,(inps,ys) in enumerate([(addr,y0),(copy,y1)]):
    for b,y in enumerate(ys):
        if lam>>b&1:q.x(y)
        q.h(y)
    for v in range(1<<(p+k)):
        zeros=[x for i,x in enumerate(inps) if not (v>>i&1)]
        if zeros:q.x(zeros)
        u=v&((1<<p)-1);j=v>>p
        h=problem['F_slices'][w][u^j]^problem['G_slices'][w][u]
        for b,y in enumerate(ys):
            if h>>b&1:q.mcx(inps,y)
        if zeros:q.x(zeros)
    for b,y in enumerate(ys):
        q.h(y)
        if lam>>b&1:q.x(y)
for x,y in zip(addr,copy):q.cx(x,y)
# Compare expected phase by explicitly applying its product and checking all registers.
signs=np.array([phase(problem['H'][j],lam)[u] for j in range(1<<k) for u in range(1<<p)],complex)
from qiskit.circuit.library import DiagonalGate
q.append(DiagonalGate(signs),addr);q.h(addr)
q.save_probabilities([*addr,*copy,*y0,*y1],label='all')
# Instead of reading 2^20 probabilities, compute zero fidelity from result.
be=AerSimulator(method='statevector',max_parallel_threads=1)
qc=transpile(q,be,optimization_level=0,num_processes=1)
r=be.run(qc,seed_simulator=SEED).result();assert r.success
prob=float(r.data(0)['all'][0]);assert abs(1-prob)<1e-9
rec=dict(qubits=q.num_qubits,mask=lam,remote_CX=2*len(addr),zero_prob=prob,compiled_gates=sum(qc.count_ops().values()),notes='full reversible truth-table XOR gates; not a cipher synthesis')
(out/'xor_oracle_result.json').write_text(json.dumps(rec,indent=2));print(rec)
