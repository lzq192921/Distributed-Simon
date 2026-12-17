"""Reproduce the conditional Mode A comparison for the finite appendix.
Select the first strict test function satisfying rho=0 for this demonstration;
this is not an unconditioned distribution of random Simon functions.
"""
import numpy as np,json
from pathlib import Path
from qiskit_aer import AerSimulator
from compare_qiskit import strict_f,run_case,distribution
from qiskit_algorithm3 import build_full,sample_hashes
rng=np.random.default_rng(11122)
n,t,m,s=3,1,3,3
for trial in range(100):
    f=strict_f(n,t,m,s,rng,False)
    F=np.bitwise_xor.reduce(f,axis=1)
    rho=max(np.mean(F==F[np.arange(len(F))^d]) for d in range(1,len(F)) if d!=s>>t)
    if rho==0:break
else:raise RuntimeError('no valid function')
be=AerSimulator(method='statevector',max_parallel_threads=1)
r=run_case(f,n,t,m,s,be,rng)
allp=[]
for mask in range(1<<m):
    c=build_full(f,n,t,m,'A',mask,sample_hashes(rng,m,t,3),False)
    p,_,_=distribution(c,list(range(n-t)),be);allp.append(p)
a=np.mean(allp,axis=0)
assert np.allclose(a,[.5,0,.5,0],atol=1e-8)
print('f',f.tolist(),'projected F',F.tolist(),'rho',rho,'mask average A',a.tolist())
for x in r:print(x['name'],x['qubits'],x['remote_CX'],x['state_transfers'],x['ebits'],x['prob_error'])
Path('valid_A_comparison.json').write_text(json.dumps(dict(n=n,t=t,m=m,s=s,f=f.tolist(),F=F.tolist(),rho=float(rho),records=r,mask_avg_A=a.tolist()),indent=2))
