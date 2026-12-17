#!/usr/bin/env python3
"""Qiskit/Aer independent ideal-circuit experiment for distributed Simon.
Explicit input fanout, oracle truth-table gate synthesis, local eigenstates or
reversible affine Toeplitz hashes, inverse fanout and Fourier measurement.
All gates are logical; a cross-node CX is a modeled remote gate, not a network.
"""
import argparse, json, math, platform
from collections import Counter
from pathlib import Path
import numpy as np
import qiskit, qiskit_aer
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

SEED=20261218
def parity(x): return int(x).bit_count()&1
def strict_f(n,t,m,s,rng,linear=False):
    reps=np.minimum(np.arange(1<<n),np.arange(1<<n)^s)
    if linear:
        p=s.bit_length()-1
        labels=np.array([(int(x)&((1<<p)-1))|((int(x)>>(p+1))<<p) for x in reps])
    else:
        _,inv=np.unique(reps,return_inverse=True)
        labels=rng.choice(1<<m,1<<(n-1),replace=False)[inv]
    f=labels.reshape(1<<(n-t),1<<t)
    assert np.array_equal(f.ravel(),f.ravel()[np.arange(1<<n)^s])
    assert len(np.unique(f))==1<<(n-1)
    return f

def xor_gate(c,controls,target):
    if not controls:c.x(target)
    elif len(controls)==1:c.cx(controls[0],target)
    elif len(controls)==2:c.ccx(*controls,target)
    else:c.mcx(controls,target)

def xor_oracle(c,u,y,values):
    # Explicit reversible synthesis for a small arbitrary truth table.
    for x,v in enumerate(values):
        v=int(v)
        if not v:continue
        zeros=[q for i,q in enumerate(u) if not ((x>>i)&1)]
        for q in zeros:c.x(q)
        for j,q in enumerate(y):
            if (v>>j)&1:xor_gate(c,u,q)
        for q in zeros:c.x(q)

def hash_ops(c,y,a,seed,offset):
    # XOR affine Toeplitz value into a register, self-inverse.
    m=len(y);ell=len(a)
    for i,q in enumerate(a):
        if (offset>>i)&1:c.x(q)
        for j,r in enumerate(y):
            if (seed>>(i-j+m-1))&1:c.cx(r,q)

def phase_zero(c,a):
    for q in a:c.x(q)
    c.h(a[-1]);xor_gate(c,a[:-1],a[-1]);c.h(a[-1])
    for q in a:c.x(q)

def fanout(c,U,P,N,inv=False):
    edges=[(s,s+(1<<d)) for d in range((P-1).bit_length()) for s in range(1<<d)]
    for s,w in (edges[::-1] if inv else edges):
        for i in range(N):c.cx(U[s][i],U[w][i])

def build_full(f,n,t,m,mode,mask=0,hashes=(),measure=False):
    N=n-t;P=1<<t;ell=t+2
    U=[list(range(w*N,(w+1)*N)) for w in range(P)]
    Y=[list(range(P*N+w*m,P*N+(w+1)*m)) for w in range(P)]
    A=[list(range(P*(N+m)+w*ell,P*(N+m)+(w+1)*ell)) for w in range(P)] if mode=='B' else []
    width=P*(N+m+(ell if mode=='B' else 0))
    c=QuantumCircuit(width,N) if measure else QuantumCircuit(width)
    c.h(U[0]);fanout(c,U,P,N)
    for w in range(P):
        if mode=='A':
            for j in range(m):
                if mask>>j&1:c.x(Y[w][j])
            c.h(Y[w]);xor_oracle(c,U[w],Y[w],f[:,w])
        else:
            xor_oracle(c,U[w],Y[w],f[:,w])
            for seed,offset in hashes:
                hash_ops(c,Y[w],A[w],seed,offset);phase_zero(c,A[w])
                hash_ops(c,Y[w],A[w],seed,offset)
            xor_oracle(c,U[w],Y[w],f[:,w])
    fanout(c,U,P,N,True);c.h(U[0])
    if mode=='A' and not measure:
        # Diagnostic only: restore known eigenstate preparation to |0>.
        for w in range(P):
            c.h(Y[w])
            for j in range(m):
                if mask>>j&1:c.x(Y[w][j])
    if measure:c.measure(U[0],list(range(N)))
    return c

def hvalue(v,m,ell,seed,offset):
    v=int(v);ret=offset
    for i in range(ell):
        bit=0
        for j in range(m):
            bit^=((seed>>(i-j+m-1))&1)&((v>>j)&1)
        ret^=bit<<i
    return ret

def local_phases(f,m,t,mode,mask,hashes):
    U,P=f.shape;ph=np.zeros((U,P),np.int8)
    for u in range(U):
        for w in range(P):
            v=int(f[u,w])
            if mode=='A':ph[u,w]=parity(v&mask)
            else:ph[u,w]=sum(hvalue(v,m,t+2,h,b)==0 for h,b in hashes)%2
    return ph

def ideal_amplitude(ph):
    # Direct Walsh sum, independently of Qiskit and of the old FWHT evaluator.
    U,P=ph.shape;sign=(-1)**(ph.sum(1)%2)
    return np.array([sum(int(sign[u])*(-1)**parity(u&z) for u in range(U))/U for z in range(U)])

def build_input_phase(ph):
    from qiskit.circuit.library import DiagonalGate
    U,P=ph.shape;N=U.bit_length()-1
    q=QuantumCircuit(N*P)
    regs=[list(range(w*N,(w+1)*N)) for w in range(P)]
    q.h(regs[0]);fanout(q,regs,P,N)
    for w in range(P):
        q.append(DiagonalGate([complex((-1)**int(v)) for v in ph[:,w]]),regs[w])
    fanout(q,regs,P,N,True);q.h(regs[0]);return q

def compare(c,ph,s1,backend):
    U=ph.shape[0];a=ideal_amplitude(ph)
    q=c.copy();q.save_statevector()
    compiled=transpile(q,backend,optimization_level=0,num_processes=1)
    res=backend.run(compiled,seed_simulator=SEED).result()
    v=np.asarray(res.get_statevector(0))
    e=float(np.max(np.abs(v[:U]-a)))
    residual=float(np.sum(np.abs(v[U:])**2))
    forbidden=float(sum(abs(v[z])**2 for z in range(U) if parity(z&s1)))
    assert e<1e-9 and residual<1e-10 and forbidden<1e-10,(e,residual,forbidden)
    return dict(qubits=c.num_qubits,logical_ops=sum(c.count_ops().values()),logical_depth=c.depth(),aer_compiled_ops=sum(compiled.count_ops().values()),amplitude_error=e,residual_probability=residual,forbidden_probability=forbidden)

def sample_hashes(rng,m,t,k):
    ell=t+2
    return [(int(rng.integers(1<<(m+ell-1))),int(rng.integers(1<<ell))) for _ in range(k)]
def recover(samples,f,t,N):
    vs=f[0];zero=[w for w in range(1,1<<t) if vs[0]==vs[w]]
    if zero:return zero[0]
    if N==1:s1=1
    else:
        kernel=[s for s in range(1,1<<N) if not any(parity(s&int(z)) for z in samples)]
        if len(kernel)!=1:return None
        s1=kernel[0]
    ws=[w for w in range(1<<t) if f[s1,0]==vs[w]]
    return (s1<<t)|ws[0] if len(ws)==1 else None

def measured_panel(backend,rng,shots_trials=100):
    # A genuine small full-register experiment. 600 separate one-shot
    # circuits per mode, each with newly sampled mask/hash seed(s).
    n,t,m,s=3,1,2,3;N=n-t;P=1<<t;tau=4;M=N+tau;k=math.ceil(math.log2(M))+2
    f=strict_f(n,t,m,s,rng,True)
    F=np.bitwise_xor.reduce(f,axis=1)
    assert len(set(F.tolist()))==1 and s>>t
    result=[]
    for mode in ['A','B']:
        zs=[]
        # The A prescription does not exist for rho=1: use same M
        # only as an outside-promise diagnostic.
        for start in range(0,shots_trials*M,48):
            circuits=[]
            for _ in range(min(48,shots_trials*M-start)):
                mask=int(rng.integers(1<<m));hs=sample_hashes(rng,m,t,k)
                circuits.append(build_full(f,n,t,m,mode,mask,hs,True))
            compiled=transpile(circuits,backend,optimization_level=0,num_processes=1)
            data=backend.run(compiled,shots=1,memory=True,seed_simulator=SEED+start+(10000 if mode=='B' else 0)).result()
            assert data.success
            for j in range(len(circuits)):
                zs.append(int(data.get_memory(j)[0].replace(' ',''),2))
        matrix=np.array(zs).reshape(shots_trials,M)
        recovered=[recover(row,f,t,N) for row in matrix]
        correct=sum(v==s for v in recovered)
        fail=sum(v is None for v in recovered);wrong=shots_trials-fail-correct
        assert wrong==0
        if mode=='A':assert correct==0 and not any(zs)
        one=dict(mode=mode,n=n,t=t,m=m,s=s,s1=s>>t,s2=s&1,quantum_circuit_width=build_full(f,n,t,m,mode,0,sample_hashes(rng,m,t,k)).num_qubits,
                 tau=tau,M=M,k=k if mode=='B' else 0,trials=shots_trials,actual_aer_one_shot_circuits=len(zs),correct=correct,failure=fail,wrong=wrong,
                 measurement_histogram=dict(Counter(zs)),sample_rows=matrix.tolist(),f=f.tolist())
        result.append(one)
        print('Actual Aer measured',mode,'M',M,'success',correct,'/',shots_trials,'one-shot circuits',len(zs),flush=True)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--trials',type=int,default=100);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED)
    backend=AerSimulator(method='statevector',max_parallel_threads=1,max_parallel_experiments=1)
    print('Versions:',qiskit.__version__,qiskit_aer.__version__,np.__version__,flush=True)
    # Also check Qiskit's standalone Statevector API on the Bell circuit.
    bell=QuantumCircuit(2);bell.h(0);bell.cx(0,1)
    assert np.allclose(Statevector.from_instruction(bell).probabilities(),[.5,0,0,.5])
    full=[];phases=[]
    for n,t,m in [(3,1,2),(4,1,3)]:
        for s in [1,2,3,(1<<(n-1))|1]:
            for linear in [False,True]:
                f=strict_f(n,t,m,s,rng,linear)
                for mode in ['A','B']:
                    for rep in range(3):
                        mask=int(rng.integers(1<<m));hs=sample_hashes(rng,m,t,3)
                        ph=local_phases(f,m,t,mode,mask,hs)
                        row=compare(build_full(f,n,t,m,mode,mask,hs),ph,s>>t,backend)
                        row.update(n=n,t=t,m=m,s=s,mode=mode,linear=linear,mask=mask,hashes=hs,f=f.tolist())
                        full.append(row)
        print('Explicit Qiskit/Aer full register cases complete n=',n,'count',len(full),flush=True)
    for N,t in [(2,2),(2,3)]:
        n=N+t;m=n+1
        for s in [1,1<<t,(2<<t)|1]:
            f=strict_f(n,t,m,s,rng)
            for mode in ['A','B']:
                mask=int(rng.integers(1<<m));hs=sample_hashes(rng,m,t,4)
                ph=local_phases(f,m,t,mode,mask,hs)
                row=compare(build_input_phase(ph),ph,s>>t,backend)
                row.update(n=n,t=t,m=m,s=s,mode=mode,mask=mask,hashes=hs,f=f.tolist())
                phases.append(row)
    print('Input-only phase abstraction checks',len(phases),flush=True)
    measured=measured_panel(backend,rng,args.trials)
    out=dict(python=platform.python_version(),qiskit=qiskit.__version__,aer=qiskit_aer.__version__,numpy=np.__version__,seed=SEED,
             full_register_cases=full,input_only_cases=phases,measurements=measured)
    (args.out/'qiskit_results.json').write_text(json.dumps(out,indent=2))
    print('Full cases',len(full),'max width',max(r['qubits'] for r in full),'max amplitude error',max(r['amplitude_error'] for r in full),'max residual probability',max(r['residual_probability'] for r in full),flush=True)
    print('PASS: all Qiskit/Aer assertions',flush=True)
if __name__=='__main__':main()
