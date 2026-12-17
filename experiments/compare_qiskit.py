#!/usr/bin/env python3
"""Standardized sliced-oracle Qiskit circuit comparison.
Model data relocation as a SWAP to a fresh, known-zero destination; charge one
logical state transfer (one EPR if teleported), not three remote CXs.
Sorting and indexed copying are locally synthesized; P=4 uses exact MPS
with no configured truncation. Do not interpret simulator elapsed time as DQC time.
"""
import argparse, json
from pathlib import Path
import numpy as np
import qiskit, qiskit_aer
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_algorithm3 import strict_f, xor_oracle, xor_gate, fanout, build_full, sample_hashes, parity, local_phases, ideal_amplitude

SEED=20261219

def indexed_x(c,controls,index,target):
    zeros=[q for j,q in enumerate(controls) if not (index>>j)&1]
    for q in zeros:c.x(q)
    xor_gate(c,controls,target)
    for q in zeros:c.x(q)

def sort_compare(c,a,b,flag):
    m=len(a)
    # Reversible truth-table comparator, not intended as efficient comparator.
    for x in range(1<<m):
        for y in range(x):
            indexed_x(c,a+b,x|(y<<m),flag)

def sorting_network(c,vals,flags,sorted_out):
    pairs=[(j,j+1) for end in range(len(vals)-1,0,-1) for j in range(end)]
    assert len(flags)==len(pairs)
    for (i,j),flag in zip(pairs,flags):
        sort_compare(c,vals[i],vals[j],flag)
        for x,y in zip(vals[i],vals[j]):c.cswap(flag,x,y)
    for a,b in zip(vals,sorted_out):
        for x,y in zip(a,b):c.cx(x,y)
    for (i,j),flag in reversed(list(zip(pairs,flags))):
        for x,y in zip(vals[i],vals[j]):c.cswap(flag,x,y)
        sort_compare(c,vals[i],vals[j],flag)

def build_tan_li(f,n,t,m,mode):
    N=n-t;P=1<<t;cursor=0
    def alloc(q):
        nonlocal cursor
        z=list(range(cursor,cursor+q));cursor+=q;return z
    U=[alloc(N) for _ in range(P)];Y=[alloc(m) for _ in range(P)]
    V=[alloc(m) for _ in range(P)] # collector buffers
    if mode=='Tan':
        S=[alloc(m) for _ in range(P)];flags=alloc(P*(P-1)//2)
        outq=U[0];idx=[]
    else:
        idx=alloc(t);S=[alloc(m)];flags=[]
        outq=idx+U[0] # little endian: suffix then prefix
    c=QuantumCircuit(cursor)
    c.h(U[0]);c.h(idx) if idx else None
    fanout(c,U,P,N)
    for w in range(P):xor_oracle(c,U[w],Y[w],f[:,w])
    # State transfer to known-zero collector buffers, and inverse transfer after local work.
    for w in range(P):
        for a,b in zip(Y[w],V[w]):c.swap(a,b)
    if mode=='Tan':
        sorting_network(c,V,flags,S)
    else:
        for w in range(P):
            for j in range(m):
                indexed_x(c,idx+[V[w][j]],w|(1<<t),S[0][j])
    for w in range(P):
        for a,b in zip(Y[w],V[w]):c.swap(a,b)
    for w in range(P):xor_oracle(c,U[w],Y[w],f[:,w])
    fanout(c,U,P,N,True);c.h(outq)
    labels=[] # actual assigned node ownership, remote gate count from original circuit
    labels.extend([w for w in range(P) for _ in range(N)])
    labels.extend([w for w in range(P) for _ in range(m)])
    labels.extend([P]*(cursor-len(labels)))
    return c,outq,labels,flags

def build_mux(f,n,t,m,mask):
    P=1<<t;N=n-t
    U=[list(range(w*n,(w+1)*n)) for w in range(P)]
    Y=[list(range(P*n+w*m,P*n+(w+1)*m)) for w in range(P)]
    c=QuantumCircuit(P*(n+m));c.h(U[0]);fanout(c,U,P,n)
    for w in range(P):
        idx=U[w][:t];prefix=U[w][t:]
        for j,y in enumerate(Y[w]):
            if (mask>>j)&1:indexed_x(c,idx,w,y)
        c.h(Y[w]);xor_oracle(c,prefix,Y[w],f[:,w]);c.h(Y[w])
        for j,y in enumerate(Y[w]):
            if (mask>>j)&1:indexed_x(c,idx,w,y)
    fanout(c,U,P,n,True);c.h(U[0])
    owners=[w for w in range(P) for _ in range(n)]+[w for w in range(P) for _ in range(m)]
    return c,U[0],owners

def build_flag_mux(f,n,t,m,mask):
    # One separate selector holds the suffix plus one reusable equality flag.
    # Prefix root is worker 0; each worker gets one reversible selection bit.
    P=1<<t;N=n-t;cursor=0
    def alloc(q):
        nonlocal cursor
        r=list(range(cursor,cursor+q));cursor+=q;return r
    U=[alloc(N) for _ in range(P)]
    Y=[alloc(m) for _ in range(P)]
    F=[alloc(1)[0] for _ in range(P)]
    idx=alloc(t);a=alloc(1)[0]
    c=QuantumCircuit(cursor)
    c.h(U[0]);c.h(idx);fanout(c,U,P,N)
    for w in range(P):
        indexed_x(c,idx,w,a);c.cx(a,F[w]);indexed_x(c,idx,w,a)
    for w in range(P):
        for j,y in enumerate(Y[w]):
            if (mask>>j)&1:c.cx(F[w],y)
        c.h(Y[w]);xor_oracle(c,U[w],Y[w],f[:,w]);c.h(Y[w])
        for j,y in enumerate(Y[w]):
            if (mask>>j)&1:c.cx(F[w],y)
    for w in reversed(range(P)):
        indexed_x(c,idx,w,a);c.cx(a,F[w]);indexed_x(c,idx,w,a)
    fanout(c,U,P,N,True);qs=idx+U[0];c.h(qs)
    owners=[w for w in range(P) for _ in range(N)]+[w for w in range(P) for _ in range(m)]+list(range(P))+[P]*(t+1)
    return c,qs,owners

def count_remote(c,owners):
    cx=transfer=0
    for item in c.data:
        qs=[c.find_bit(q).index for q in item.qubits]
        if len(set(owners[q] for q in qs))>1:
            if item.operation.name=='cx':cx+=1
            elif item.operation.name=='swap':transfer+=1
            else:raise AssertionError(f'unmodeled remote gate {item.operation.name}')
    return cx,transfer

def distribution(c,qs,backend):
    qc=c.copy();qc.save_probabilities(qs,label='p')
    comp=transpile(qc,backend,optimization_level=0,num_processes=1)
    res=backend.run(comp,seed_simulator=SEED).result()
    assert res.success,res.status
    return np.asarray(res.data(0)['p']),sum(comp.count_ops().values()),comp.depth()

def expected_uniform(bits,s):
    return np.array([0 if parity(z&s) else 1/(1<<(bits-1)) for z in range(1<<bits)]) if s else np.ones(1<<bits)/(1<<bits)

def run_case(f,n,t,m,s,backend,rng):
    P=1<<t;N=n-t;r=[]
    for mode in ['Tan','Li']:
        c,qs,own,flags=build_tan_li(f,n,t,m,mode)
        rcx,tx=count_remote(c,own)
        assert rcx==2*N*(P-1) and tx==2*P*m
        probs,g,d=distribution(c,qs,backend)
        expected=expected_uniform(N,s>>t) if mode=='Tan' else expected_uniform(n,s)
        error=float(np.max(np.abs(probs-expected)));assert error<1e-8,(mode,error,probs,expected)
        r.append(dict(name=mode,n=n,t=t,m=m,s=s,qubits=c.num_qubits,remote_CX=rcx,state_transfers=tx,ebits=rcx+tx,collector_sort_flags=len(flags),compiled_gates=g,compiled_depth=d,prob_error=error,probability=probs.tolist()))
    for mode in ['A','B','Mux','FlagMux']:
        mask=int(rng.integers(1<<m));hs=sample_hashes(rng,m,t,3)
        if mode in ['Mux','FlagMux']:
            c,qs,own=(build_mux if mode=='Mux' else build_flag_mux)(f,n,t,m,mask)
            phase=np.array([parity(mask&int(v)) for v in f.ravel()])
            # Direct Walsh amplitude for fixed mask.
            a=np.array([sum((-1)**(phase[x]^parity(x&z)) for x in range(1<<n))/(1<<n) for z in range(1<<n)])
            expected=a*a;cx_expected=2*n*(P-1) if mode=='Mux' else 2*N*(P-1)+2*P
        else:
            c=build_full(f,n,t,m,mode,mask,hs,False);qs=list(range(N))
            own=[w for w in range(P) for _ in range(N)]+[w for w in range(P) for _ in range(m)]
            if mode=='B':own+=[w for w in range(P) for _ in range(t+2)]
            expected=ideal_amplitude(local_phases(f,m,t,mode,mask,hs))**2;cx_expected=2*N*(P-1)
        rcx,tx=count_remote(c,own);assert rcx==cx_expected and tx==0
        probs,g,d=distribution(c,qs,backend)
        err=float(np.max(np.abs(probs-expected)));assert err<1e-8,(mode,err)
        assert sum(probs[z] for z in range(len(probs)) if parity(z&(s if mode in ['Mux','FlagMux'] else s>>t)))<1e-8
        r.append(dict(name=mode,n=n,t=t,m=m,s=s,qubits=c.num_qubits,remote_CX=rcx,state_transfers=tx,ebits=rcx+tx,collector_sort_flags=0,compiled_gates=g,compiled_depth=d,prob_error=err,probability=probs.tolist(),mask=mask,hashes=hs if mode=='B' else []))
    return r

def verify_pairing_and_mux(f,n,t,m,s,backend):
    N=n-t;P=1<<t;rows=[]
    for edge in ([(0,1)] if P==2 else [(1,2),(2,3),(3,1)]):
        a,b=edge;sub=f[:,[a,b]];diff=a^b
        avg=[]
        for lam in range(1<<m):
            q,qs,owners=build_mux(sub,N+1,1,m,lam)
            rc,tx=count_remote(q,owners);assert rc==2*(N+1) and tx==0
            p,_,_=distribution(q,qs,backend);avg.append(p)
        avg=np.mean(avg,0)
        if (s&(P-1))==0:expect=expected_uniform(N+1,(s>>t)<<1)
        elif (s&(P-1))==diff:expect=expected_uniform(N+1,((s>>t)<<1)|1)
        else:expect=np.ones(1<<(N+1))/(1<<(N+1))
        error=float(np.max(np.abs(avg-expect)));assert error<1e-8
        rows.append(dict(method='Pair',edge=edge,mask_count=1<<m,probability=avg.tolist(),error=error))
    for builder in (build_mux,build_flag_mux):
        avg=[]
        for lam in range(1<<m):
            c,qs,owners=builder(f,n,t,m,lam);p,_,_=distribution(c,qs,backend);avg.append(p)
        avg=np.mean(avg,0);error=float(np.max(np.abs(avg-expected_uniform(n,s))));assert error<1e-8
        rows.append(dict(method=builder.__name__,mask_count=1<<m,probability=avg.tolist(),error=error))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED)
    be_sv=AerSimulator(method='statevector',max_parallel_threads=1)
    be_mps=AerSimulator(method='matrix_product_state',max_parallel_threads=1,matrix_product_state_truncation_threshold=0)
    rows=[];average=[]
    for n,t,m,s,linear in [(3,1,2,3,True),(3,1,3,3,False),(4,2,3,9,False)]:
        f=strict_f(n,t,m,s,rng,linear);backend=be_sv if t==1 else be_mps
        rs=run_case(f,n,t,m,s,backend,rng)
        for r in rs:r.update(backend='statevector' if t==1 else 'matrix_product_state',f=f.tolist(),linear=linear)
        rows+=rs
        for x in rs:print(x['name'],n,t,m,'width',x['qubits'],'remote CX',x['remote_CX'],'state transfer',x['state_transfers'],'error',x['prob_error'],flush=True)
        ar=verify_pairing_and_mux(f,n,t,m,s,backend)
        for x in ar:x.update(n=n,t=t,m=m,s=s)
        average.extend(ar);print('Mask-averaged pair/multiplex distributions passed',len(ar),'groups',flush=True)
    (a.out/'qiskit_comparison.json').write_text(json.dumps(dict(seed=SEED,qiskit=qiskit.__version__,aer=qiskit_aer.__version__,cases=rows,mask_average_checks=average),indent=2))
    print('PASS:',len(rows),'individual circuit checks and',sum(x['mask_count'] for x in average),'mask-average Aer executions',flush=True)
if __name__=='__main__':main()
