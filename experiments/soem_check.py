"""Toy-size SoEM22 experiments; real independent ideal permutations, no external target.
Exact finite enumeration plus explicit small coherent Qiskit circuit checks.
"""
import numpy as np,json,math,sys
from pathlib import Path
from offline_sim import exact_dense,qiskit_search,rank,phase,PARITY,rank_mask
from qiskit import QuantumCircuit,transpile
from qiskit.circuit.library import DiagonalGate
from qiskit_aer import AerSimulator
out=Path(__file__).parent
rng=np.random.default_rng(20261217)
def cipher(n,t,p,force_zero=None):
    N=n-t;P=1<<t;U=1<<p;K1=1<<(N-p);K2=1<<N
    P1=rng.permutation(1<<n);P2=rng.permutation(1<<n)
    k1,k2=map(int,rng.integers(0,1<<n,2))
    if force_zero is not None:k1=(k1&((1<<(n-p))-1)) | (force_zero<<(n-p))
    X=np.arange(1<<n);E=P1[X^k1]^P2[X^k2]^k1^k2
    L1=np.bitwise_xor.reduce(P1.reshape(K2,P),axis=1);L2=np.bitwise_xor.reduce(P2.reshape(K2,P),axis=1)
    a1,a2=k1>>t,k2>>t
    # first p coordinates = most significant p of N-bit prefix
    embed=np.arange(U)<<(N-p);v=a1&(K1-1)
    G=np.bitwise_xor.reduce(E.reshape(K2,P),axis=1)[embed]
    assert np.array_equal(G,L1[embed^a1]^L2[embed^a2])
    return dict(n=n,t=t,p=p,N=N,P=P,U=U,K1=K1,K2=K2,P1=P1,P2=P2,E=E,k1=k1,k2=k2,a1=a1,a2=a2,L1=L1,L2=L2,embed=embed,G=G,v=v)
def project(c,delta):
    N,p,K1,K2=c['N'],c['p'],c['K1'],c['K2'];u=c['embed'];K=K1*K2
    i=np.arange(K)//K2;j=np.arange(K)%K2
    b1=(delta<<(N-p))|i
    B=c['L1'][b1[:,None]^u]^c['L2'][j[:,None]^u]
    H=B^c['G'];s=(c['a1']>>(N-p))^delta;target=[] if not s else [c['v']*K2+c['a2'],c['v']*K2+(c['a2']^(s<<(N-p)))]
    # use observed projected C, excluding structural directions only.
    coll=np.stack([np.mean(H==H[:,np.arange(len(u))^d],axis=1) for d in range(1,len(u))],axis=1)
    mark=[int(j) for j in np.flatnonzero((coll==1).any(axis=1))]
    validmask=np.ones(coll.shape,bool)
    if s:
        for q in target:
            assert coll[q,s-1]==1
            validmask[q,s-1]=False
    rho=float(coll[validmask].max())
    # For Q2 public L1 offset term is included in the online phase as per paper.
    if N==p:
        G=c['G']^c['L1'][u^delta];B=B^c['L1'][u^delta]
    else:G=c['G']
    assert np.array_equal(B^G,H)
    return dict(p=p,k=2*N-p,m=c['n'],s=s,q=2,marked=sorted(target),G=G.tolist(),B=B.tolist(),H=H.tolist(),rho=rho,observed_marks=mark,delta=delta)
def verify(c,candidate,s,delta):
    if not s:return []
    p,N,K2,t=c['p'],c['N'],c['K2'],c['t'];i,j=divmod(candidate,K2)
    a1=((s^delta)<<(N-p))|i
    xs=np.array([0]+[1<<(c['n']-1-r) for r in range(4)])
    ct=c['E'][xs]  # stored online before search
    matches=set()
    for a2 in [j,j^(s<<(N-p))]:
        left={};right={}
        for r in range(c['P']):
            k=(a1<<t)|r
            val=tuple(map(int,c['P1'][xs^k]^k));left.setdefault(val,[]).append(k)
            k=(a2<<t)|r
            val=tuple(map(int,ct^c['P2'][xs^k]^k));right.setdefault(val,[]).append(k)
        for v in left.keys()&right.keys():
            matches.update((x,y) for x in left[v] for y in right[v])
    return sorted(matches)
def count_global_matches(c):
    xs=np.array([0]+[1<<(c['n']-1-r) for r in range(4)])
    ks=np.arange(1<<c['n'])
    A=c['P1'][ks[:,None]^xs]^ks[:,None];B=c['E'][xs]^c['P2'][ks[:,None]^xs]^ks[:,None]
    a={};b={}
    for j in ks:
        a.setdefault(tuple(A[j]),[]).append(j);b.setdefault(tuple(B[j]),[]).append(j)
    return sum(len(a[v])*len(b[v]) for v in a.keys()&b.keys())
def record(c,pd):
    return dict(n=c['n'],t=c['t'],p=c['p'],key1=c['k1'],key2=c['k2'],delta=pd['delta'],rho=pd['rho'],structural=pd['marked'],observed=pd['observed_marks'],s=pd['s'])
def main():
    ensemble=[];chosen={}
    for n,t,p in [(5,1,4),(6,1,4),(7,1,6),(8,2,6),(9,2,7),(10,2,6)]:
        N=n-t;records=[];verifcounts=[];zero=0;false_verified=0
        for trial in range(100):
            c=cipher(n,t,p,0 if trial==0 else None);vm=count_global_matches(c);verifcounts.append(vm)
            for delta in (0,1):
                pd=project(c,delta)
                if not pd['s']:zero+=1;continue
                rec=record(c,pd);records.append(rec)
                for q in pd['marked']:
                    mm=verify(c,q,pd['s'],delta)
                    assert (c['k1'],c['k2']) in mm
                    if len(mm)>1:false_verified+=1
                # Preselect first instance with observed collision bound <=1/4, else use first valid instance.
                key=(n,t,p)
                if key in [(5,1,4),(6,1,4)]:
                    if key not in chosen or (chosen[key][1]['rho']>.25 and pd['rho']<=.25):
                        if pd['rho']<1:chosen[key]=(c,pd)
        stats=dict(n=n,t=t,p=p,kappa=2*N-p,trials=100,good_offsets=len(records),zero_offsets=zero,
                   rho_lt_quarter=sum(z['rho']<.25 for z in records),rho_le_quarter=sum(z['rho']<=.25 for z in records),
                   exact_two_marks=sum(z['structural']==z['observed'] for z in records),
                   any_extra_true_period=sum(z['rho']==1 for z in records),max_rho=max(z['rho'] for z in records),
                   unique_five_value=sum(v==1 for v in verifcounts),false_verified=false_verified,records=records)
        print('ensemble', {k:v for k,v in stats.items() if k!='records'},flush=True)
        ensemble.append(stats)
        (out/'soem_results.json').write_text(json.dumps(dict(ensemble=ensemble),indent=2))
    # Qiskit coherent search only in the real SoEM22 projected phase problem.
    # Deliberately undersampled p=4,M=4 to fit simulator. Use the independently
    # verified exact diagonal rank phase, not a physical distributed rank schedule.
    tests=[]
    be=AerSimulator(method='statevector',max_parallel_threads=1)
    for key,(c,pd) in chosen.items():
        p,k=pd['p'],pd['k'];R=round(math.pi/(4*math.asin(math.sqrt(2/(1<<k))))-.5)
        M=4;masks=rng.integers(0,1<<c['n'],M).tolist()
        dense,db,e,tr=exact_dense(pd,masks,R)
        ideal_probs=np.sum(np.abs(dense)**2,axis=1)
        # Use native Aer rank diagonal: identical to rank-deficiency predicate
        # on 16 row bits, not a scalable synthesis or a counted resource.
        dbq=list(range(p*M));cq=list(range(p*M,p*M+k));qc=QuantumCircuit(p*M+k)
        rows=[list(range(r*p,(r+1)*p)) for r in range(M)]
        for row,l in zip(rows,masks):
            qc.h(row);qc.append(DiagonalGate(phase(pd['G'],l).astype(complex)),row)
        qc.h(cq)
        rd=(1-2*rank_mask(p,M).astype(int)).astype(complex)
        U=1<<p;K=1<<k;Ksign=np.ones(K,complex);Ksign[0]=-1
        for _ in range(R):
            for row,l in zip(rows,masks):
                pub=np.concatenate([phase(v,l) for v in pd['B']]).astype(complex)
                qc.append(DiagonalGate(pub),row+cq);qc.h(row)
            qc.append(DiagonalGate(rd),dbq)
            for row,l in reversed(list(zip(rows,masks))):
                pub=np.concatenate([phase(v,l) for v in pd['B']]).astype(complex)
                qc.h(row);qc.append(DiagonalGate(pub),row+cq)
            qc.h(cq);qc.append(DiagonalGate(-Ksign),cq);qc.h(cq)
        qc.save_probabilities(cq,label='candidate')
        # Qiskit Aer executes native diagonal gates; no cryptanalytic rank info
        # beyond the generic rank predicate enters the constructed search.
        res=be.run(transpile(qc,be,optimization_level=0,num_processes=1),seed_simulator=20261217).result()
        assert res.success,res.status
        pr=np.array(res.data(0)['candidate']);err=float(np.max(np.abs(pr-ideal_probs)));assert err<1e-8,err
        # Actual independent recovery-bank samples: for each preprepared mask
        # and fixed correct candidate, apply public phases then Hadamards.
        # Conditional test of recovery, not simulated joint preparation.
        j=pd['marked'][0];r=c['p']+3;circs=[]
        lamps=rng.integers(0,1<<c['n'],(100,r))
        for lam in lamps.ravel():
            z=QuantumCircuit(p,p);z.h(range(p));z.append(DiagonalGate(phase(pd['G'],lam).astype(complex)),range(p))
            z.append(DiagonalGate(phase(pd['B'][j],lam).astype(complex)),range(p));z.h(range(p));z.measure(range(p),range(p));circs.append(z)
        result=be.run(transpile(circs,be,optimization_level=0,num_processes=1),shots=1,memory=True,seed_simulator=20261218).result();assert result.success
        sample=np.array([int(result.get_memory(i)[0],2) for i in range(len(circs))]).reshape(100,r)
        recovered=0;correct_key=0;wrong=0
        for zs in sample:
            assert all(PARITY(int(z)&pd['s'])==0 for z in zs)
            if rank(zs,p)!=p-1:continue
            sh=next(d for d in range(1,1<<p) if all(PARITY(int(z)&d)==0 for z in zs))
            assert sh==pd['s'];recovered+=1
            matches=verify(c,j,sh,pd['delta'])
            if matches==[(c['k1'],c['k2'])]:correct_key+=1
            elif len(matches)==1:wrong+=1
        rec=dict(case=record(c,pd),key=[c['k1'],c['k2']],P1=c['P1'].tolist(),P2=c['P2'].tolist(),problem=pd,search_samples=M,iterations=R,masks=masks,qubits=qc.num_qubits,
                  search_success=float(pr[pd['marked']].sum()),candidate_probs=pr.tolist(),exact_trace=tr,max_error=err,recovery_samples=r,recovery_trials=100,recovered=recovered,conditional_full_keys=correct_key,wrong_unique=wrong)
        tests.append(rec);print('actual Aer search',key,'rho',pd['rho'],'success',rec['search_success'],'width',rec['qubits'],'R',R,'recover',recovered,'full keys',correct_key,'err',err,flush=True)
        (out/'soem_results.json').write_text(json.dumps(dict(ensemble=ensemble,tests=tests),indent=2))
    print('PASS all tests',flush=True)
if __name__=='__main__':main()
