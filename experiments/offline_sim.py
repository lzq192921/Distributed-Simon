#!/usr/bin/env python3
"""Ideal Qiskit Aer offline Simon checks and independent exact coherent model.
Public/online phase queries use small diagonal truth-table abstractions, not
synthesis of a real cipher. Explicit remote-CX rank circuit checked separately.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit,transpile
from qiskit.circuit.library import DiagonalGate
from qiskit_aer import AerSimulator
import qiskit,qiskit_aer
SEED=20261220
PARITY=lambda x:int(x).bit_count()&1
def rank(xs,p):
    basis=[0]*p
    for v in xs:
        v=int(v)
        for i in range(p-1,-1,-1):
            if v>>i&1:
                if basis[i]:v^=basis[i]
                else:basis[i]=v;break
    return sum(v!=0 for v in basis)
def rank_mask(p,M):
    # integer index: row 0 in low bits
    d=np.arange(1<<(p*M),dtype=np.int64)
    bad=np.zeros(len(d),bool)
    for a in range(1,1<<p):
        ok=np.ones(len(d),bool)
        for r in range(M):
            v=(d>>(r*p))&((1<<p)-1)
            par=np.zeros(len(d),np.uint8)
            for i in range(p):
                if a>>i&1:par^=((v>>i)&1).astype(np.uint8)
            ok&=par==0
        bad|=ok
    return bad
def H(v):
    v=np.array(v,copy=True,dtype=np.complex128);U=v.shape[-1];h=1
    while h<U:
        x=v.reshape(-1,U//(2*h),2,h)
        a=x[:,:,0,:].copy();b=x[:,:,1,:].copy()
        x[:,:,0,:]=(a+b)/math.sqrt(2);x[:,:,1,:]=(a-b)/math.sqrt(2);h*=2
    return v
def fwht_axis(a,axis):
    out=H(np.moveaxis(a,axis,-1));return np.moveaxis(out,-1,axis)
def random_problem(rng,p,k,m):
    # B_j(u)=F(u xor j), p-subspace embedded in k bits.
    U,K=1<<p,1<<k;s=1
    for trial in range(10000):
        F=rng.choice(1<<m,K,replace=False)
        H0=np.array([0 if u&2==0 else 1 for u in range(U)]) if p==2 else None
        if H0 is None:raise ValueError('p=2 only in search experiment')
        # randomized strict periodic labels on p-bit domain
        v=rng.choice(1<<m,2,replace=False);H0=v[H0]
        G=F[:U]^H0
        B=F[np.arange(U)[None,:]^np.arange(K)[:,None]]
        HF=B^G
        pairs=[(j,d) for j in range(K) for d in range(1,U) if np.all(HF[j]==HF[j,np.arange(U)^d])]
        marked=[j for j,d in pairs]
        if marked==[0,s] and len(set(marked))==2 and all(len(set(HF[j]))==U for j in range(K) if j not in marked):
            # random slice labels with exact XOR aggregate; no strict Simon condition on local Fn.
            fg=rng.integers(0,1<<m,size=K);gg=rng.integers(0,1<<m,size=U)
            return dict(p=p,k=k,m=m,s=s,q=2,F=F.tolist(),G=G.tolist(),F_slices=[fg.tolist(),(fg^F).tolist()],G_slices=[gg.tolist(),(gg^G).tolist()],B=B.tolist(),H=HF.tolist(),marked=marked,rho=0,attempts=trial+1)
    raise RuntimeError('no problem')
def product_state(rows):
    v=np.array([1.],complex)
    # row zero in low bits
    for row in rows:v=np.kron(row,v)
    return v
def phase(values,mask):
    return np.array([(-1.)**PARITY(int(v)&int(mask)) for v in values])
def local_states(problem,masks):
    return [phase(problem['G'],l)/math.sqrt(1<<problem['p']) for l in masks]
def exact_dense(problem,masks,R):
    p,k=problem['p'],problem['k'];M=len(masks);K=1<<k;U=1<<p;D=1<<(M*p)
    bad=rank_mask(p,M);db=product_state(local_states(problem,masks));a=np.tile(db,(K,1))/math.sqrt(K)
    signs=[product_state([phase(problem['B'][j],l) for l in masks]).real for j in range(K)]
    e=[]
    for j in range(K):
        v=H(db*signs[j]);e.append(float(np.sum(np.abs(v[bad])**2)))
    # All-row Hadamard equals a Hadamard on all Mp database bits.
    trace=[];ideal=np.ones(K)/math.sqrt(K)
    targets=problem['marked']
    for it in range(R):
        for j in range(K):
            v=H(a[j]*signs[j]);v[bad]*=-1;a[j]=H(v)*signs[j]
        a=2*a.mean(0)-a
        ideal[targets]*=-1;ideal=2*ideal.mean()-ideal
        trace.append(dict(success=float(np.sum(np.abs(a[targets])**2)),
                          distance=float(np.linalg.norm(a-ideal[:,None]*db[None,:])),
                          db_fidelity=float(np.sum(np.abs(a@np.conjugate(db))**2))))
    return a,db,e,trace
def xor_gate(c,ctrls,target):
    if len(ctrls)==1:c.cx(ctrls[0],target)
    elif len(ctrls)==2:c.ccx(*ctrls,target)
    else:c.mcx(ctrls,target)
def phase_all_zero(c,qs,flag):
    # flip sign exactly on all-zero control state, using clean flag
    c.x(qs);xor_gate(c,qs,flag);c.z(flag);xor_gate(c,qs,flag);c.x(qs)
def or_phase(c,qs,flag):
    # rank < p iff at least one idle flag is 1
    c.global_phase+=math.pi
    phase_all_zero(c,qs,flag)
def rank_forward(c,rows,u,idle,tails,rt,pt,p):
    M=len(rows)
    for wave in range(M+p-1):
        for r in range(M):
            i=wave-r
            if not 0<=i<p:continue
            x=rows[r][i];rr=rt[r];cp,prod=pt[i]
            # 1: copy pivot idle to row, local Toffoli, erase copy.
            c.cx(idle[i],rr);c.ccx(x,rr,u[r]);c.cx(idle[i],rr)
            # 2: local product, copy to pivot flag, clear product.
            c.ccx(x,u[r],rr);c.cx(rr,idle[i]);c.ccx(x,u[r],rr)
            # 3: tail products from row to pivot.
            for j,y in enumerate(rows[r][i+1:]):
                c.ccx(u[r],y,rr);c.cx(rr,tails[i][j]);c.ccx(u[r],y,rr)
            # 4: copy row column bit, compute and transmit products, erase.
            if tails[i]:
                c.cx(x,cp)
                for j,b in enumerate(tails[i]):
                    c.ccx(cp,b,prod);c.cx(prod,rows[r][i+1+j]);c.ccx(cp,b,prod)
                c.cx(x,cp)
def rank_gate(p,M):
    # build gate on explicit row/pivot/temporary/coordinator registers
    cur=0
    def alloc(n):
        nonlocal cur
        a=list(range(cur,cur+n));cur+=n;return a
    rows=[alloc(p) for _ in range(M)];u=alloc(M);idle=alloc(p)
    tails=[alloc(p-i-1) for i in range(p)]
    rt=alloc(M);pt=[alloc(2) for i in range(p)]
    coord=alloc(p);flag=alloc(1)[0]
    fwd=QuantumCircuit(cur)
    rank_forward(fwd,rows,u,idle,tails,rt,pt,p)
    q=QuantumCircuit(cur);q.x(idle);q.compose(fwd,inplace=True)
    for i in range(p):q.cx(idle[i],coord[i])
    or_phase(q,coord,flag)
    for i in range(p):q.cx(idle[i],coord[i])
    q.compose(fwd.inverse(),inplace=True);q.x(idle)
    # all roles assumed on distinct nodes for count checks only.
    # For physical deployment, co-located gates may reduce cross-node count.
    own=[]
    for i in range(M):own.extend([i]*p)
    own+=list(range(M));own+=list(range(M,M+p))
    for i in range(p):own.extend([M+i]*(p-i-1))
    own+=list(range(M));own += [M+i for i in range(p) for _ in range(2)]
    own += [M+p]*(p+1)
    rem=0;local_toff=0
    for item in q.data:
        qs=[q.find_bit(x).index for x in item.qubits]
        if len(set(own[j] for j in qs))>1:
            assert item.operation.name=='cx';rem+=1
        if item.operation.name=='ccx':local_toff+=1
    assert rem<=2*M*p*(p+4)+2*p
    return q,rows,own,rem,local_toff
def rank_verification(p,M,backend):
    q,rows,owners,rem,lg=rank_gate(p,M);w=q.num_qubits;db=list(range(M*p))
    test=QuantumCircuit(w);test.h(db);test.compose(q,inplace=True)
    # Hermitian inverse of the ideal sign cancels the implemented sign;
    # then H returns equal superposition to |0>. Check work too.
    test.append(DiagonalGate((1-2*rank_mask(p,M).astype(int)).astype(complex)),db)
    test.h(db)
    test.save_probabilities(db,label='rows')
    for i in range(M*p,w):test.save_probabilities([i],label='a'+str(i))
    r=backend.run(transpile(test,backend,optimization_level=0,num_processes=1),seed_simulator=SEED).result()
    assert r.success,r.status
    prob=np.asarray(r.data(0)['rows']);leak=1-prob[0]
    work=sum(float(r.data(0)['a'+str(i)][1]) for i in range(M*p,w))
    assert abs(leak)<1e-8 and work<1e-8,(p,M,leak,work)
    print('Executed actual remote-CX rank circuit',p,M,'width',w,'CX',rem,'row error',leak,'ancilla marginal sum',work,flush=True)
    return dict(p=p,M=M,qubits=w,remote_CX=rem,remote_CX_bound=2*M*p*(p+4)+2*p,local_Toffoli=lg,zero_row_prob=float(prob[0]),ancilla_nonzero_marginal_sum=work)
def diffusion(c,qs,flag):
    c.h(qs)
    # 2|+><+|-I: H (2|0><0|-I) H
    c.global_phase+=math.pi
    phase_all_zero(c,qs,flag);c.h(qs)
def compact_v(c,rows,p,flag):
    # Exact diagonal rank predicate by product over all nonzero null directions.
    # Not a scalable rank implementation; only used as independent oracle for p=2.
    for d in range(1,1<<p):
        pivot=(d&-d).bit_length()-1
        for row in rows:
            for j in range(p):
                if j!=pivot and d>>j&1:c.cx(row[j],row[pivot])
        phase_all_zero(c,[row[pivot] for row in rows],flag)
        for row in rows:
            for j in reversed(range(p)):
                if j!=pivot and d>>j&1:c.cx(row[j],row[pivot])
def qiskit_search(problem,masks,R,backend,actual_rank=False,explicit_dist=True):
    p,k,m=problem['p'],problem['k'],problem['m'];M=len(masks);K=1<<k;U=1<<p
    # qubit order: rows low bits then key, then ancillas. Actual two-worker
    # phase sampling and public queries use shared masks & coherent fanout.
    cur=0
    def alloc(n):
        nonlocal cur
        a=list(range(cur,cur+n));cur+=n;return a
    rows=[alloc(p) for _ in range(M)];key=alloc(k)
    copies=[alloc(k) for _ in range(2)] if explicit_dist else []
    scratch=[alloc(p) for _ in range(2)] if explicit_dist else []
    dflag=alloc(1)[0]
    if actual_rank:
        rq,_,_,_,_=rank_gate(p,M);rwork=alloc(rq.num_qubits-p*M)
    c=QuantumCircuit(cur)
    fs=np.array(problem['F_slices']);gs=np.array(problem['G_slices'])
    def local_online(row,o,lam):
        c.h(row)
        if explicit_dist:
            other=1-o;target=scratch[other]
            for x,y in zip(row,target):c.cx(x,y)
            for w,inp in [(o,row),(other,target)]:
                c.append(DiagonalGate(phase(gs[w],lam).astype(complex)),inp)
            for x,y in zip(row,target):c.cx(x,y)
        else:c.append(DiagonalGate(phase(problem['G'],lam).astype(complex)),row)
    for r,lam in enumerate(masks):local_online(rows[r],r%2,lam)
    c.h(key)
    def public(row,o,lam):
        if explicit_dist:
            other=1-o;target=scratch[other]
            for x,y in zip(row,target):c.cx(x,y)
            for w,inp in [(o,row),(other,target)]:
                sign=[(-1)**PARITY(int(fs[w][u^j])&int(lam)) for j in range(K) for u in range(U)]
                c.append(DiagonalGate(np.array(sign,complex)),inp+copies[w])
            for x,y in zip(row,target):c.cx(x,y)
        else:
            sign=[(-1)**PARITY(int(problem['B'][j][u])&int(lam)) for j in range(K) for u in range(U)]
            c.append(DiagonalGate(np.array(sign,complex)),row+key)
    db=list(range(M*p))
    for it in range(R):
        if explicit_dist:
            for w in range(2):
                for x,y in zip(key,copies[w]):c.cx(x,y)
        for r,lam in enumerate(masks):
            public(rows[r],r%2,lam);c.h(rows[r])
        if actual_rank:c.compose(rq,qubits=db+rwork,inplace=True)
        else:compact_v(c,rows,p,dflag)
        for r in reversed(range(M)):
            c.h(rows[r]);public(rows[r],r%2,masks[r])
        if explicit_dist:
            for w in reversed(range(2)):
                for x,y in zip(key,copies[w]):c.cx(x,y)
        diffusion(c,key,dflag)
    # Return marginal search distribution; additionally invert original
    # database preparation and check probability the database returns to zero.
    c.save_probabilities(key,label='candidate')
    for r,lam in enumerate(masks):
        c.append(DiagonalGate(phase(problem['G'],lam).astype(complex)),rows[r]);c.h(rows[r])
    c.save_probabilities(db,label='db')
    for i in range(M*p+k,cur):c.save_probabilities([i],label='a'+str(i))
    qc=transpile(c,backend,optimization_level=0,num_processes=1)
    res=backend.run(qc,seed_simulator=SEED).result()
    assert res.success,res.status
    d=res.data(0);pr=np.asarray(d['candidate'])
    work=sum(float(d['a'+str(i)][1]) for i in range(M*p+k,cur))
    return dict(M=M,p=p,k=k,R=R,actual_wavefront=actual_rank,explicit_phase_fanout=explicit_dist,qubits=cur,
                mark_success=float(pr[problem['marked']].sum()),candidate_prob=pr.tolist(),
                db_fidelity=float(d['db'][0]),aux_nonzero_marginal_sum=work,compiled_gates=sum(qc.count_ops().values()))
def exact_product_R1(problem,masks):
    # Product-projector expansion for p=2, one Grover iteration.
    # Use exact local projectors rather than dense 2^(Mp) state.
    # V=I-2*(Pi1+Pi2+Pi3-2 Pi_allzero). Unitarily conjugate each row.
    p,k=problem['p'],problem['k'];U,K=1<<p,1<<k;M=len(masks)
    db=local_states(problem,masks);terms=[];errs=[]
    for j in range(K):
        if j in problem['marked']:
            terms.append([(-1.,db)]);errs.append(1.);continue
        states=[];coeff=[1.,-2.,-2.,-2.,4.]
        for d in [1,2,3,0]:
            vs=[];prob=1.
            for r,lam in enumerate(masks):
                ph=phase(problem['B'][j],lam)
                v=H(db[r]*ph)
                good=np.array([PARITY(x&d)==0 if d else x==0 for x in range(U)])
                z=v*good;prob*=float(np.vdot(z,z).real)
                vs.append(H(z)*ph)
            states.append((vs,prob))
        errs.append(states[0][1]+states[1][1]+states[2][1]-2*states[3][1])
        terms.append([(1.,db)]+[(coeff[i+1],z[0]) for i,z in enumerate(states)])
    def overlap(v,w):
        prod=1.+0j
        for a,b in zip(v,w):prod*=np.vdot(a,b)
        return prod
    # G_ij=<V_i db|V_j db>; candidate diffusion acts on first register.
    gram=np.zeros((K,K),complex)
    for i in range(K):
        for j in range(K):
            gram[i,j]=sum(np.conjugate(a)*b*overlap(v,w) for a,v in terms[i] for b,w in terms[j])
    D=2*np.ones((K,K))/K-np.eye(K)
    probs=np.diag(D@gram@D.T).real/K
    dbproj=np.array([sum(a*overlap(db,v) for a,v in t) for t in terms])/math.sqrt(K)
    ideal_signs=np.ones(K);ideal_signs[problem['marked']]=-1
    overlap_ideal=np.vdot(ideal_signs/np.sqrt(K),dbproj)
    distance=float(np.sqrt(max(0,2-2*overlap_ideal.real)))
    assert np.max(np.abs(np.diag(gram)-1))<1e-9 and abs(probs.sum()-1)<1e-9
    return dict(prob=probs.tolist(),success=float(probs[problem['marked']].sum()),db_fidelity=float(np.sum(np.abs(dbproj)**2)),
                distance=distance,e=errs)
def main():
    par=argparse.ArgumentParser();par.add_argument('--out',type=Path,required=True);a=par.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED)
    backend=AerSimulator(method='matrix_product_state',max_parallel_threads=1,matrix_product_state_truncation_threshold=0)
    print('Qiskit',qiskit.__version__,'Aer',qiskit_aer.__version__,flush=True)
    ranks=[rank_verification(p,M,backend) for p,M in [(2,3),(3,3)]]
    problem=random_problem(rng,2,3,5);K=1<<problem['k'];q=problem['q'];R=round(math.pi/(4*math.asin(math.sqrt(q/K)))-.5)
    assert R==1
    print('Projected promise verified:',problem['marked'],'rho',problem['rho'],'R',R,flush=True)
    tests=[]
    for M,actual,dist in [(3,True,True),(5,False,True),(11,False,True)]:
        masks=rng.integers(0,1<<problem['m'],M).tolist()
        ref=exact_product_R1(problem,masks)
        if M<=5:
            dense,db,e,tr=exact_dense(problem,masks,R)
            assert np.max(np.abs(np.sum(np.abs(dense)**2,axis=1)-ref['prob']))<1e-10
            assert abs(tr[-1]['distance']-ref['distance'])<1e-10
        sim=qiskit_search(problem,masks,R,backend,actual,dist)
        assert np.max(np.abs(np.array(sim['candidate_prob'])-ref['prob']))<1e-7,(M,sim,ref)
        assert abs(sim['db_fidelity']-ref['db_fidelity'])<1e-7
        assert sim['aux_nonzero_marginal_sum']<1e-8
        print('Actual coherent Aer',M,'wavefront',actual,'width',sim['qubits'],'success',sim['mark_success'],'db fidelity',sim['db_fidelity'],'hybrid distance',ref['distance'],flush=True)
        tests.append(dict(masks=masks,aer=sim,exact=ref))
        # Checkpoint already completed results.
        (a.out/'offline_partial.json').write_text(json.dumps(dict(problem=problem,ranks=ranks,tests=tests),indent=2))
    # independent mask ensemble, including undersampled and theorem sample case.
    ensemble=[]
    for M in [2,3,5,7,9,11]:
        records=[]
        for _ in range(100):
            masks=rng.integers(0,1<<problem['m'],M).tolist();result=exact_product_R1(problem,masks)
            records.append(dict(masks=masks,**result))
        rec=dict(M=M,trials=len(records),average_success=float(np.mean([r['success'] for r in records])),
                 average_distance=float(np.mean([r['distance'] for r in records])),average_db_fidelity=float(np.mean([r['db_fidelity'] for r in records])),
                 average_wrong_mark=float(np.mean([np.mean([r['e'][j] for j in range(K) if j not in problem['marked']]) for r in records])),
                 hybrid_bound=2*R*math.sqrt((1<<problem['p'])*2.**(-M)),records=records)
        ensemble.append(rec);print('Exact mask ensemble M',M,'success',rec['average_success'],'distance',rec['average_distance'],'bound',rec['hybrid_bound'],flush=True)
    (a.out/'offline_results.json').write_text(json.dumps(dict(seed=SEED,qiskit=qiskit.__version__,aer=qiskit_aer.__version__,problem=problem,ranks=ranks,tests=tests,ensemble=ensemble),indent=2))
    print('PASS all offline Simon checks',flush=True)
if __name__=='__main__':main()
