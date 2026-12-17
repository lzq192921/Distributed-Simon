#!/usr/bin/env python3
"""Reproduce logical-resource arithmetic and small finite checks for the revision memo.
Python 3 standard library only. This is a basis-state/combinatorial check, not a
quantum simulator, a security proof by experiment, or a hardware resource report.
"""
from math import ceil, log2
import json

def gf2_rank(rows, p):
    a = list(rows)
    r = 0
    for i in range(p):
        j = next((j for j in range(r, len(a)) if (a[j] >> i) & 1), None)
        if j is None:
            continue
        a[r], a[j] = a[j], a[r]
        for j in range(r+1, len(a)):
            if (a[j] >> i) & 1:
                a[j] ^= a[r]
        r += 1
    return r

def verify_rank(rows, p):
    M = len(rows)
    x, u, a, b = list(rows), [0]*M, [1]*p, [0]*p
    def step(j, i, reverse=False):
        bit = (x[j] >> i) & 1
        mask = ((1 << p)-1) ^ ((1 << (i+1))-1)
        if reverse:
            if bit: x[j] ^= b[i]
            if u[j]: b[i] ^= x[j] & mask
            a[i] ^= bit & u[j]
            u[j] ^= bit & a[i]
        else:
            u[j] ^= bit & a[i]
            a[i] ^= bit & u[j]
            if u[j]: b[i] ^= x[j] & mask
            if bit: x[j] ^= b[i]
    pairs = [(j, z-j) for z in range(M+p-1) for j in range(M) if 0 <= z-j < p]
    for j, i in pairs:
        step(j,i)
    rank = p-sum(a)
    for j, i in reversed(pairs):
        step(j,i,True)
    return rank == gf2_rank(rows,p) and x == list(rows) and u == [0]*M and a == [1]*p and b == [0]*p

def rank_exhaustive():
    counts = {}
    for M,p in [(4,4),(5,3),(3,5)]:
        for z in range(1 << (M*p)):
            rows = [(z >> (j*p)) & ((1 << p)-1) for j in range(M)]
            assert verify_rank(rows,p), (M,p,z)
        counts[f'{M}x{p}'] = 1 << (M*p)
    return counts

def counterexample():
    F = [67,144,137,90,125,186,240,55,11,228,239,0,56,27,255,220]
    g = [219,47,139,97,171,198,36,250,147,91,237,59,238,103,43,17]
    def periods(h):
        return [d for d in range(1,len(h)) if all(h[x]==h[x^d] for x in range(len(h)))]
    valid={k:periods([F[x^k]^g[x] for x in range(16)]) for k in range(16)}
    valid={k:v for k,v in valid.items() if v}
    from functools import reduce
    from operator import xor
    def agg(a): return [reduce(xor,a[u:u+4],0) for u in range(0,16,4)]
    A,B=agg(F),agg(g)
    projected={k:periods([A[x^k]^B[x] for x in range(4)]) for k in range(4)}
    assert valid=={0:[8],8:[8]}
    assert all(v==[2] for v in projected.values())
    return dict(valid=valid, F_agg=A, g_agg=B, projected=projected)

def structural_soem():
    # Symbolic four-block XOR sets: labels are different formal symbols.
    N,p=4,2
    tested=0
    def parityset(values):
        s=set()
        for v in values:
            if v in s: s.remove(v)
            else: s.add(v)
        return s
    for a1 in range(1<<N):
        for a2 in range(1<<N):
            for delta in [0,1]:
                s=(a1 & ((1<<p)-1)) ^ delta
                if not s: continue
                for i in range(1<<(N-p)):
                    for j in range(1<<N):
                        b1=delta | (i<<p)
                        dirs=[]
                        for d in range(1,1<<p):
                            if not parityset([a1,b1,a1^d,b1^d]) and not parityset([a2,j,a2^d,j^d]):
                                dirs.append(d)
                        expected=[s] if i==a1>>p and j in (a2,a2^s) else []
                        assert dirs==expected, (a1,a2,delta,i,j,dirs,expected)
                        tested+=1
    return tested

def resources():
    n=m=128; t=10; P=1<<t; N=n-t; tau=40
    gamma=log2(8/5)
    cases={}
    for name,p,k,a in [('Q1',79,157,2),('Q2',118,118,1)]:
        M=ceil((p+k+2*tau+4)/gamma)
        Mr=ceil((p-1+tau)/gamma)
        h=p-1; b=max(k,p); S=(M+Mr)*(2 if name=='Q2' else 1)
        L=ceil(S/P)
        assert P>=M+p
        C=4*M*p*(P-1)+2*k*P+2*M*p*(p+4)+2*p
        D=4*M*t*ceil(p/b)+2*ceil(log2(P+1))*ceil(k/b)+2*(M+p-1)*(5+2*ceil((p-1)/h))+2*ceil(p/b)
        W=max(k+L*p+p+n+m,k+L*(p+1)+p+2*h+4,k+max(2*p,k)+4)
        cases[name]=dict(p=p,kappa=k,M=M,Mr=Mr,stored=S,max_rows=L,
                        public_each=2*a*M,public_total=2*a*M*P,CNOT_bound=C,
                        depth_bound=D,register_upper_before_A=W,
                        with_channel_before_A=W+b,central_explicit_bits=M*p+k,
                        online_target=(P*S+5 if name=='Q2' else P*(1<<p)))
    assert cases['Q1']['CNOT_bound']==159093998
    assert cases['Q2']['CNOT_bound']==241739756
    assert cases['Q1']['depth_bound']==26604
    assert cases['Q2']['depth_bound']==27150
    assert cases['Q1']['register_upper_before_A']==571
    assert cases['Q2']['register_upper_before_A']==728
    return cases

def verify_five_plaintexts():
    # The five chosen plaintexts have ten distinct nonzero pairwise
    # differences, so for a fixed nonzero shift there is at most one
    # repeated edge, and distinct edges are disjoint.
    xs=[0,1,2,4,8]
    differences=[xs[i]^xs[j] for i in range(5) for j in range(i)]
    assert len(set(differences))==10
    for delta in range(1,32):
        es=set(tuple(sorted((x,x^delta))) for x in xs)
        assert len(es)>=4
        vertices=[v for e in es for v in e]
        assert len(vertices)==len(set(vertices))
    return 31

def verify_mitm():
    # Finite illustrative tests at small n; the ideal-permutation bound
    # is not guaranteed to be small here. Verify inclusion of the true
    # suffix match, not absence of accidental false matches.
    import random
    rng=random.Random(2304); n=5; t=1; P=1<<t
    for _ in range(100):
        p1=list(range(1<<n)); p2=p1.copy()
        rng.shuffle(p1); rng.shuffle(p2)
        k1,k2=(rng.randrange(1<<n) for _ in range(2))
        xs=(0,2,4,8,16)
        E=[p1[x^k1]^p2[x^k2]^k1^k2 for x in xs]
        A=[tuple(p1[x^((k1>>t)<<t|r)]^((k1>>t)<<t|r) for x in xs) for r in range(P)]
        B=[tuple(E[i]^p2[x^((k2>>t)<<t|r)]^((k2>>t)<<t|r) for i,x in enumerate(xs)) for r in range(P)]
        assert A[k1&(P-1)]==B[k2&(P-1)]
    return 100

if __name__=='__main__':
    counts=rank_exhaustive()
    out={'rank_matrix_counts':counts,'rank_test_total':sum(counts.values()),
        'projection_counterexample':counterexample(),
        'symbolic_soem_candidate_checks':structural_soem(),
        'five_plaintext_edge_checks':verify_five_plaintexts(),
        'small_mitm_true_match_checks':verify_mitm(),
        'logical_resources':resources()}
    print(json.dumps(out,indent=2,ensure_ascii=False))
