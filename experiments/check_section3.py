"""Small exhaustive checks of the Section 3 phase-sampling identities.

This tests finite examples, not a substitute for the general proofs.
Run: python3 verification/check_section3.py
No third-party packages are required.
"""
from itertools import permutations, product
from fractions import Fraction

def parity(x):
    return x.bit_count() & 1

def xor_all(values):
    r = 0
    for v in values:
        r ^= v
    return r

def fourier_prob(phase, z):
    N = (len(phase) - 1).bit_length()
    a = sum((-1)**(phase[u] ^ parity(z & u)) for u in range(1 << N))
    return Fraction(a*a, 1 << (2*N))

def build_function(n, s, labels):
    reps = sorted({min(x, x ^ s) for x in range(1 << n)})
    d = dict(zip(reps, labels))
    return [d[min(x,x^s)] for x in range(1 << n)]

def phase_checks(n, t, m, s, f):
    N, P = n-t, 1 << t
    s1 = s >> t
    F = [xor_all(f[(u << t)|w] for w in range(P)) for u in range(1<<N)]
    assert all(F[u] == F[u^s1] for u in range(1<<N))
    if not s1:
        assert not any(F)
    candidates = [w for w in range(1,P) if f[w]==f[0]]
    assert candidates == ([s & (P-1)] if not s1 else [])
    if s1:
        assert [w for w in range(P) if f[w]==f[s1<<t]] == [s & (P-1)]
    for d in range(1 << N):
        collision = Fraction(sum(F[u]==F[u^d] for u in range(1<<N)),1<<N)
        all_prob = Fraction(0)
        for lam in range(1<<m):
            phase = [parity(v & lam) for v in F]
            probs = [fourier_prob(phase,z) for z in range(1<<N)]
            assert sum(probs)==1
            assert all(p==0 for z,p in enumerate(probs) if parity(z&s1))
            all_prob += sum(p for z,p in enumerate(probs) if not parity(z&d))
        assert all_prob/(1<<m) == (1+collision)/2

def toeplitz_hash(v,m,ell,seed,offset):
    value=offset
    for i in range(ell):
        for j in range(m):
            if ((seed>>(i-j+m-1))&1) and ((v>>j)&1):
                value ^= (1<<i)
    return value

def hash_checks():
    # n=3, t=1, m=2: all 4 output values in each
    # incorrect direction when s1 != 0.
    m,ell,P=2,3,2
    outputs=tuple(range(1<<m))
    count=odd=one=0
    for seed,off in product(range(1<<(m+ell-1)),range(1<<ell)):
        X=sum(toeplitz_hash(v,m,ell,seed,off)==0 for v in outputs)
        count+=1
        odd+=X%2
        one+=X==1
    assert Fraction(one,count)>Fraction(1,4)
    assert Fraction(odd,count)<=Fraction(1,2)
    # Exhaustive pairwise independence of distinct output labels.
    for v in outputs:
        for vp in outputs:
            if v==vp: continue
            counts={}
            for seed,off in product(range(1<<(m+ell-1)),range(1<<ell)):
                p=(toeplitz_hash(v,m,ell,seed,off),toeplitz_hash(vp,m,ell,seed,off))
                counts[p]=counts.get(p,0)+1
            assert len(counts)==(1<<ell)**2 and len(set(counts.values()))==1
    print("PASS: exact Toeplitz pairwise independence and parity bounds")

def main():
    cases=0
    for s in range(1,8):
        for labels in permutations(range(4)):
            f=build_function(3,s,labels)
            phase_checks(3,1,2,s,f)
            cases+=1
    print(f"PASS: {cases} strict Simon functions: aggregation, zero-prefix check, suffix match, Fourier identity")
    hash_checks()

if __name__=="__main__":
    main()
