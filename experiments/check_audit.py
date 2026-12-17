#!/usr/bin/env python3
"""Recompute the final audit tables and check saturated sorted-list matching.
Uses only the Python standard library; these finite checks are not security proofs.
"""
from itertools import product
from math import ceil,log2
from check_offline_soem import resources
import json

def bounded_matches(a,b):
    """Input values are tagged by distinct suffix indices. Return at most 2 matches."""
    a=sorted((v,i) for i,v in enumerate(a)); b=sorted((v,j) for j,v in enumerate(b))
    i=j=0; out=[]
    while i<len(a) and j<len(b):
        if a[i][0]<b[j][0]: i+=1; continue
        if a[i][0]>b[j][0]: j+=1; continue
        ii=i+1; jj=j+1
        while ii<len(a) and a[ii][0]==a[i][0]: ii+=1
        while jj<len(b) and b[jj][0]==b[j][0]: jj+=1
        for x in range(i,ii):
            for y in range(j,jj):
                out.append((a[x][1],b[y][1]))
                if len(out)==2: return out
        i,j=ii,jj
    return out

def test_matches():
    lists=list(product(range(3),repeat=4))
    for a in lists:
        for b in lists:
            exact={(i,j) for i,v in enumerate(a) for j,w in enumerate(b) if v==w}
            got=set(bounded_matches(a,b))
            assert got<=exact and len(got)==min(2,len(exact))
    return len(lists)**2

def audit():
    n=m=128; P=1024
    res={}
    for name,c in resources().items():
        M,p,k,L=c['M'],c['p'],c['kappa'],c['max_rows']
        cr=2*M*p*(p+4)+2*p
        C=2*M*(2*p+m)*(P-1)+2*k*P+cr
        W=k+L*(p+m)+p+n+m
        G=M*p*(4*p+2)+2*(p-1)
        total=(P+1)*c['with_channel_before_A']
        res[name]=dict(value_CNOT=C,value_phase_width_before_A=W,rank_Toffoli=G,system_allocation_before_A=total,nominal_sample_key_replicas=total//c['central_explicit_bits'])
    assert list(res['Q1'].values())==[282705134,699,11857740,746200,19]
    assert list(res['Q2'].values())==[365350892,984,26400138,867150,15]
    sensitivity=[]
    for t in (8,9,10,12,16):
        P=1<<t; p=k=n-t; h=p-1; b=p
        gamma=log2(8/5)
        M=ceil((p+k+84)/gamma)
        Mr=ceil((p-1+40)/gamma)
        L=ceil(2*(M+Mr)/P)
        W=max(k+L*p+p+n+m,k+L*(p+1)+p+2*h+4,k+max(2*p,k)+4)+b
        sensitivity.append([t,P,M,L,W,P>=M+p,(n+t)/2,(n-t)/2])
    assert [r[4] for r in sensitivity]==[1336,970,846,720,704]
    return dict(value_baseline=res,sensitivity=sensitivity,sorted_MITM_finite_checks=test_matches())

if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
