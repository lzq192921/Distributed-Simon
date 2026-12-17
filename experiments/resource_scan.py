#!/usr/bin/env python3
"""Formula-based resource bounds under a common EPR-assisted logical model.
C (= EPR pairs) counts remote CX plus single-qubit state teleportations.
Not a physical runtime simulator or a universal communication lower bound.
"""
import argparse,math,csv,json
from pathlib import Path

def resources(n,m,t,tau,rho,b):
    P=1<<t;N=n-t;ell=t+2
    mt=N-1+tau;mb=N+tau;ml=n-1+tau
    ma=math.ceil((N-1+tau)/(1-math.log2(1+rho))) if rho<1 else None
    rows=[]
    def add(name,M,workers,nodes,W,qmax,qt,rcx,tx,depth,extra=''):
        rows.append(dict(method=name,n=n,m=m,t=t,P=P,N=N,tau=tau,rho=rho,b=b,M=M,workers=workers,
          nodes=nodes,W_register=W,W_with_channel=W+(0 if name=='central' else b),Qmax=qmax,Qtot=qt,
          remote_CX=rcx,teleported_qubits=tx,EPR=rcx+tx,communication_layers=depth,notes=extra))
    layers=2*t*math.ceil(N/b)
    add('central',ml,1,1,n+m,ml,ml,0,0,0,'global oracle assumed; not a sliced-oracle baseline')
    if ma is not None:add('A',ma,P,P,N+m,ma,P*ma,2*ma*N*(P-1),0,ma*layers,'rho is an explicit assumed bound, not free oracle knowledge')
    add('B',mb,P,P,N+m+2*ell-1,2*mb,2*P*mb,2*mb*N*(P-1),0,mb*layers)
    for method,M,W in [('Tan',mt,2*P*m),('Li-Qiu',ml,(P+1)*m+t)]:
        add(method,M,P,P+1,W,2*M,2*P*M,2*M*N*(P-1),2*M*P*m,
          M*(layers+2*math.ceil(P*m/b)),
          'reconstructed schedule, prefix root at worker 0; suffix of Li-Qiu at collector; sorting work excluded')
    add('Mux',ml,P,P,n+m,ml,P*ml,2*ml*n*(P-1),0,2*ml*t*math.ceil(n/b),
        'constructed full-domain phase selector; no sorting/collector output')
    # Equality flags computed in groups, possibly sequential local operations while filling each group.
    add('FlagMux',ml,P,P+1,max(N+m+1,t+min(b,P)),ml,P*ml,
        ml*(2*N*(P-1)+2*P),0,ml*(layers+2*math.ceil(P/b)),
        'constructed full-domain one-hot phase selector; selector holds t bits + up to b scratch flags')
    edges=P-1;degree=1 if P==2 else 2;colours=1 if P==2 else 3
    add('Pair',mb,P,P,N+m+1,degree*mb,2*edges*mb,2*mb*(N+1)*edges,0,2*colours*mb*math.ceil((N+1)/b),
        'constructive pairing baseline; includes worst-case maximum degree and at most three matching schedules')
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for n in [32,64,128]:
        for t in [1,2,4,6,8,10,12,16]:
            if t>=n:continue
            for rho in [0,.01,.05,.1,.25,.5,.75,.9]:
                for b in [1,8,32,128]:
                    rows.extend(resources(n,n,t,40,rho,b))
    with (args.out/'resource_grid.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    ex=[r for rho in [0,.25,.5] for b in [1,128] for r in resources(128,128,10,40,rho,b)]
    (args.out/'illustrative_resources.json').write_text(json.dumps(ex,indent=2))
    for rho in [0,.25,.5]:
        print('rho',rho,'b=1')
        a=resources(128,128,10,40,rho,1)
        for r in a:print(r['method'],r['M'],r['W_register'],r['Qmax'],r['EPR'],r['communication_layers'])
    assert len(rows)==6144
    print('PASS: formula grid',len(rows),'rows')
if __name__=='__main__':main()
