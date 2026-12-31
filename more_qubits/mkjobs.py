import json
T=range(3); F=('copy','rough'); n_=(400,1600)
a=[[f,k,n,q,t,2000,20261224] for k in(1,2,3) for f in F for n in n_ for q in('6c','6z','3c','3z','2z') for t in T]; json.dump(a,open('j6.json','w'))
b=[[f,k,n,q,t,2000,20261230] for k in(1,2) for f in F for n in n_ for q in('8','4','2','1') for t in T]; json.dump(b,open('j8.json','w'))
c=[[f,k,n,q,t,1000,20261230] for q in('12','6','3','2','1') for k in(1,2,3) for f in F for n in n_ for t in T]; json.dump(c,open('j12.json','w')); print(len(a),len(b),len(c))
