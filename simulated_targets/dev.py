import json; J=[]
for st in (4000,2000,1000):
    for k in (1,3):
        for kd in sorted({"6",str(k)},reverse=True):
            for tr in (0,1,2): J.append(["tanh",k,400,kd,tr,st,999])
json.dump(J,open("dev.json","w"))
