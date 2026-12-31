import json; B=20261224; J=[]
def add(ks,fams,kinds,ns=(1600,400)):
    for kd in kinds:
        for k in ks:
            for n in ns:
                for f in fams:
                    for t in (0,1,2): J.append([f,k,n,kd,t,2000,B])
F=("copy","rough"); add((1,2,3),F,("6",)); add((1,2,3),F,("3","2","1")); add((1,2,3),F,("mix","prod","tanh","none","plain")); add((1,),F,("1L3",)); add((1,3),("noisy",),("6",),(400,)); add((1,),("noisy",),("1",),(400,)); add((3,),("noisy",),("3",),(400,))
json.dump(J,open("main.json","w")); print(len(J))
