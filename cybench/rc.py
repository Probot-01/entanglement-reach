import io,zipfile,urllib.request,collections,sys
U="https://zenodo.org/api/records/17279151/files/cybench-data.zip/content"
class R(io.RawIOBase):
    def __init__(s,u,n): s.u,s.n,s.p=u,n,0; s.c={}
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def get(s,a,b):
        for k in range(6):
            try: return urllib.request.urlopen(urllib.request.Request(s.u,headers={"Range":f"bytes={a}-{b-1}"}),timeout=60).read()
            except Exception as e: err=e; import time; time.sleep(2*k+1)
        raise err
    def read(s,n=-1):
        n=s.n-s.p if n<0 else min(n,s.n-s.p); d=s.get(s.p,s.p+n) if n else b""; s.p+=len(d); return d
    def readinto(s,b):
        d=s.read(len(b)); b[:len(d)]=d; return len(d)
import re
n=int(urllib.request.urlopen(urllib.request.Request(U,headers={"Range":"bytes=0-0"})).headers["Content-Range"].split("/")[1])
if __name__=="__main__":
    z=zipfile.ZipFile(io.BufferedReader(R(U,n),1<<20)); L=[i for i in z.infolist() if not i.is_dir() and "__MACOSX" not in i.filename]
    c=collections.defaultdict(lambda:[0,0,9e99,0])
    for i in L:
        k="/".join(i.filename.split("/")[:-1]); v=c[k]; v[0]+=1; v[1]+=i.compress_size; v[2]=min(v[2],i.header_offset); v[3]=max(v[3],i.header_offset)
    for k,v in c.items(): print(k,v[0],round(v[1]/1e6,1),"MB span",round((v[3]-v[2])/1e6))
    import pickle; pickle.dump([(i.filename,i.header_offset,i.compress_size,i.file_size) for i in L],open("/tmp/ds/maize/idx.pkl","wb"))
    for i in L:
        if "GroundTruth" in i.filename and i.filename.endswith(("csv","xlsx")): open("/tmp/ds/maize/"+i.filename.split("/")[-1],"wb").write(z.read(i))
