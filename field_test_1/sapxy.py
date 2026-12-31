import re; s=open('sapmd.py').read().split("import struct,zlib")[0]; exec(s); import struct,zlib
R=rc.R(U,n); M=pd.read_csv('../field_test_1/sapfluxnet_sites.csv')
def g(f):
    i=I[P+f+'_site_md.csv']; b=R.get(i.header_offset,i.header_offset+i.compress_size+400); a,x=struct.unpack('<HH',b[26:30]); b=b[30+a+x:30+a+x+i.compress_size]; d=pd.read_csv(io.BytesIO(zlib.decompress(b,-15) if i.compress_type==8 else b)); return d.si_lat[0],d.si_long[0],str(d.si_name[0])[:40]
with ThreadPoolExecutor(6) as p: M[['lat','lon','name']]=list(p.map(g,M.file))
M.to_csv('/root/d/sap_xy.csv',index=False); r=np.pi/180
def km(a,b): return 6371*2*np.arcsin(np.sqrt(np.sin((a.lat-b.lat)*r/2)**2+np.cos(a.lat*r)*np.cos(b.lat*r)*np.sin((a.lon-b.lon)*r/2)**2))
te=M[M.role=='reserved, TEST']; tr=M[M.role.str.contains('training')]; q=[(round(km(a,b),1),a.site,b.site,a['name'],b['name']) for _,a in te.iterrows() for _,b in tr.iterrows()]; q=sorted(x for x in q if x[0]<50); print('test-training pairs within 50 km'); [print(x) for x in q]
v=[(round(km(a,b),1),a.site,b.site) for i,a in te.iterrows() for j,b in te.iterrows() if i<j]; print('test-test within 50 km',sorted(x for x in v if x[0]<50)); print(te.site.str[:3].value_counts().to_dict())
