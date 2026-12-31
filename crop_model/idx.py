import sys,os,pickle,zipfile,io; sys.path.insert(0,'../cybench'); import rc
z=zipfile.ZipFile(io.BufferedReader(rc.R(rc.U,rc.n),1<<20)); L=[(i.filename,i.header_offset,i.compress_size,i.file_size) for i in z.infolist() if not i.is_dir() and '__MACOSX' not in i.filename]
pickle.dump(L,open('/root/d/cy/idx.pkl','wb'))
for i in L:
    if 'maize' in i[0] and ('meteo_' in i[0] or 'calendar' in i[0] and '_FR' in i[0] or 'location' in i[0] and '_FR' in i[0]): print(i[0],round(i[2]/1e6,1),round(i[3]/1e6))
print({os.path.basename(i[0]).split('_maize')[0] for i in L if 'maize' in i[0]})
