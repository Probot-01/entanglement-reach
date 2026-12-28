"""Experiment 2 data: WOFOST 8.1 (water and nitrogen limited) against unlimited, real daily weather, real soil water capacity, random nitrogen and sowing date.
usage: sim.py samples.csv OUT.csv [wind]     samples: id,adm,year,awc,nit,sow (sow = day-of-year offset from the local calendar)"""
import sys, datetime as dt, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from types import SimpleNamespace as NS
import logging; logging.disable(logging.CRITICAL)
from pcse.base import WeatherDataContainer, WeatherDataProvider, ParameterProvider
from pcse.input import YAMLCropDataProvider, WOFOST81SiteDataProvider_Classic
from pcse.models import Wofost81_NWLP_CWB_CNB as NW, Wofost81_PP as PP
from pcse.util import reference_ET
D="/root/d/"; crop=None
es=lambda t:6.108*np.exp(17.27*t/(t+237.3))   # hPa; CY-Bench vpd read as saturation at the daily maximum minus actual
class W(WeatherDataProvider):
    def __init__(s,M,lat,wind):
        super().__init__(); s.latitude,s.longitude,s.elevation=lat,0.,100.; s.angstA,s.angstB=.25,.5
        for r in M.itertuples():
            a,b=r.tmin,max(r.tmax,r.tmin+.1); vap=min(max(.5,es(b)-r.vpd),es((a+b)/2)); rad=min(max(r.rad,1e5),4e7); d=r.date
            e0,es0,et0=reference_ET(d,lat,100.,a,b,rad,vap,wind,.25,.5,"PM")
            s._store_WeatherDataContainer(WeatherDataContainer(LAT=lat,LON=0.,ELEV=100.,DAY=d,IRRAD=rad,TMIN=a,TMAX=b,VAP=vap,WIND=wind,RAIN=min(r.prec/10,25),E0=min(max(e0,0)/10,2.5),ES0=min(max(es0,0)/10,2.5),ET0=min(max(et0,0)/10,2.5),SNOWDEPTH=None),d)
def run(model,w,awc,n,s):
    soil=dict(SMW=.1,SMFCF=.1+awc,SM0=max(.4,.16+awc),CRAIRC=.06,K0=10.,SOPE=10.,KSUB=10.,RDMSOL=120.)
    p=ParameterProvider(cropdata=crop,soildata=soil,sitedata=WOFOST81SiteDataProvider_Classic(WAV=min(60*awc,100),NAVAILI=n,CO2=400.,SMLIM=.1+awc))
    ag=[{s-dt.timedelta(10):{"CropCalendar":dict(crop_name="maize",variety_name="Grain_maize_204",crop_start_date=s,crop_start_type="sowing",crop_end_date=None,crop_end_type="maturity",max_duration=220),"TimedEvents":None,"StateEvents":None}},{s+dt.timedelta(240):None}]
    m=model(p,w,ag); m.run_till_terminate(); o=m.get_summary_output(); return (o[0]["TWSO"] or 0.) if o else np.nan
def init():
    global crop,MET; crop=YAMLCropDataProvider(fpath=D+"wof/"); MET=pd.read_pickle(D+"met.pkl")
def one(a):
    r,wind=a; M=MET[r.adm]; s=dt.date(r.year,1,1)+dt.timedelta(int(r.sos)-1+int(r.sow))
    try:
        q=M[(M.date>=s-dt.timedelta(15))&(M.date<=s+dt.timedelta(245))]; w=W(q,r.lat,wind); g=q[(q.date>=s)&(q.date<s+dt.timedelta(120))]
        return dict(id=r.id,y=run(NW,w,r.awc,r.nit,s),pp=run(PP,w,r.awc,200.,s),rain=g.prec.sum(),temp=(g.tmin+g.tmax).mean()/2,rad=g.rad.mean()/1e6,days=len(g))
    except Exception as e: return dict(id=r.id,err=repr(e)[:150])
if __name__=="__main__":
    import multiprocessing as mp; S=pd.read_csv(sys.argv[1]); wind=float(sys.argv[3]) if len(sys.argv)>3 else 2.
    with mp.Pool(4,init) as p: R=p.map(one,[(NS(**r),wind) for r in S.to_dict("records")],chunksize=10)
    pd.DataFrame(R).to_csv(sys.argv[2],index=False)
