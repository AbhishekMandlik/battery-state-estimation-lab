import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

FEATURES=['voltage','temperature','elapsed_s']
RESULTS={'KNN':.011,'FNN':.025,'LightGBM':.029,'LSTM':.042,'CatBoost':.043,'LightGBMXT':.048,'XGBoost':.055,'Gradient Boosting':.079,'MLP':.160}

def simulate(capacity=2.0,current=1.0,ambient=25.,noise=.01,health=.9,initial=.15,seed=42):
    rng=np.random.default_rng(seed)
    t=np.arange(0,3601,30,dtype=float)
    soc=np.minimum(initial+current*t/(3600*capacity*health),1.)
    i=np.where(soc<1,current,0.)
    # Illustrative voltage and thermal relationships, not a calibrated electrochemical model.
    voltage=3.1+1.05*soc+.08*current*(1/health)+.002*(ambient-25)+rng.normal(0,noise,len(t))
    temp=ambient+2*current**2*(1-np.exp(-t/1000))/health+rng.normal(0,.1,len(t))
    measured_i=i+rng.normal(0,noise,len(t))
    cc=np.r_[initial,initial+np.cumsum(measured_i[:-1]*np.diff(t))/(3600*capacity*health)]
    return pd.DataFrame(dict(elapsed_s=t,voltage=voltage,temperature=temp,current=measured_i,soc=soc,coulomb_soc=np.clip(cc,0,1)))

def dataset(seed=42):
    rng=np.random.default_rng(seed); rows=[]
    for b in range(24):
        cap=rng.uniform(1.8,2.3); health=rng.uniform(.72,1.); ambient=rng.uniform(18,36)
        for c in range(3):
            d=simulate(cap,rng.uniform(.45,1.6),ambient,.015,health,rng.uniform(.05,.35),seed+b*100+c)
            d['battery_id']=f'B{b:02}';d['cycle_id']=f'B{b:02}-{c}'; rows.append(d)
    return pd.concat(rows,ignore_index=True)

def evaluate(d,split='Unseen batteries',k=2,seed=42):
    needed=FEATURES+['soc','battery_id','cycle_id']; d=d[needed].copy()
    for c in FEATURES+['soc']: d[c]=pd.to_numeric(d[c],errors='raise')
    if d.isna().any().any() or not np.isfinite(d[FEATURES+['soc']].to_numpy()).all(): raise ValueError('Missing or non-finite values are not supported.')
    if not d.soc.between(0,1).all(): raise ValueError('soc must be a fraction between 0 and 1.')
    if split=='Random rows': tr,te=train_test_split(np.arange(len(d)),test_size=.25,random_state=seed)
    else:
        groups=d['battery_id'] if split=='Unseen batteries' else d['cycle_id']
        if groups.nunique()<2: raise ValueError('At least two distinct groups are required.')
        tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(d,groups=groups))
    if len(tr)<k: raise ValueError('Training rows must exceed or equal K.')
    x=d[FEATURES]; y=d.soc
    models={'KNN':make_pipeline(StandardScaler(),KNeighborsRegressor(n_neighbors=k)), 'Ridge':make_pipeline(StandardScaler(),Ridge(alpha=1.)), 'Random forest':RandomForestRegressor(n_estimators=60,min_samples_leaf=3,random_state=seed,n_jobs=2)}
    out=d.iloc[te].copy(); metrics=[]
    for name,m in models.items():
        m.fit(x.iloc[tr],y.iloc[tr]); p=np.clip(m.predict(x.iloc[te]),0,1);out[name]=p
        metrics.append(dict(model=name,MAE=mean_absolute_error(y.iloc[te],p),RMSE=np.sqrt(mean_squared_error(y.iloc[te],p))))
    return pd.DataFrame(metrics).sort_values('MAE'),out,len(tr),len(te),len(set(d.iloc[tr].battery_id)&set(d.iloc[te].battery_id))

def dispatch(capacity=10., health=.85, initial=.5, reserve=.2, ceiling=.85, power=3., demand_scale=1., solar_scale=1., protect=True):
    """Illustrative one-day AC-bus energy balance; no degradation prediction."""
    h=np.arange(24); demand=demand_scale*(1.1+1.6*np.exp(-((h-8)/2.5)**2)+2.5*np.exp(-((h-19)/3)**2)); solar=solar_scale*5*np.maximum(0,np.sin(np.pi*(h-6)/12)); usable=capacity*health; e=initial*usable; eta=.95; rows=[]
    floor=reserve if protect else 0.; top=ceiling if protect else 1.; limit=power*health if protect else power
    for t,l,g in zip(h,demand,solar):
        direct=min(l,g); deficit=l-direct; surplus=g-direct; charge=min(surplus,limit,max(0,top*usable-e)/eta); discharge=min(deficit,limit,max(0,e-floor*usable)*eta); e+=charge*eta-discharge/eta
        grid=deficit-discharge; curtailed=surplus-charge
        action='Charge from renewables' if charge>1e-8 else ('Discharge to meet demand' if discharge>1e-8 else ('Preserve battery / use grid' if grid>1e-8 else 'Idle / renewable supply'))
        rows.append(dict(hour=t,demand=l,renewables=g,direct=direct,charge=charge,discharge=discharge,grid=grid,curtailed=curtailed,soc=e/usable,action=action))
    return pd.DataFrame(rows)
