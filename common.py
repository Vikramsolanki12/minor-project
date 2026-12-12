import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
CONFIG=json.loads((ROOT/'data/features.json').read_text())
FEATURES=[x for x in CONFIG['features'] if x not in ('app_cpu_cores','app_mem_bytes')]
TARGETS=['cpu_util_pct','mem_used_pct','net_rx_bytes','net_tx_bytes']
IDX=[FEATURES.index(x) for x in TARGETS]
STEP=15
WINDOW=60
HORIZON=20

def dataset():
    d=pd.read_csv(ROOT/'data/all_servers.csv')
    d['timestamp']=pd.to_datetime(d.timestamp,utc=True)
    d[FEATURES]=d[FEATURES].replace([np.inf,-np.inf],np.nan)
    return d.dropna(subset=FEATURES).sort_values(['server','timestamp']).drop_duplicates(['server','timestamp'])

def windows(d,scaler):
    a=scaler.transform(d[FEATURES]).astype('float32')
    t=d.timestamp.astype('int64').to_numpy()//10**9
    x=[]; y=[]
    for i in range(WINDOW,len(a)-HORIZON+1):
        if t[i+HORIZON-1]-t[i-WINDOW] != STEP*(WINDOW+HORIZON-1) or not np.all(np.diff(t[i-WINDOW:i+HORIZON])==STEP): continue
        x.append(a[i-WINDOW:i]); y.append(a[i:i+HORIZON,IDX])
    return np.asarray(x),np.asarray(y)
