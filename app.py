import os,time,threading,logging
from contextlib import asynccontextmanager
import requests,joblib,tensorflow as tf
from fastapi import FastAPI,HTTPException,Response
from prometheus_client import Gauge,generate_latest,CONTENT_TYPE_LATEST
from common import *
MODE=os.getenv('MODE','replay'); URL=os.getenv('PROMETHEUS_URL','http://prometheus:9090')
current=Gauge('ml_current','Current input metric',['server','feature'])
forecast=Gauge('ml_forecast','Forecast value by lead time',['server','feature','lead_seconds'])
score=Gauge('ml_anomaly_score','Higher means more unusual',['server']); flag=Gauge('ml_anomaly_flag','Isolation Forest anomaly flag',['server']); ready=Gauge('ml_data_ready','Complete recent input window available',['server']); origin=Gauge('ml_source_timestamp','Source observation Unix timestamp',['server'])
state={}; lock=threading.Lock(); stop=threading.Event()

def live(server):
    end=int(time.time())//STEP*STEP-STEP; start=end-(WINDOW-1)*STEP
    frame=pd.DataFrame(index=range(start,end+1,STEP))
    for name in FEATURES:
        r=requests.get(URL+'/api/v1/query_range',params={'query':CONFIG['features'][name],'start':start,'end':end,'step':STEP},timeout=10); r.raise_for_status(); payload=r.json()
        if payload['status']!='success': raise ValueError(name)
        matches=[v for v in payload['data']['result'] if v['metric'].get('server')==server]
        if len(matches)!=1: raise ValueError(f'{server}: expected one series for {name}, got {len(matches)}')
        frame[name]=pd.Series({int(t):float(v) for t,v in matches[0]['values']})
    if not np.isfinite(frame[FEATURES].to_numpy()).all(): raise ValueError('Incomplete live window')
    return frame,end

def worker():
    bundle=joblib.load(ROOT/'models/anomaly.joblib'); scaler=bundle['scaler']; forest=bundle['forest']; model=tf.keras.models.load_model(ROOT/'models/forecast.keras',compile=False)
    servers=os.getenv('SERVERS','server1,server2,server3' if MODE=='replay' else 'server1').split(','); groups={s:g.reset_index(drop=True) for s,g in dataset().groupby('server')} if MODE=='replay' else {}; cursors={s:WINDOW for s in servers}
    while not stop.is_set():
        for s in servers:
            try:
                if MODE=='replay':
                    g=groups[s]; i=cursors[s]; frame=g.iloc[i-WINDOW:i]; cursors[s]=i+1 if i<len(g) else WINDOW
                    if len(frame)!=WINDOW or not (frame.timestamp.diff().dropna().dt.total_seconds()==STEP).all(): raise ValueError('Gap in replay')
                    stamp=int(frame.timestamp.iloc[-1].timestamp())
                else: frame,stamp=live(s)
                a=scaler.transform(frame[FEATURES]); p=model(a[None].astype('float32'),training=False).numpy()[0]*scaler.scale_[IDX]+scaler.mean_[IDX]; p=np.maximum(p,0); p[:,:2]=np.minimum(p[:,:2],100)
                sc=float(-forest.decision_function(a[-1:])[0]); f=int(sc>0); values={k:float(frame[k].iloc[-1]) for k in FEATURES}
                for k,v in values.items(): current.labels(s,k).set(v)
                for j,row in enumerate(p):
                    for k,v in zip(TARGETS,row): forecast.labels(s,k,str((j+1)*STEP)).set(float(v))
                score.labels(s).set(sc); flag.labels(s).set(f); origin.labels(s).set(stamp); ready.labels(s).set(1)
                with lock: state[s]={'mode':MODE,'source_timestamp':stamp,'current':values,'anomaly_score':sc,'anomaly':bool(f),'forecast':[{'lead_seconds':(j+1)*STEP,**dict(zip(TARGETS,map(float,row)))} for j,row in enumerate(p)]}
            except Exception as e:
                ready.labels(s).set(0); logging.warning('%s: %s',s,e)
                with lock: state[s]={'error':str(e),'mode':MODE}
        stop.wait(STEP)

@asynccontextmanager
async def lifespan(app):
    if not (ROOT/'models/forecast.keras').exists() or not (ROOT/'models/anomaly.joblib').exists(): raise RuntimeError('Run train.py first')
    stop.clear(); t=threading.Thread(target=worker,daemon=True); t.start(); yield; stop.set(); t.join(timeout=2)
app=FastAPI(title='Intelligent Server Monitoring',lifespan=lifespan)
@app.get('/health')
def health():
    with lock: return {'mode':MODE,'servers':state}
@app.get('/predict/{server}')
def predict(server:str):
    with lock: result=state.get(server)
    if not result or 'error' in result: raise HTTPException(503,'No complete window available')
    return result
@app.get('/evaluation')
def evaluation(): return json.loads((ROOT/'models/evaluation.json').read_text())
@app.get('/metrics')
def metrics(): return Response(generate_latest(),media_type=CONTENT_TYPE_LATEST)
