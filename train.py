import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import joblib
from common import *

def main():
    tf.keras.utils.set_random_seed(42)
    d=dataset(); parts=[[],[],[]]
    for _,g in d.groupby('server'):
        n=len(g); a=int(n*.7); b=int(n*.85)
        for p,v in zip(parts,[g.iloc[:a],g.iloc[a:b],g.iloc[b:]]): p.append(v)
    train=pd.concat(parts[0]); normal=train[train.fault_any==0]
    scaler=StandardScaler().fit(train[FEATURES])
    forest=IsolationForest(n_estimators=200,contamination=.01,random_state=42,n_jobs=-1).fit(scaler.transform(normal[FEATURES]))
    sets=[]
    for groups in parts:
        pairs=[windows(g,scaler) for g in groups]; pairs=[p for p in pairs if len(p[0])]
        sets.append(tuple(np.concatenate([p[i] for p in pairs]) for i in (0,1)))
    (x,y),(vx,vy),(tx,ty)=sets
    model=tf.keras.Sequential([tf.keras.Input((WINDOW,len(FEATURES))),tf.keras.layers.LSTM(64,return_sequences=True),tf.keras.layers.Dropout(.2),tf.keras.layers.LSTM(32),tf.keras.layers.Dense(HORIZON*len(TARGETS)),tf.keras.layers.Reshape((HORIZON,len(TARGETS)))])
    model.compile(optimizer='adam',loss='mse')
    model.fit(x,y,validation_data=(vx,vy),epochs=int(os.getenv('EPOCHS','20')),batch_size=64,callbacks=[tf.keras.callbacks.EarlyStopping(patience=4,restore_best_weights=True)])
    pred=model.predict(tx,verbose=0); base=np.repeat(tx[:,-1:,IDX],HORIZON,axis=1)
    scale=scaler.scale_[IDX]; mean=scaler.mean_[IDX]
    actual=ty*scale+mean; forecast=np.maximum(pred*scale+mean,0); forecast[:,:,:2]=np.minimum(forecast[:,:,:2],100)
    baseline=base*scale+mean
    report={k:{'mae':float(np.abs(forecast[:,:,i]-actual[:,:,i]).mean()),'rmse':float(np.sqrt(np.mean((forecast[:,:,i]-actual[:,:,i])**2))),'baseline_mae':float(np.abs(baseline[:,:,i]-actual[:,:,i]).mean())} for i,k in enumerate(TARGETS)}
    test=pd.concat(parts[2]); flags=forest.predict(scaler.transform(test[FEATURES]))==-1
    report['test_anomaly_fraction']=float(flags.mean()); report['test_fault_count']=int(test.fault_any.sum())
    out=ROOT/'models'; out.mkdir(exist_ok=True)
    model.save(out/'forecast.keras'); joblib.dump({'scaler':scaler,'forest':forest},out/'anomaly.joblib'); (out/'evaluation.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
