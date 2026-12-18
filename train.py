"""Reproducible training; run from any working directory."""
import os
os.environ.setdefault('KERAS_BACKEND','tensorflow')
import json, hashlib, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import keras
import mlflow
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'artifacts'
FEATURES=['area','perimeter','compactness','kernel_length','kernel_width','asymmetry','groove_length']
CLASSES=['Kama','Rosa','Canadian']
URL='https://archive.ics.uci.edu/ml/machine-learning-databases/00236/seeds_dataset.txt'
SEED=42

def load_data():
    p=ROOT/'data'/'seeds_dataset.txt'
    if not p.exists():
        p.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL,p)
    df=pd.read_csv(p,sep=r'\s+',header=None,names=FEATURES+['label'])
    if df.shape!=(210,8) or not np.isfinite(df.to_numpy()).all() or df.label.value_counts().to_dict()!={1:70,2:70,3:70}:
        raise ValueError('Expected original UCI dataset: 210 finite rows, 70 per class.')
    if df.duplicated().any():
        raise ValueError('Unexpected duplicate rows; inspect source before splitting.')
    return df, hashlib.sha256(p.read_bytes()).hexdigest()

def build_model(x, widths, dropout, lr):
    norm=keras.layers.Normalization(); norm.adapt(x)
    layers=[keras.Input(shape=(7,)),norm]
    for w in widths:
        layers.append(keras.layers.Dense(w,activation='relu',kernel_regularizer=keras.regularizers.l2(0.0001)))
        if dropout: layers.append(keras.layers.Dropout(dropout))
    layers.append(keras.layers.Dense(3,activation='softmax'))
    m=keras.Sequential(layers)
    m.compile(optimizer=keras.optimizers.Adam(lr),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    return m

def save_plot(name):
    plt.tight_layout(); plt.savefig(OUT/name,dpi=160); plt.close()

def main():
    OUT.mkdir(exist_ok=True)
    df, sha=load_data()
    x=df[FEATURES].to_numpy(dtype='float32'); y=df.label.to_numpy(dtype='int32')-1
    idx=np.arange(len(df)); tr,tmp=train_test_split(idx,test_size=.30,stratify=y,random_state=SEED)
    va,te=train_test_split(tmp,test_size=.50,stratify=y[tmp],random_state=SEED)
    assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
    pd.DataFrame({'row':np.r_[tr,va,te],'split':['train']*len(tr)+['validation']*len(va)+['test']*len(te)}).to_csv(OUT/'splits.csv',index=False)
    # EDA uses training observations only, avoiding inspection of held-out cases.
    train=df.iloc[tr].copy(); train['variety']=train.label.map(dict(enumerate(CLASSES,1)))
    sns.countplot(data=train,x='variety',order=CLASSES); plt.title('Training class balance'); save_plot('class_balance.png')
    plt.figure(figsize=(9,7)); sns.heatmap(train[FEATURES].corr(),annot=True,fmt='.2f',cmap='vlag',center=0); plt.title('Training feature correlations'); save_plot('correlations.png')
    sns.scatterplot(data=train,x='area',y='groove_length',hue='variety'); plt.title('Kernel area and groove length'); save_plot('feature_scatter.png')
    train[FEATURES].describe().to_csv(OUT/'feature_summary.csv')
    mlflow.set_tracking_uri('sqlite:///'+str(ROOT/'mlflow.db')); mlflow.set_experiment('WheatSense')
    records=[]; best=None; best_score=-1; best_run=None
    configs=[('small',[16,8],0.,.001),('regularized',[32,16],.15,.001),('deep',[64,32,16],.2,.0005)]
    for name,widths,drop,lr in configs:
        keras.utils.set_random_seed(SEED)
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({'widths':str(widths),'dropout':drop,'learning_rate':lr,'seed':SEED,'batch_size':16,'dataset_sha256':sha,'backend':keras.backend.backend(),'train_n':len(tr),'val_n':len(va),'test_n':len(te)})
            m=build_model(x[tr],widths,drop,lr)
            h=m.fit(x[tr],y[tr],validation_data=(x[va],y[va]),epochs=150,batch_size=16,verbose=0,callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss',patience=15,restore_best_weights=True)])
            for i in range(len(h.history['loss'])):
                mlflow.log_metrics({k:float(v[i]) for k,v in h.history.items()},step=i)
            pred=m.predict(x[va],verbose=0).argmax(1); score=f1_score(y[va],pred,average='macro')
            loss,acc=m.evaluate(x[va],y[va],verbose=0)
            mlflow.log_metrics({'selected_val_macro_f1':score,'selected_val_accuracy':float(acc),'selected_val_loss':float(loss)})
            records.append({'model':name,'val_macro_f1':score,'val_accuracy':float(acc),'val_loss':float(loss),'epochs':len(h.history['loss']),'run_id':run.info.run_id})
            history=pd.DataFrame(h.history); history.to_csv(OUT/f'{name}_history.csv',index=False)
            fig,ax=plt.subplots(1,2,figsize=(10,4)); history[['loss','val_loss']].plot(ax=ax[0]); history[['accuracy','val_accuracy']].plot(ax=ax[1]); fig.suptitle(name+' learning curves'); save_plot(f'{name}_curves.png')
            mlflow.log_artifact(str(OUT/f'{name}_curves.png'))
            if score>best_score:
                best_score=score; best=name; best_run=run.info.run_id; m.save(OUT/'wheat.keras')
    pd.DataFrame(records).to_csv(OUT/'experiments.csv',index=False)
    sns.barplot(data=pd.DataFrame(records),x='model',y='val_macro_f1'); plt.ylim(0,1); plt.title('Validation macro F1 by architecture'); save_plot('comparison.png')
    # Baseline is a reference, not a candidate selected using the test set.
    baseline=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(x[tr],y[tr])
    with mlflow.start_run(run_name='logistic_reference'):
        mlflow.log_param('seed',SEED); mlflow.log_metric('val_macro_f1',f1_score(y[va],baseline.predict(x[va]),average='macro'))
    model=keras.models.load_model(OUT/'wheat.keras'); prob=model.predict(x[te],verbose=0); pred=prob.argmax(1)
    loss,acc=model.evaluate(x[te],y[te],verbose=0)
    report=classification_report(y[te],pred,labels=[0,1,2],target_names=CLASSES,output_dict=True,zero_division=0)
    cm=confusion_matrix(y[te],pred,labels=[0,1,2]); sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=CLASSES,yticklabels=CLASSES); plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.title('Held-out test confusion matrix'); save_plot('confusion_matrix.png')
    predictions=df.iloc[te].reset_index(drop=True).copy(); predictions['predicted']=pred+1; predictions['confidence']=prob.max(1); predictions.to_csv(OUT/'test_predictions.csv',index=False)
    metrics={'selected_model':best,'run_id':best_run,'backend':keras.backend.backend(),'dataset_sha256':sha,'train_n':len(tr),'validation_n':len(va),'test_n':len(te),'test_accuracy':float(acc),'test_loss':float(loss),'test_macro_f1':float(f1_score(y[te],pred,average='macro')),'baseline_val_macro_f1':float(f1_score(y[va],baseline.predict(x[va]),average='macro')),'classification_report':report,'confusion_matrix':cm.tolist(),'feature_ranges':{f:[float(train[f].min()),float(train[f].max())] for f in FEATURES}}
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
    with mlflow.start_run(run_id=best_run):
        mlflow.log_metrics({k:metrics[k] for k in ['test_accuracy','test_loss','test_macro_f1']}); mlflow.log_artifacts(str(OUT))
    print(json.dumps(metrics,indent=2))

if __name__=='__main__': main()
