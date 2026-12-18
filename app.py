import json
from pathlib import Path
import numpy as np
import pandas as pd
import keras
import streamlit as st
ROOT=Path(__file__).resolve().parent
FEATURES=['area','perimeter','compactness','kernel_length','kernel_width','asymmetry','groove_length']
CLASSES=['Kama','Rosa','Canadian']
st.set_page_config(page_title='WheatSense AI',page_icon='🌾')
st.title('🌾 WheatSense AI')
st.caption('Wheat variety classification | Educational MLOps demonstration')
@st.cache_resource
def load(): return keras.models.load_model(ROOT/'artifacts/wheat.keras',compile=False)
try:
    model=load(); metrics=json.loads((ROOT/'artifacts/metrics.json').read_text())
except (FileNotFoundError,ValueError):
    st.error('Model artifacts missing. Run python train.py and commit the generated artifacts before deployment.'); st.stop()
st.write('Enter seven kernel measurements in the same units as the UCI dataset.')
with st.form('prediction'):
    values=[st.number_input(f.replace('_',' ').title(),value=float(v),format='%.4f') for f,v in zip(FEATURES,[15.26,14.84,.871,5.763,3.312,2.221,5.22])]
    submit=st.form_submit_button('Predict variety')
if submit:
    x=np.asarray([values],dtype='float32')
    if not np.isfinite(x).all() or any(v<=0 for v in values) or values[2]>1:
        st.error('Use finite positive measurements and compactness at most 1.')
    else:
        outside=[f for f,v in zip(FEATURES,values) if not metrics['feature_ranges'][f][0]<=v<=metrics['feature_ranges'][f][1]]
        if outside: st.warning('Outside training range: '+', '.join(outside)+'. Prediction may be unreliable.')
        p=model.predict(x,verbose=0)[0]; st.success('Predicted variety: '+CLASSES[int(p.argmax())]); st.metric('Highest model probability',f'{p.max():.1%}'); st.bar_chart(pd.Series(p,index=CLASSES,name='Model probability'))
        if p.max()<.70: st.warning('Low model confidence; obtain further measurements.')
        st.caption('Softmax probabilities are not calibrated guarantees. Not validated for commercial grain grading.')
with st.expander('Model evaluation and provenance'):
    st.write('Architecture:',metrics['selected_model']); st.write('Held-out test accuracy:',f"{metrics['test_accuracy']:.1%}"); st.write('Test macro F1:',f"{metrics['test_macro_f1']:.3f}"); st.write('Training backend:',metrics['backend']); st.write('MLflow run:',metrics['run_id']); st.image(str(ROOT/'artifacts/confusion_matrix.png')); st.markdown('[UCI Seeds dataset](https://archive.ics.uci.edu/dataset/236/seeds)')
