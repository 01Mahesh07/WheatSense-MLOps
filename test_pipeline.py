import json
from pathlib import Path
import numpy as np
import pytest
from train import build_model, load_data, FEATURES, OUT

def test_data():
    df,_=load_data(); assert len(df)==210; assert len(FEATURES)==7

def test_model_shape():
    rng=np.random.default_rng(42); x=rng.normal(size=(8,7)).astype('float32'); m=build_model(x,[16,8],0,.001); p=m.predict(x,verbose=0); assert p.shape==(8,3); np.testing.assert_allclose(p.sum(1),1,atol=1e-5)

def test_saved_model():
    import keras
    if not (OUT/'wheat.keras').exists(): pytest.skip('Train first')
    m=keras.models.load_model(OUT/'wheat.keras'); df,_=load_data(); p=m.predict(df[FEATURES].iloc[:3].to_numpy(dtype='float32'),verbose=0); assert p.shape==(3,3); assert np.isfinite(p).all(); np.testing.assert_allclose(p.sum(1),1,atol=1e-5)
    metrics=json.loads((OUT/'metrics.json').read_text()); assert metrics['train_n']+metrics['validation_n']+metrics['test_n']==210
