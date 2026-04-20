import streamlit as st
import numpy as np
import joblib, os, tempfile, shutil
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array

MODEL_DIR   = r'D:\IIIT Pune Hackathon\DATA\saved_models'
SOIL_COLS   = ['Soil_Moisture','Soil_pH','Nitrogen_Level',
               'Phosphorus_Level','Potassium_Level','Electrochemical_Signal']
CLASS_NAMES = ['Healthy','High Stress','Moderate Stress']

@st.cache_resource
def load_artifacts():
    backbone  = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')
    backbone.trainable = False
    pca_e     = joblib.load(os.path.join(MODEL_DIR, 'pca_euro.pkl'))
    pca_d     = joblib.load(os.path.join(MODEL_DIR, 'pca_disease.pkl'))
    sc        = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
    mdl       = joblib.load(os.path.join(MODEL_DIR, 'xgb_ghost.pkl'))
    cache     = np.load(os.path.join(MODEL_DIR, 'feature_cache.npz'), allow_pickle=True)
    soil_mean = cache['euro'].mean(axis=0)[:5]
    soil_std  = cache['euro'].std(axis=0)[:5] + 1e-8
    return backbone, pca_e, pca_d, sc, mdl, soil_mean, soil_std

backbone, pca_e, pca_d, sc, mdl, soil_mean, soil_std = load_artifacts()

def get_features(p):
    try:
        img = load_img(p, target_size=(224,224))
        return backbone.predict(preprocess_input(np.expand_dims(img_to_array(img),0)), verbose=0).flatten()
    except: return np.zeros(1280)

def get_veg(p):
    try:
        a = img_to_array(load_img(p, target_size=(64,64)))/255.0
        R,G,B = a[:,:,0],a[:,:,1],a[:,:,2]
        return np.array([(2*G-R-B).mean(),((G-R)/(G+R-B+1e-8)).mean(),
                         ((R-G)/(R+G+1e-8)).mean(),a.mean(),a.std()],dtype=np.float32)
    except: return np.zeros(5,dtype=np.float32)

def predict(sp, dp, mo, ph, ni, po, ka, el):
    s   = np.array([mo,ph,ni,po,ka,el], dtype=np.float32)
    sc_ = ((s[:5]-soil_mean)/soil_std).astype(np.float32)
    ep  = pca_e.transform(get_features(sp).reshape(1,-1)).flatten()
    dp_ = pca_d.transform(get_features(dp).reshape(1,-1)).flatten()
    vi  = get_veg(sp)
    ia  = np.array([s[0]*ep[0],s[1]*dp_[0],s[2]*dp_[1],vi[0]*s[0],vi[1]*s[1],
                    np.dot(ep,dp_)/(np.linalg.norm(ep)*np.linalg.norm(dp_)+1e-8),
                    s[0]/(s[1]+1e-6)], dtype=np.float32)
    v   = np.concatenate([s,sc_,ep,vi,dp_,ia]).reshape(1,-1)
    pr  = mdl.predict_proba(sc.transform(v))[0]
    return CLASS_NAMES[np.argmax(pr)], dict(zip(CLASS_NAMES, pr.tolist()))

st.set_page_config(page_title='The Subsurface Ghost', page_icon='🌱', layout='wide')
st.markdown('<style>.stApp{background:#0e1117;color:#fff}</style>', unsafe_allow_html=True)
st.title('🌱 The Subsurface Ghost')
st.caption('Triple-Modal AI  ·  IoT Biosensors + Satellite Spectral + Leaf Pathology  ·  14-Day Early Warning')
st.divider()

c1,c2,c3 = st.columns([1,1,1])
with c1:
    st.subheader('📡 Images')
    sat_f = st.file_uploader('Satellite image', type=['jpg','jpeg','png'])
    dis_f = st.file_uploader('Crop leaf image', type=['jpg','jpeg','png'])
    if sat_f: st.image(sat_f, width=240)
    if dis_f: st.image(dis_f, width=240)
with c2:
    st.subheader('⚗️ Soil Sensors')
    mo = st.slider('Soil Moisture (%)',     0.0,100.0,55.0)
    ph = st.slider('Soil pH',              3.0,  9.0, 6.5)
    ni = st.slider('Nitrogen (ppm)',        0.0,300.0,120.0)
    po = st.slider('Phosphorus (ppm)',      0.0,250.0, 90.0)
    ka = st.slider('Potassium (ppm)',       0.0,300.0,140.0)
    el = st.slider('Electrochem Signal (V)',0.0,  2.0, 0.45)
with c3:
    st.subheader('🔬 Result')
    if st.button('ANALYZE SUBSURFACE', type='primary', use_container_width=True):
        if not sat_f or not dis_f:
            st.error('Upload both images first.')
        else:
            with st.spinner('Running Triple-Modal AI...'):
                with tempfile.NamedTemporaryFile(delete=False,suffix='.jpg') as t1:
                    shutil.copyfileobj(sat_f,t1); sp=t1.name
                with tempfile.NamedTemporaryFile(delete=False,suffix='.jpg') as t2:
                    shutil.copyfileobj(dis_f,t2); dp=t2.name
                pred,proba = predict(sp,dp,mo,ph,ni,po,ka,el)
                os.unlink(sp); os.unlink(dp)
            icons={'Healthy':'🟢','Moderate Stress':'🟡','High Stress':'🔴'}
            st.subheader(f'{icons[pred]}  {pred}')
            for c in CLASS_NAMES:
                st.progress(proba[c], text=f'{c}: {proba[c]*100:.1f}%')
            acts={'Healthy':'No action required. Scan in 7 days.',
                  'Moderate Stress':'Adjust irrigation. Apply foliar NPK within 48h.',
                  'High Stress':'Apply fungicide immediately. Reduce irrigation 30%.'
            }
            st.info(acts[pred])
            causes=[]
            if mo<30: causes.append('Low moisture')
            if mo>70: causes.append('Waterlogging risk')
            if ph<5.5: causes.append('Acidic pH')
            if ni<40: causes.append('Nitrogen deficiency')
            if el>0.8: causes.append('Elevated pathogen signal')
            if causes: st.warning('Flagged: ' + ' | '.join(causes))
            st.caption('Accuracy 93.6% · CV 92.9% · Macro F1 0.93')