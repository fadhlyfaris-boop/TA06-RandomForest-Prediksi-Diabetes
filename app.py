import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Risiko Diabetes", page_icon="🩺", layout="wide")

@st.cache_resource
def load():
    model = joblib.load("model_rf.joblib")
    meta = json.load(open("model_meta.json"))
    return model, meta

model, meta = load()
feats = meta["features"]

st.title("🩺 Prediksi Risiko Diabetes dengan Random Forest")
st.caption(f"Model: {meta['n_estimators']} pohon, max_depth = {meta['max_depth']} | "
           f"Akurasi uji: {meta['acc_test']:.1%} | Recall kelas diabetes: {meta['recall_positive']:.1%}")

tab1, tab2 = st.tabs(["Prediksi", "Feature Importance"])

with tab1:
    st.subheader("Masukkan data pasien")
    cols = st.columns(2)
    values = {}
    for i, f in enumerate(feats):
        lo, hi, med = meta["min"][i], meta["max"][i], meta["median"][i]
        with cols[i % 2]:
            values[f] = st.slider(f, float(lo), float(hi), float(med))
    if st.button("Prediksi", type="primary"):
        x = pd.DataFrame([values])[feats]
        proba = float(model.predict_proba(x)[0][1])
        st.metric("Probabilitas risiko diabetes", f"{proba:.1%}")
        st.progress(min(max(proba, 0.0), 1.0))
        if proba >= 0.5:
            st.error("Risiko TINGGI. Disarankan pemeriksaan lanjutan ke tenaga medis.")
        elif proba >= 0.3:
            st.warning("Risiko SEDANG. Perhatikan pola makan dan lakukan cek berkala.")
        else:
            st.success("Risiko RENDAH menurut model.")
        st.caption("Alat ini hanya untuk tujuan edukasi dan bukan pengganti diagnosis dokter.")

with tab2:
    imp = pd.Series(meta["importance"]).sort_values(ascending=True).tail(10)
    st.bar_chart(imp, horizontal=True)
