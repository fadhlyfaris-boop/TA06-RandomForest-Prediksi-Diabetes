# TA-06 Random Forest - Prediksi Risiko Diabetes

## Isi folder
- `TA06_RandomForest.ipynb`  : preprocessing, Skenario A & B, feature importance, evaluasi
- `app.py`                   : aplikasi web (Streamlit)
- `model_rf.joblib`, `model_meta.json` : DIHASILKAN oleh sel terakhir notebook (jalankan notebook dulu)
- `requirements.txt`

## Cara menjalankan
1. `pip install -r requirements.txt`
2. Jalankan seluruh notebook (Run All) sampai muncul "Tersimpan: model_rf.joblib, model_meta.json"
3. `streamlit run app.py`

## Deploy gratis (Streamlit Community Cloud)
1. Upload semua file (termasuk model_rf.joblib dan model_meta.json) ke repo GitHub publik
2. Buka share.streamlit.io, login GitHub, pilih repo, main file = `app.py`, klik Deploy
3. Salin URL aplikasi ke laporan
