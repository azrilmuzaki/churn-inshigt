# Churn Insight

Aplikasi dashboard untuk analisis dan prediksi customer churn pada dataset Telco Customer Churn. Dashboard membandingkan model Random Forest dan XGBoost, menampilkan metrik evaluasi, serta memperkirakan risiko churn dari profil pelanggan.

## Fitur

- Prediksi probabilitas churn dengan Random Forest atau XGBoost.
- Perbandingan accuracy, precision, recall, F1-score, dan ROC-AUC.
- Visualisasi confusion matrix, kurva ROC, dan feature importance.
- Eksplorasi tingkat churn berdasarkan karakteristik pelanggan.

## Menjalankan aplikasi

Gunakan Python 3.10 atau lebih baru. Buat dan aktifkan virtual environment, lalu jalankan:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Model terlatih, metrik, dataset, dan visualisasi tersedia di folder `model/`, `data/`, dan `hasil/`.

Untuk melatih ulang model dan membuat ulang hasil evaluasi:

```bash
python train.py
```
