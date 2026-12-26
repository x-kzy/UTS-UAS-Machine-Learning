# Menjalankan ulang eksperimen

## Colab (direkomendasikan)
1. Buka [Notebook final Google Colab](https://colab.research.google.com/drive/1sM1pIQU-2STOeFrISnTmqgN48bssi2r-?usp=sharing) atau upload [file notebook asli](../notebooks/UAS_Data_Sensor_dan_Kondisi_Mesin_Industri_B10_Kelompok5_Finale_Akhir.ipynb).
2. Gunakan runtime Python; pastikan dataset dapat diunduh dari UCI. Jalankan seluruh cell dari awal hingga akhir.
3. Periksa Section 13 untuk pemilihan, Section 14 untuk hasil frozen benchmark, Section 16-16A untuk uji dan model, Section 18 untuk perbandingan akhir.

## Lokal
Dari folder UAS:
```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python src/run_notebook.py
```
Gunakan Python dan dependency sesuai versi yang tersimpan pada [environment.txt](environment.txt). Jika versi pinned tidak tersedia untuk platform, gunakan runtime Colab atau versi kompatibel dan catat perbedaannya. Perintah lokal memerlukan internet untuk unduhan dataset dan kemampuan komputasi yang memadai. Waktu fit bisa berbeda.

Script menjalankan salinan notebook asli dalam kernel Jupyter dengan cell ekspor tambahan untuk menyimpan seluruh TABLES (termasuk show=False). Output runtime, grafik, konfigurasi presisi penuh dan joblib dibuat dari eksekusi aktual, bukan ditulis ulang dari angka laporan. Tidak ada pelatihan ulang saat paket disiapkan.
