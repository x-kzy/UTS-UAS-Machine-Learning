# UAS Machine Learning | Project B10

**Deteksi Anomali pada Data Sensor dan Kondisi Mesin Industri Menggunakan Dataset MetroPT-3**

Kelompok 5 · IF-B Pagi · Universitas Mikroskil

[**Kembali ke menu UTS dan UAS**](../README.md) | [**Notebook Google Colab**](https://colab.research.google.com/drive/1sM1pIQU-2STOeFrISnTmqgN48bssi2r-?usp=sharing) | [**Notebook final (.ipynb)**](notebooks/UAS_Data_Sensor_dan_Kondisi_Mesin_Industri_B10_Kelompok5_Finale_Akhir.ipynb) | [**Laporan final UAS (PDF)**](reports/final_report/Laporan_UAS_MILESTONE_B_10_ML_KELOMPOK_5.pdf)

## Identitas
| Nama | NIM |
|---|---|
| Havidz Andrian | 231111899 |
| Fikri Anwar | 231112145 |
| Purba Tua Siregar | 231112463 |

Dosen pengampu: Dr. Al Hamidy Hazidar, S.Kom., M.I.T.

## Milestone UAS (M2-M7)
Klik laporan per minggu untuk membuka PDF lengkap, termasuk cover, capaian dan bukti asli. M7 meliputi dua pertemuan.

| Minggu | Milestone | Fokus | Laporan PDF | Dokumentasi |
|---:|---|---|---|---|
| 9 | M2 | Review UTS, baseline dan pengembangan GMM | [Buka PDF](reports/M2/Milestone_2_Minggu_09.pdf) | [Bukti hasil](reports/M2/README.md) |
| 10 | M3 | Analisis distribusi, rekayasa dan seleksi fitur | [Buka PDF](reports/M3/Milestone_3_Minggu_10.pdf) | [Bukti hasil](reports/M3/README.md) |
| 11 | M4 | Pengembangan One-Class SVM dan perbandingan lima model | [Buka PDF](reports/M4/Milestone_4_Minggu_11.pdf) | [Bukti hasil](reports/M4/README.md) |
| 12 | M5 | Diagnosis kesalahan, segmen, threshold, label dan robustness | [Buka PDF](reports/M5/Milestone_5_Minggu_12.pdf) | [Bukti hasil](reports/M5/README.md) |
| 13 | M6 | Tuning, matriks perbandingan, pembekuan model dan benchmark | [Buka PDF](reports/M6/Milestone_6_Minggu_13.pdf) | [Bukti hasil](reports/M6/README.md) |
| 14 | M7 | Interpretasi global/lokal, evaluasi ulang dan diagnosis F04 | [Buka PDF](reports/M7/Milestone_7_Minggu_14.pdf) | [Bukti hasil](reports/M7/README.md) |
| 15 | M7 | Reproduksibilitas, hasil akhir UTS-UAS dan kesimpulan | [Buka PDF](reports/M7/Milestone_7_Minggu_15.pdf) | [Bukti hasil](reports/M7/README.md) |

## Ringkasan hasil akhir
| Periode | Versi | AP | ROC-AUC | Precision | Recall | F1 | Interval |
|---|---|---:|---:|---:|---:|---:|---:|
| Validasi | UTS | 0.2974 | 0.9818 | 0.1499 | 0.9918 | 0.2604 | 2/2 |
| Validasi | UAS | 0.3008 | 0.9825 | 0.1566 | 0.9780 | 0.2700 | 2/2 |
| Benchmark | UTS | 0.8685 | 0.9939 | 0.3362 | 0.9872 | 0.5016 | 2/2 |
| Benchmark | UAS | 0.8659 | 0.9927 | 0.3366 | 0.8928 | 0.4888 | 1/2 |

Model final UAS: PCA + K-Means (2 cluster, PCA 90%; 10 fitur input menjadi 5 dimensi; P99,9, persistensi 6). Model dipilih pada validasi; benchmark tidak dipakai untuk tuning. Dengan aturan alarm P99/k=3 yang sama seperti UTS, F1 benchmark UAS 0.5177, dibanding UTS 0.5016. Aturan akhir UAS mengurangi alarm luar laporan 1.218 menjadi 1.100, tetapi FN proxy naik 8 menjadi 67 dan F04 tidak terdeteksi. Hasil berasal dari notebook Section 14 dan 18.

![Perbandingan UTS dan UAS](results/figures/M7-W15/18_uts_uas_metrik__c67_o04.png)

## Navigasi repository
| Bagian | Tautan |
|---|---|
| Dokumentasi | [Overview](docs/project_overview.md) · [Masalah](docs/problem_formulation.md) · [Dataset](docs/dataset_description.md) · [Referensi](docs/references.md) |
| Dataset | [Cara memperoleh dataset](data/README.md) |
| Notebook | [9 notebook tahapan dan notebook final](notebooks/README.md) |
| Kode | [src](src/) |
| Eksperimen | [Baseline](experiments/baseline/) · [Kandidat](experiments/candidate_models/) · [Fitur](experiments/feature_experiments/) · [Tuning](experiments/hyperparameter_tuning/) · [Perbandingan](experiments/model_comparison/) |
| Hasil | [Grafik, tabel, evaluasi, error analysis](results/README.md) |
| Model | [Konfigurasi](models/model_config.json) · [Cara menghasilkan artifact model](models/final_model/README.md) |
| Laporan | [7 PDF milestone dan laporan final](reports/README.md) |
| Reproduksibilitas | [Environment](reproducibility/environment.txt) · [Random state](reproducibility/random_state.md) · [Config](reproducibility/experiment_config.json) · [Cara run](reproducibility/run_instructions.md) |

## Cara menjalankan
Buka notebook final di Colab dan pilih Run all, atau ikuti [panduan lokal](reproducibility/run_instructions.md).

**Bukti asli, bukan data buatan:** notebook final dan laporan PDF asli tidak berubah; grafik PNG dan tabel tampilan diekstrak dari output notebook. Dataset besar serta file model joblib tidak ada pada lampiran; keduanya dihasilkan atau diperoleh saat notebook dijalankan. Tidak ada klaim kesiapan produksi. Seluruh label anomali evaluasi merupakan proxy laporan gangguan.

<details>
<summary>Provenance dan integritas data</summary>

- Notebook SHA-256: `157fdb12515a8822ae8943c722783d0fd09d06232772a7629674fe8b512fe76a`
- Laporan PDF SHA-256: `d1891f350b55924334a113cbb8a29d81124c71a7dafb871fac678956b6a6a017`
- [Manifest seluruh output](results/output_manifest.json)
- Artefak PDF milestone memuat bagian asli laporan final dan ringkasan yang bersumber dari laporan/notebook.
</details>
