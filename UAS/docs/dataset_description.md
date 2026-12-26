# Dataset MetroPT-3

Sumber resmi: [UCI Machine Learning Repository, dataset 791](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset), DOI [10.24432/C5VW3R](https://doi.org/10.24432/C5VW3R).

Data mentah: 1.516.948 baris, 15 sensor (7 analog dan 8 digital), satu APU. Jendela 5 menit, minimum 20 sampel, jeda maksimal 60 detik, missing maksimal 10%. Pembagian temporal menggunakan embargo; 50.276 jendela benar-benar digunakan.

| Bagian | Jendela total | Dipakai | Gugur kualitas | Positif dipakai |
|---|---:|---:|---:|---:|
| Train | 5760 | 4982 | 778 | 0 |
| Kalibrasi | 2591 | 2093 | 498 | 0 |
| Validasi | 26495 | 21286 | 5209 | 364 |
| Benchmark | 26543 | 21915 | 4628 | 625 |
| Embargo | 3 | 0 | 2 | 0 |

Satu jendela embargo lolos kualitas tetapi tetap tidak dipakai; di luar empat interval laporan bukan berarti pasti sehat. Sumber angka: Notebook Section 3-4.
