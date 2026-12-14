# Proyek Akhir: Menyelesaikan Permasalahan Human Resources Jaya Jaya Maju

## Business Understanding

Jaya Jaya Maju adalah perusahaan multinasional yang berdiri sejak tahun 2000 dan memiliki lebih dari 1.000 karyawan di seluruh negeri. Perusahaan kesulitan mengelola karyawan, yang terlihat dari attrition rate (rasio karyawan yang keluar terhadap total karyawan) yang melebihi 10%. Attrition yang tinggi menambah biaya rekrutmen dan pelatihan, serta mengganggu kesinambungan kerja tim.

### Permasalahan Bisnis

1. Faktor apa saja yang berhubungan dengan tingginya attrition rate di Jaya Jaya Maju?
2. Bagaimana departemen HR dapat memonitor faktor-faktor tersebut secara rutin dan mudah dipahami?
3. Bagaimana HR dapat mengidentifikasi karyawan yang berisiko keluar lebih awal?

### Cakupan Proyek

- Menginspeksi kualitas data dan menganalisis faktor yang berhubungan dengan attrition (EDA dan uji statistik).
- Membuat business dashboard di Looker Studio untuk memonitor faktor-faktor tersebut.
- Membangun model machine learning (Logistic Regression) untuk memprediksi risiko karyawan keluar, beserta skrip prediksi `prediction.py`.
- Menyusun kesimpulan dan rekomendasi tindakan untuk HR.

## Persiapan

**Sumber data:** [Jaya Jaya Maju Employee Data](https://github.com/dicodingacademy/dicoding_dataset/tree/main/employee) (`employee_data.csv`, 1.470 karyawan, 35 kolom). Kolom `Attrition` kosong pada 412 baris, sehingga analisis, dashboard, dan model memakai 1.058 karyawan yang statusnya diketahui.

**Struktur folder:**

```
.
├── notebook.ipynb                       # analisis dan pemodelan
├── prediction.py                        # skrip prediksi
├── requirements.txt
├── README.md
├── PANDUAN_LOOKER.md                    # langkah membuat dashboard
├── khalifumar_dicoding-dashboard.png    # screenshot dashboard
├── data/
│   ├── employee_data.csv                # data asli
│   └── employee_clean.csv               # data bersih untuk dashboard
└── model/
    └── attrition_model.joblib           # model hasil notebook
```

**Setup environment** (dikembangkan untuk Python 3.9 sampai 3.11):

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install notebook             # jika Jupyter belum terpasang
```

**Menjalankan notebook:**

```
jupyter notebook notebook.ipynb
```

Jalankan semua sel dari atas ke bawah (Run All). Notebook membuat ulang `data/employee_clean.csv` dan `model/attrition_model.joblib`.

**Menjalankan prediksi:**

```
python prediction.py data/employee_data.csv output/prediction_result.csv
```

Dashboard memakai Looker Studio, sehingga tidak ada kredensial login (lihat bagian Business Dashboard). Metabase tidak dipakai.

## Business Dashboard

**Link dashboard (Looker Studio, dapat diakses publik):** https://datastudio.google.com/reporting/db748ebe-8d22-427d-b6f5-168ac51ec15d

![Dashboard](khalifumar_dicoding-dashboard.png)

**Tujuan:** membantu HR melihat kelompok karyawan mana yang paling rentan keluar dan memonitor faktor-faktornya dalam satu halaman. Semua grafik menampilkan **attrition rate per kategori** (bukan jumlah), supaya kelompok kecil dan besar dapat dibandingkan secara adil. Data dihitung dari 1.058 karyawan berlabel.

**Komponen dashboard dan cara membacanya**

- **KPI:** Karyawan Berlabel (1.058 dari total 1.470), Karyawan Keluar (179), dan Attrition Rate (16,9%, di atas ambang 10%).
- **Filter:** Departemen, Role Job, Status Pernikahan, Perjalanan Dinas, dan Gender. Gunakan untuk menelusuri kelompok tertentu, misalnya hanya Sales.
- **Chart faktor (bar chart):** tinggi batang adalah persentase karyawan yang keluar pada kategori tersebut, dibandingkan dengan rata-rata 16,9%.
- **Heatmap:** attrition rate pada kombinasi lembur dan status pernikahan. Warna lebih pekat berarti risiko lebih tinggi.

**Insight utama per chart**

| Chart | Insight |
|---|---|
| Lembur | Karyawan yang lembur 31,9% keluar vs 10,8% yang tidak. Lembur adalah faktor terkuat. |
| Role Job | Sales Representative 43,1% dan Laboratory Technician 26,1% tertinggi. Research Director hanya 3,2%. |
| Level Jabatan | Level 1 mencapai 27,4%, sedangkan level 4 hanya 5,0%. |
| Stock Option | Tanpa stock option 25,7%, dengan stock option level 1-2 hanya 10,0% dan 7,3%. |
| Perjalanan Dinas | Sering bepergian 24,9% vs tidak pernah 10,3%. |
| Departemen | Sales 20,7%, HR 15,8%, R&D 15,3%. Perbedaan antar departemen kecil dan tidak signifikan. |
| Status Pernikahan | Lajang 26,7%, menikah 13,4%, bercerai 9,5%. |
| Masa Kerja | Karyawan 0-1 tahun 34,6%, turun menjadi 8,3% setelah lebih dari 10 tahun. |
| Usia | 18-25 tahun 38,0%, 36-45 tahun 11,0%. |
| Pendapatan | Sampai 3.000 sebesar 28,7%, di atas 8.000 sebesar 10,2%. |
| Keterlibatan Kerja | Skor 1 (rendah) 40,0% vs skor 4 hanya 9,5%. |
| Kepuasan Lingkungan Kerja | Skor 1 sebesar 27,3% vs skor 4 sebesar 12,7%. |
| Kepuasan Kerja | Skor 1 sebesar 22,4% vs skor 4 sebesar 11,5%. |
| Work-Life Balance | Skor 1 mencapai 32,1% (sampel kecil, n=56). |
| Lembur x Status Pernikahan | Lajang yang lembur 51,5%, yaitu kelompok paling berisiko. |

Langkah pembuatan dashboard ada di [PANDUAN_LOOKER.md](PANDUAN_LOOKER.md).

## Menjalankan Sistem Machine Learning

**Model:** Logistic Regression (dengan `class_weight="balanced"`) di dalam `Pipeline` bersama preprocessing (StandardScaler dan OneHotEncoder). Model dibandingkan dengan Random Forest dan dummy classifier menggunakan `StratifiedKFold` 5 lipatan dengan metrik F1, recall, dan average precision, karena kelas keluar hanya sekitar 17%. Ambang keputusan (0,55) dipilih dari prediksi validasi silang pada data latih.

**Performa pada data uji (212 karyawan, 36 keluar):**

| Metrik | Nilai |
|---|---|
| Recall (kelas keluar) | 0,72 |
| Precision (kelas keluar) | 0,38 |
| F1 (kelas keluar) | 0,50 |
| ROC-AUC | 0,82 |
| Average precision | 0,59 |

**Cara menjalankan prediksi:**

```
python prediction.py data/employee_data.csv output/prediction_result.csv
```

Skrip memuat `model/attrition_model.joblib` dan menghasilkan `output/prediction_result.csv` berisi `EmployeeId`, `attrition_probability`, `predicted_attrition`, dan `risk_label`. Berkas input harus memiliki kolom yang sama dengan `employee_data.csv`, sehingga skrip juga dapat dipakai untuk menilai 412 karyawan yang statusnya belum diketahui. Jika berkas model belum ada atau tidak cocok dengan versi library yang terpasang, skrip melatih ulang model secara otomatis dengan konfigurasi yang sama.

Model ini adalah alat penyaring awal. Precision 0,38 berarti banyak peringatan keliru, sehingga hasilnya harus diverifikasi HR sebelum tindakan diambil.

## Conclusion

Attrition rate pada data berlabel adalah **16,9%** (179 dari 1.058 karyawan), di atas ambang 10%. Jika 412 karyawan tanpa status ikut dihitung sebagai "bertahan", angkanya menjadi 12,2%, sehingga status mereka perlu dilengkapi.

**1. Faktor yang berhubungan dengan attrition (permasalahan bisnis 1).** Peringkat kekuatan hubungan (Cramér's V) dan temuan utamanya:

| Faktor | Kelompok berisiko | Attrition rate | Pembanding |
|---|---|---|---|
| Lembur | Lembur | 31,9% | Tidak lembur 10,8% |
| Job role | Sales Representative | 43,1% | Research Director 3,2% |
| Level jabatan | Level 1 | 27,4% | Level 4 5,0% |
| Stock option | Tanpa stock option | 25,7% | Level 1-2: 7,3-10,0% |
| Status pernikahan | Lajang | 26,7% | Menikah 13,4% |
| Keterlibatan kerja | Skor 1 | 40,0% | Skor 4 9,5% |
| Masa kerja | 0-1 tahun | 34,6% | Lebih dari 10 tahun 8,3% |
| Usia | 18-25 tahun | 38,0% | 36-45 tahun 11,0% |
| Pendapatan bulanan | Sampai 3.000 | 28,7% | Di atas 8.000: 10,2% |
| Perjalanan dinas | Sering | 24,9% | Tidak pernah 10,3% |

Faktor numerik yang signifikan: usia, pendapatan, total pengalaman kerja, lama di perusahaan, lama di peran saat ini, dan lama bersama manajer saat ini (semuanya lebih rendah pada karyawan yang keluar), serta jarak rumah (pengaruh kecil). Kelompok paling berisiko adalah karyawan **lajang yang lembur** (51,5%). Faktor yang **tidak** signifikan: jenis kelamin, departemen, pendidikan, penilaian kinerja, dan besar kenaikan gaji terakhir.

**2. Monitoring (permasalahan bisnis 2).** Dashboard Looker Studio menampilkan KPI dan seluruh faktor di atas sebagai attrition rate per kategori, lengkap dengan filter, sehingga HR dapat memantau kelompok berisiko.

**3. Deteksi dini (permasalahan bisnis 3).** Model Logistic Regression dapat menangkap sekitar 72% karyawan yang benar-benar keluar (ROC-AUC 0,82), dengan precision 0,38. Faktor terpenting model sejalan dengan EDA: lembur (paling dominan), masa kerja, keterlibatan kerja, kepuasan lingkungan kerja, peran, dan status pernikahan.

**Keterbatasan:** (1) 412 karyawan tanpa status attrition tidak dianalisis; (2) hubungan yang ditemukan adalah asosiasi, bukan bukti sebab-akibat; (3) beberapa subkelompok kecil (misalnya work-life balance skor 1, n=56, atau HR, n=30); (4) data uji hanya memuat 36 karyawan yang keluar, sehingga metrik model dapat bergeser.

### Rekomendasi Action Items

1. **Kelola lembur:** tetapkan batas lembur dan evaluasi beban kerja, terutama untuk karyawan lajang. Pantau distribusi lembur per departemen lewat dashboard.
2. **Perkuat retensi karyawan baru dan muda:** program onboarding, mentoring, dan check-in rutin pada tiga tahun pertama, termasuk hubungan dengan manajer.
3. **Tinjau peran berisiko tinggi:** evaluasi target, beban kerja, dan insentif untuk Sales Representative dan Laboratory Technician.
4. **Tinjau kompensasi dan insentif:** pertimbangkan penyesuaian struktur gaji bagi kelompok berpendapatan rendah dan perluas akses stock option.
5. **Perjelas jalur karier level awal:** transparansi promosi untuk karyawan level 1.
6. **Batasi perjalanan dinas yang sering:** rotasi tugas dinas atau berikan kompensasi tambahan.
7. **Ukur keterlibatan dan kepuasan secara berkala:** karyawan dengan skor keterlibatan atau kepuasan rendah perlu percakapan 1:1.
8. **Gunakan model sebagai penyaring awal:** jalankan `prediction.py` secara berkala untuk menyusun daftar karyawan yang perlu ditinjau, dengan verifikasi oleh HR.
9. **Lengkapi data:** isi status attrition 412 karyawan yang kosong agar analisis dan model lebih akurat.
