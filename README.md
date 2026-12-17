# Proyek Akhir: Menyelesaikan Permasalahan Institusi Pendidikan

## Business Understanding

Jaya Jaya Institut adalah institusi pendidikan perguruan tinggi yang berdiri sejak tahun 2000 dan telah mencetak banyak lulusan dengan reputasi baik. Namun, cukup banyak siswa yang tidak menyelesaikan pendidikannya (dropout). Jumlah dropout yang tinggi menjadi masalah besar bagi institusi, sehingga Jaya Jaya Institut ingin mendeteksi siswa yang berisiko dropout sedini mungkin agar dapat diberi bimbingan khusus, serta memiliki dashboard untuk memahami data dan memonitor performa siswa.

### Permasalahan Bisnis

- Faktor apa saja yang berhubungan dengan siswa yang dropout?
- Kelompok siswa dan program studi mana yang dropout rate-nya paling tinggi?
- Bagaimana institusi bisa mengenali siswa yang berisiko dropout sedini mungkin?
- Bagaimana institusi bisa memonitor performa siswa dan dropout secara rutin?

### Cakupan Proyek

- Analisis data siswa untuk mencari faktor yang berhubungan dengan dropout, dimulai dari agregasi data per kategori dan per status siswa lalu dilanjutkan dengan visualisasi (`notebook.ipynb`).
- Dashboard di Looker Studio untuk memonitor status siswa dan faktor-faktor dropout.
- Model machine learning yang memprediksi risiko dropout dari data pendaftaran dan hasil semester 1.
- Prototype aplikasi Streamlit (`app.py`) yang bisa dipakai staf untuk memeriksa risiko satu siswa maupun banyak siswa sekaligus.
- Rekomendasi action items berdasarkan temuan.

### Persiapan

**Sumber data:** [students' performance](https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/README.md) (`data.csv`, dipisahkan titik koma). Data berisi 4.424 siswa dengan 36 fitur (data demografi, pendaftaran, finansial, hasil semester 1 dan 2, serta indikator ekonomi) dan kolom `Status` (Graduate, Dropout, Enrolled). Tidak ada nilai kosong maupun baris duplikat.

Siswa berstatus **Enrolled** (794 siswa) masih kuliah sehingga belum punya hasil akhir. Mereka tidak dipakai untuk melatih model dan dipakai sebagai simulasi prediksi. Analisis dan training memakai **3.630 siswa** dengan hasil akhir (1.421 Dropout dan 2.209 Graduate).

**Setup environment** (Python 3.11):

```
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / Mac
pip install -r requirements.txt
pip install jupyter            # untuk membuka notebook
jupyter notebook
```

Jalankan semua sel di `notebook.ipynb`. Notebook menghasilkan `data_dashboard.csv` (sumber data dashboard), `model/model_dropout.joblib`, dan `model/metadata.json`. `notebook.ipynb` memakai `model_utils.py` (kamus nama program studi), jadi jalankan dari folder proyek ini.

## Business Dashboard

Dashboard dibuat dengan **Looker Studio** memakai `data_dashboard.csv`.

**Link dashboard:** https://datastudio.google.com/reporting/21618bb0-6acd-437b-913a-a9c71c52b9f0

![Dashboard Jaya Jaya Institut](kevin_davindio_atha_dicoding-dashboard.png)

**Isi dashboard:**

- Scorecard: total siswa, jumlah Dropout, Graduate, Enrolled, dan dropout rate (persentase dropout dari siswa dengan hasil akhir).
- Donut chart status siswa.
- Dropout rate per program studi, biaya kuliah, tunggakan (debtor), penerima beasiswa, kelompok usia, jenis kelamin, jumlah SKS lulus semester 1, dan jumlah SKS lulus semester 2.
- Filter program studi, jenis kelamin, status beasiswa, dan status biaya kuliah.
- Garis putus-putus menandai dropout rate keseluruhan (39,1%). Batang merah berada di atas rata-rata, batang biru di bawahnya.

### Insight dari dashboard

Dari 3.630 siswa dengan hasil akhir, **39,1%** dropout (1.421 siswa). Jika dihitung dari seluruh 4.424 siswa, dropout adalah 32,1% (794 siswa masih aktif).

| Faktor               | Kelompok dengan dropout rate tinggi            | Kelompok pembanding        |
| -------------------- | ---------------------------------------------- | -------------------------- |
| Biaya kuliah         | Menunggak: **94,0%** (486 siswa)               | Lunas: 30,7%               |
| Tunggakan (debtor)   | Ada tunggakan: **75,5%** (413 siswa)           | Tidak ada: 34,5%           |
| Beasiswa             | Bukan penerima: **48,4%**                      | Penerima: 13,8%            |
| SKS lulus semester 1 | 0 SKS: **88,1%**; 1-2 SKS: **96,7%**           | 5-6 SKS: 16,8%             |
| Usia saat mendaftar  | 26-30 tahun: **70,2%**                         | 19 tahun ke bawah: 25,2%   |
| Jenis kelamin        | Laki-laki: **56,1%**                           | Perempuan: 30,2%           |
| Kelas                | Malam: **50,7%**                               | Siang: 37,7%               |
| Program studi        | Informatics Engineering: **86,8%** (106 siswa) | Nursing: 17,7% (666 siswa) |

Temuan penting:

- Performa akademik semester 1 sangat menentukan: siswa yang tidak lulus satu SKS pun mencapai dropout rate 88,1%, sehingga hasil semester 1 sudah cukup untuk menandai siswa berisiko.
- Faktor finansial sangat kuat: siswa yang menunggak biaya kuliah hampir pasti dropout (94,0%), sedangkan penerima beasiswa hanya 13,8%.
- Program studi dengan dropout rate tinggi lainnya: Equinculture 65,0%, Management kelas malam 63,6%, dan Basic Education 59,9%. Biofuel Production Technologies tercatat 88,9% tetapi hanya 9 siswa.
- Indikator ekonomi makro (pengangguran, inflasi, GDP) hampir tidak berkorelasi dengan dropout.

### Ringkasan agregasi dan perbandingan antarstatus

Notebook meringkas data secara bertahap (agregasi per kategori, per status, performa akademik, lalu analisis komparatif) sebelum membuat grafik. Hasil utamanya:

**Faktor yang paling membedakan siswa** (selisih dropout rate tertinggi dan terendah, kategori minimal 30 siswa):

| Peringkat | Faktor | Tertinggi | Terendah | Selisih (poin) |
|---|---|---|---|---|
| 1 | SKS lulus semester 2 | 1-2 SKS: 97,6% | 7-8 SKS: 6,6% | 91,0 |
| 2 | SKS lulus semester 1 | 1-2 SKS: 96,7% | 7-8 SKS: 8,2% | 88,5 |
| 3 | Rata-rata nilai semester 1 | 10 ke bawah: 98,4% | di atas 14: 11,4% | 87,0 |
| 4 | Program studi | Informatics Engineering: 86,8% | Nursing: 17,7% | 69,1 |
| 5 | Status biaya kuliah | Menunggak: 94,0% | Lunas: 30,7% | 63,3 |

**Perbandingan karakteristik siswa berdasarkan status:**

| Karakteristik | Dropout | Enrolled | Graduate |
|---|---|---|---|
| Rata-rata SKS lulus semester 1 | 2,55 | 4,32 | 6,23 |
| Rata-rata SKS lulus semester 2 | 1,94 | 4,06 | 6,18 |
| Siswa tanpa SKS lulus, semester 1 (%) | 40,1 | 8,9 | 3,5 |
| Siswa tanpa SKS lulus, semester 2 (%) | 51,2 | 8,6 | 3,4 |
| Biaya kuliah menunggak (%) | 32,2 | 5,3 | 1,3 |
| Punya tunggakan / debtor (%) | 22,0 | 11,3 | 4,6 |
| Penerima beasiswa (%) | 9,4 | 16,4 | 37,8 |
| Laki-laki (%) | 49,3 | 38,7 | 24,8 |
| Usia saat mendaftar (rata-rata, tahun) | 26,1 | 22,4 | 21,8 |

Siswa Dropout mengambil jumlah SKS yang hampir sama dengan Graduate (selisih 0,85 SKS pada semester 1), tetapi lulus jauh lebih sedikit (selisih 3,68 SKS). Artinya masalahnya ada pada kemampuan menyelesaikan SKS, bukan pada beban yang diambil. Nilai masuk hampir tidak berbeda (125,0 vs 128,8), sehingga performa setelah masuk kuliah lebih menentukan daripada kemampuan awal.

## Menjalankan Sistem Machine Learning

Prototype dibuat dengan **Streamlit** (`app.py`) dan memakai model Logistic Regression di folder `model/`. Aplikasi punya tiga tab: prediksi satu siswa (form), prediksi banyak siswa lewat unggah CSV (dengan tombol data contoh), dan penjelasan model.

**Link prototype (Streamlit Community Cloud):** https://student-dropout-overview-dashboard.streamlit.app/

**Menjalankan di komputer sendiri:**

```
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`. Jika versi scikit-learn di komputer atau server berbeda dari saat model disimpan, aplikasi otomatis melatih ulang model dari `data.csv` sehingga tetap bisa dijalankan.

**Cara memakai:**

1. Tab **Prediksi satu siswa**: isi data pendaftaran dan hasil semester 1, lalu klik _Prediksi risiko dropout_. Hasilnya berupa probabilitas dropout, kategori risiko (Rendah, Sedang, Tinggi), saran tindak lanjut, dan hal yang perlu diperhatikan.
2. Tab **Prediksi banyak siswa (CSV)**: unduh template contoh, isi dengan data siswa (kolom sama dengan template), unggah, lalu unduh hasilnya. Tombol _Coba dengan 20 siswa contoh_ bisa dipakai untuk mencoba tanpa menyiapkan file.

**Deploy ke Streamlit Community Cloud:** unggah folder proyek ke repository GitHub, buka [share.streamlit.io](https://share.streamlit.io), pilih _New app_, isi repository, branch, dan `app.py` sebagai main file, buka _Advanced settings_ dan pilih Python 3.11, lalu _Deploy_.

**Tentang model:** target `Dropout` (1) vs `Graduate` (0). Fitur (10): program studi, status biaya kuliah, penerima beasiswa, status tunggakan, jenis kelamin, usia saat mendaftar, nilai masuk, serta jumlah SKS diambil, SKS lulus, dan rata-rata nilai semester 1. Fitur dibatasi pada data yang sudah tersedia di akhir semester 1 supaya deteksi bisa dilakukan lebih dini dan form mudah diisi.

## Conclusion

**1. Faktor yang berhubungan dengan dropout.** Dropout rate pada siswa dengan hasil akhir adalah 39,1%. Faktor paling kuat adalah performa akademik semester awal (SKS lulus dan nilai; korelasi dengan dropout sekitar -0,52 sampai -0,65), diikuti masalah finansial (menunggak biaya kuliah 94,0%, tercatat punya tunggakan 75,5%, bukan penerima beasiswa 48,4%), usia pendaftaran yang lebih tua (70,2% pada usia 26-30 tahun), jenis kelamin laki-laki (56,1%), dan program studi tertentu.

**2. Kelompok dengan dropout rate tertinggi.** Siswa yang menunggak biaya kuliah (94,0%), siswa yang tidak lulus atau hanya lulus 1-2 SKS di semester 1 (88,1% dan 96,7%), siswa berusia 26-30 tahun (70,2%), serta program studi Informatics Engineering (86,8%), Equinculture (65,0%), Management kelas malam (63,6%), dan Basic Education (59,9%). Program studi dengan dropout terendah adalah Nursing (17,7%) dan Social Service (20,8%).

**3. Deteksi dini.** Model Logistic Regression dengan 10 fitur yang tersedia setelah semester 1 mencapai ROC AUC 0,953 pada data uji (726 siswa), recall kelas Dropout 0,88, precision 0,88, F1 0,88, dan akurasi 0,90. Pada cross-validation ROC AUC sebesar 0,930, sehingga performa sebenarnya sebaiknya dibaca pada kisaran 0,93 sampai 0,95. Model dengan semua fitur hanya sedikit lebih baik (ROC AUC cross-validation 0,945) tetapi butuh data semester 2, jadi terlambat untuk intervensi dini. Kategori risiko terbukti membedakan siswa: dropout aktual pada data uji adalah 5,7% untuk risiko Rendah, 28,2% untuk Sedang, dan 92,0% untuk Tinggi. Fitur paling berpengaruh adalah jumlah SKS lulus semester 1, jumlah SKS yang diambil, dan status biaya kuliah. Pada simulasi terhadap 794 siswa yang masih aktif, model menandai 261 siswa (32,9%) berisiko tinggi, 231 sedang, dan 302 rendah.

**4. Monitoring.** Dashboard Looker Studio memantau status siswa dan dropout rate per faktor, sedangkan prototype Streamlit dipakai untuk memeriksa risiko siswa secara individual maupun massal.

**Keterbatasan:** model dan analisis menunjukkan hubungan, bukan sebab-akibat. Siswa Enrolled belum punya hasil akhir sehingga tidak dipakai untuk training. Beberapa kelompok kecil (misalnya Biofuel Production Technologies dengan 9 siswa) perlu dibaca hati-hati. Hasil model adalah perkiraan risiko untuk membantu prioritas bimbingan, bukan keputusan otomatis.

## Rekomendasi Action Items

1. **Skrining risiko dropout setelah semester 1.** Gunakan prototype Streamlit pada akhir semester 1 untuk seluruh siswa aktif. Dari 794 siswa aktif, 261 siswa masuk risiko tinggi (pada data uji, 92,0% siswa kategori ini benar-benar dropout), sehingga mereka menjadi prioritas bimbingan. Siswa risiko sedang (231 siswa) dipantau dan dievaluasi lagi setelah hasil semester berikutnya.
2. **Bantuan finansial dan peringatan dini pembayaran.** Siswa yang menunggak biaya kuliah memiliki dropout rate 94,0% dan siswa yang tercatat punya tunggakan 75,5%. Buat mekanisme pengingat dan skema cicilan atau keringanan sebelum tunggakan menumpuk, dan perluas kuota beasiswa karena penerima beasiswa hanya 13,8% yang dropout (dibanding 48,4% pada yang bukan penerima).
3. **Pendampingan akademik di semester 1.** Siswa dengan 0 SKS lulus mencatat dropout rate 88,1% dan yang lulus 1-2 SKS mencapai 96,7%. Jadwalkan evaluasi studi di tengah dan akhir semester 1, serta berikan tutor, kelas remedial, atau konseling akademik bagi siswa dengan SKS lulus 4 atau kurang.
4. **Dukungan untuk siswa dewasa dan kelas malam.** Dropout rate mencapai 70,2% pada usia 26-30 tahun dan 61,4% pada usia di atas 30 tahun, serta 50,7% pada kelas malam (dibanding 37,7% kelas siang). Pertimbangkan jadwal kuliah yang lebih fleksibel, mentoring, dan layanan akademik di luar jam kerja. Dropout rate siswa laki-laki (56,1%) jauh di atas perempuan (30,2%), jadi lakukan survei untuk memahami penyebabnya.
5. **Evaluasi program studi prioritas.** Tinjau beban kuliah, metode pengajaran, dan dukungan bagi Informatics Engineering (86,8%, 106 siswa), Equinculture (65,0%), Management kelas malam (63,6%), dan Basic Education (59,9%). Pelajari praktik yang dijalankan program dengan dropout terendah seperti Nursing (17,7%) dan Social Service (20,8%) untuk diterapkan di program lain.
6. **Monitoring rutin dan evaluasi dampak.** Tinjau dashboard setiap semester dan tetapkan target penurunan dropout rate dari 39,1% bersama manajemen. Bandingkan dropout rate siswa yang menerima bimbingan dengan yang tidak untuk menilai efektivitas intervensi, lalu perbarui model secara berkala dengan data siswa terbaru.
