import json
import os

import joblib
import pandas as pd
import sklearn
import streamlit as st

from model_utils import (AMBANG_SEDANG, AMBANG_TINGGI, FITUR, NAMA_PRODI,
                         kategori_risiko, latih_dari_data)

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model", "model_dropout.joblib")
META_PATH = os.path.join(BASE, "model", "metadata.json")
DATA_PATH = os.path.join(BASE, "data.csv")

WARNA = {"Tinggi": "#ef6f6c", "Sedang": "#f0a93b", "Rendah": "#5b86c4"}
SARAN = {
    "Tinggi": "Prioritaskan bimbingan akademik secepatnya, cek kondisi finansial siswa, "
              "dan hubungi siswa secara langsung.",
    "Sedang": "Pantau perkembangan siswa dan tawarkan bimbingan atau konseling bila hasil "
              "semester berikutnya belum membaik.",
    "Rendah": "Belum perlu intervensi khusus. Tetap pantau hasil studi pada semester berikutnya.",
}

st.set_page_config(page_title="Prediksi Risiko Dropout | Jaya Jaya Institut",
                   page_icon="🎓", layout="wide")

st.markdown(
    """
    <style>
    .banner {background: linear-gradient(120deg, #1b2a49, #3d5a98); padding: 1.4rem 1.8rem;
             border-radius: 14px; color: white; margin-bottom: 1.2rem;}
    .banner h1 {color: white; font-size: 1.9rem; margin: 0 0 .3rem 0;}
    .banner p {color: #d7e0f5; margin: 0; font-size: 1rem;}
    .hasil {border-radius: 14px; padding: 1.2rem 1.5rem; color: white; margin-bottom: .8rem;}
    .hasil .label {font-size: .95rem; opacity: .9;}
    .hasil .nilai {font-size: 2.6rem; font-weight: 700; line-height: 1.1;}
    .hasil .kategori {font-size: 1.2rem; font-weight: 600;}
    </style>
    <div class="banner">
      <h1>Prediksi Risiko Dropout Siswa</h1>
      <p>Jaya Jaya Institut | Deteksi dini siswa yang membutuhkan bimbingan setelah semester 1</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model...")
def muat_model():
    with open(META_PATH) as f:
        meta = json.load(f)
    model, dilatih_ulang = None, False
    # model hanya dipakai bila versi scikit-learn sama dengan saat model disimpan
    if meta.get("sklearn_version") == sklearn.__version__:
        try:
            model = joblib.load(MODEL_PATH)
        except Exception:
            model = None
    if model is None:
        model = latih_dari_data(DATA_PATH, meta["model"])
        dilatih_ulang = True
    return model, meta, dilatih_ulang


def prediksi(df, model):
    hasil = df.copy()
    hasil["Prob_dropout"] = model.predict_proba(df[FITUR])[:, 1].round(3)
    hasil["Risiko"] = hasil["Prob_dropout"].apply(kategori_risiko)
    return hasil


def faktor_perhatian(biaya, beasiswa, debitur, usia, sks_lulus, nilai):
    catatan = []
    if biaya == "Menunggak":
        catatan.append("Biaya kuliah menunggak (dropout rate 94,0% pada data historis).")
    if debitur == "Ya":
        catatan.append("Tercatat memiliki tunggakan (75,5% pada data historis).")
    if beasiswa == "Tidak":
        catatan.append("Bukan penerima beasiswa (48,4%, dibanding 13,8% pada penerima beasiswa).")
    if sks_lulus == 0:
        catatan.append("Belum ada SKS yang lulus di semester 1 (88,1% pada data historis).")
    elif sks_lulus <= 4:
        catatan.append(f"Hanya {sks_lulus} SKS lulus di semester 1 (64,0% sampai 96,7% pada "
                       "kelompok 1-4 SKS lulus).")
    if 0 < nilai <= 10:
        catatan.append("Rata-rata nilai semester 1 sangat rendah (98,4% pada kelompok nilai 10 ke bawah).")
    elif 10 < nilai <= 12:
        catatan.append("Rata-rata nilai semester 1 rendah (47,2% pada kelompok nilai 10-12).")
    if usia >= 26:
        catatan.append("Usia saat mendaftar 26 tahun ke atas (di atas 60% pada data historis).")
    return catatan


def tab_satu_siswa(model, meta):
    r = meta["rentang"]
    urut_prodi = sorted(NAMA_PRODI, key=NAMA_PRODI.get)

    with st.form("form_siswa"):
        st.subheader("Data pendaftaran")
        c1, c2 = st.columns(2)
        with c1:
            prodi = st.selectbox("Program studi", options=urut_prodi,
                                 format_func=lambda k: NAMA_PRODI[k],
                                 index=urut_prodi.index(9500))
            gender = st.radio("Jenis kelamin", ["Perempuan", "Laki-laki"], horizontal=True)
            usia = st.number_input("Usia saat mendaftar (tahun)",
                                   min_value=int(r["Age_at_enrollment"][0]),
                                   max_value=int(r["Age_at_enrollment"][1]),
                                   value=int(r["Age_at_enrollment"][2]), step=1)
            nilai_masuk = st.number_input("Nilai masuk (Admission grade)", min_value=0.0,
                                          max_value=200.0, value=float(r["Admission_grade"][2]),
                                          step=0.5)
        with c2:
            biaya = st.radio("Biaya kuliah", ["Lunas", "Menunggak"], horizontal=True)
            beasiswa = st.radio("Penerima beasiswa", ["Tidak", "Ya"], horizontal=True)
            debitur = st.radio("Memiliki tunggakan (debtor)", ["Tidak", "Ya"], horizontal=True)

        st.subheader("Hasil semester 1")
        c3, c4, c5 = st.columns(3)
        sks_ambil = c3.number_input("SKS yang diambil", min_value=0, max_value=30,
                                    value=int(r["Curricular_units_1st_sem_enrolled"][2]), step=1)
        sks_lulus = c4.number_input("SKS yang lulus", min_value=0, max_value=30,
                                    value=int(r["Curricular_units_1st_sem_approved"][2]), step=1)
        nilai = c5.number_input("Rata-rata nilai (skala 0-20)", min_value=0.0, max_value=20.0,
                                value=round(float(r["Curricular_units_1st_sem_grade"][2]), 1),
                                step=0.1)
        kirim = st.form_submit_button("Prediksi risiko dropout", type="primary")

    if not kirim:
        st.info("Isi data siswa lalu klik **Prediksi risiko dropout**.")
        return

    if sks_lulus > sks_ambil:
        st.error("SKS yang lulus tidak boleh lebih besar dari SKS yang diambil.")
        return

    data = pd.DataFrame([{
        "Course": prodi,
        "Tuition_fees_up_to_date": 1 if biaya == "Lunas" else 0,
        "Scholarship_holder": 1 if beasiswa == "Ya" else 0,
        "Debtor": 1 if debitur == "Ya" else 0,
        "Gender": 1 if gender == "Laki-laki" else 0,
        "Age_at_enrollment": usia,
        "Admission_grade": nilai_masuk,
        "Curricular_units_1st_sem_enrolled": sks_ambil,
        "Curricular_units_1st_sem_approved": sks_lulus,
        "Curricular_units_1st_sem_grade": nilai,
    }])
    prob = float(model.predict_proba(data[FITUR])[0, 1])
    risiko = kategori_risiko(prob)

    st.markdown(
        f"""<div class="hasil" style="background:{WARNA[risiko]}">
        <div class="label">Probabilitas dropout</div>
        <div class="nilai">{prob:.1%}</div>
        <div class="kategori">Risiko {risiko}</div></div>""",
        unsafe_allow_html=True,
    )
    st.progress(min(max(prob, 0.0), 1.0))
    st.markdown(f"**Saran tindak lanjut:** {SARAN[risiko]}")

    catatan = faktor_perhatian(biaya, beasiswa, debitur, usia, sks_lulus, nilai)
    st.markdown("**Hal yang perlu diperhatikan dari data ini**")
    if catatan:
        for c in catatan:
            st.markdown(f"- {c}")
        st.caption("Angka persen adalah dropout rate historis pada kelompok serupa. "
                   "Ini pola data, bukan penyebab pasti.")
    else:
        st.markdown("- Tidak ada faktor risiko yang menonjol dari data yang dimasukkan.")


def tab_banyak_siswa(model):
    st.write("Unggah file CSV berisi banyak siswa sekaligus. Kolom yang dibutuhkan:")
    st.code(", ".join(FITUR), language=None)
    st.caption("Course berisi kode program studi, kolom biner berisi 1 atau 0 "
               "(Gender: 1 = laki-laki), dan format kolom sama dengan data.csv.")

    contoh = (pd.read_csv(DATA_PATH, sep=";").query("Status == 'Enrolled'")
              .sample(20, random_state=1)[FITUR])
    st.download_button("Unduh template contoh (CSV)", contoh.to_csv(index=False).encode("utf-8"),
                       file_name="contoh_siswa.csv", mime="text/csv")

    berkas = st.file_uploader("Unggah file CSV", type=["csv"])
    data = None
    if berkas is not None:
        try:
            data = pd.read_csv(berkas, sep=None, engine="python", encoding="utf-8-sig")
        except Exception:
            st.error("File tidak bisa dibaca. Pastikan formatnya CSV.")
            return
    elif st.button("Coba dengan 20 siswa contoh"):
        data = contoh.reset_index(drop=True)

    if data is None:
        return

    kurang = [c for c in FITUR if c not in data.columns]
    if kurang:
        st.error("Kolom berikut tidak ada di file: " + ", ".join(kurang))
        return
    fitur = data[FITUR].apply(pd.to_numeric, errors="coerce")
    if fitur.isnull().any().any():
        st.error("Ada nilai kosong atau bukan angka pada kolom fitur. Periksa kembali file Anda.")
        return
    if not fitur["Course"].isin(NAMA_PRODI.keys()).all():
        st.error("Ada kode program studi (Course) yang tidak dikenali.")
        return

    hasil = prediksi(data.assign(**{c: fitur[c] for c in FITUR}), model)
    hasil.insert(0, "Program_studi", hasil["Course"].map(NAMA_PRODI))
    hasil = hasil.sort_values("Prob_dropout", ascending=False)

    jumlah = hasil["Risiko"].value_counts()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total siswa", len(hasil))
    m2.metric("Risiko tinggi", int(jumlah.get("Tinggi", 0)))
    m3.metric("Risiko sedang", int(jumlah.get("Sedang", 0)))
    m4.metric("Risiko rendah", int(jumlah.get("Rendah", 0)))

    st.dataframe(hasil, use_container_width=True, hide_index=True)
    st.download_button("Unduh hasil prediksi (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                       file_name="hasil_prediksi_dropout.csv", mime="text/csv")


def tab_tentang(meta, dilatih_ulang):
    m = meta["metrik_uji"]
    n_latih = f"{meta['jumlah_data_latih']:,}".replace(",", ".")
    st.markdown(
        f"""
**Tujuan.** Membantu Jaya Jaya Institut mengenali siswa yang berisiko dropout sedini mungkin
(setelah semester 1) agar dapat diberi bimbingan khusus.

**Model.** {meta['model']} dengan {len(meta['fitur'])} fitur, dilatih pada
{n_latih} siswa berstatus Dropout atau Graduate (siswa yang masih aktif tidak
dipakai untuk training).

**Kategori risiko.** Rendah (di bawah {AMBANG_SEDANG:.0%}), Sedang ({AMBANG_SEDANG:.0%} sampai
di bawah {AMBANG_TINGGI:.0%}), Tinggi ({AMBANG_TINGGI:.0%} ke atas).
"""
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC AUC (data uji)", f"{m['roc_auc']:.3f}")
    c2.metric("Recall Dropout", f"{m['recall_dropout']:.2f}")
    c3.metric("Precision Dropout", f"{m['precision_dropout']:.2f}")
    c4.metric("Akurasi", f"{m['akurasi']:.2f}")
    st.markdown(
        """
**Keterbatasan.** Model mempelajari pola data historis, sehingga hasilnya adalah perkiraan
risiko dan bukan keputusan otomatis. Gunakan sebagai alat bantu untuk menentukan siswa yang perlu
didekati lebih dulu, dan lengkapi dengan penilaian staf akademik.
"""
    )
    if dilatih_ulang:
        st.caption("Catatan teknis: model dilatih ulang otomatis dari data.csv karena versi "
                   "scikit-learn di server berbeda dari saat model disimpan.")


model, meta, dilatih_ulang = muat_model()
tab1, tab2, tab3 = st.tabs(["Prediksi satu siswa", "Prediksi banyak siswa (CSV)", "Tentang model"])
with tab1:
    tab_satu_siswa(model, meta)
with tab2:
    tab_banyak_siswa(model)
with tab3:
    tab_tentang(meta, dilatih_ulang)
