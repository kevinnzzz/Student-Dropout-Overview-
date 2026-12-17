"""Fungsi bersama untuk notebook dan aplikasi Streamlit (app.py)."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# fitur yang dipakai model: data pendaftaran + hasil semester 1
FITUR = [
    "Course", "Tuition_fees_up_to_date", "Scholarship_holder", "Debtor", "Gender",
    "Age_at_enrollment", "Admission_grade", "Curricular_units_1st_sem_enrolled",
    "Curricular_units_1st_sem_approved", "Curricular_units_1st_sem_grade",
]
FITUR_KATEGORI = ["Course"]

NAMA_PRODI = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (evening)",
}

# batas probabilitas untuk kategori risiko (dievaluasi di notebook)
AMBANG_SEDANG = 0.30
AMBANG_TINGGI = 0.60


def kategori_risiko(prob):
    if prob >= AMBANG_TINGGI:
        return "Tinggi"
    if prob >= AMBANG_SEDANG:
        return "Sedang"
    return "Rendah"


def kandidat_model():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }


def buat_pipeline(model, kolom=FITUR, kolom_kategori=FITUR_KATEGORI):
    kat = [c for c in kolom if c in kolom_kategori]
    num = [c for c in kolom if c not in kat]
    prep = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), kat),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def latih_dari_data(path_data, nama_model):
    """Cadangan: melatih ulang model dari data.csv bila file model tidak bisa dimuat
    (misalnya versi scikit-learn di server berbeda dari saat model disimpan)."""
    df = pd.read_csv(path_data, sep=";")
    df = df[df["Status"] != "Enrolled"]
    y = (df["Status"] == "Dropout").astype(int)
    pipe = buat_pipeline(kandidat_model()[nama_model])
    return pipe.fit(df[FITUR], y)
