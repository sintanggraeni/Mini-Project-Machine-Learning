import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import plotly.express as px
from streamlit_option_menu import option_menu

# =========================================================
# 1. KONFIGURASI APLIKASI
# =========================================================
st.set_page_config(
    page_title="Klasifikasi Performa Akademik",
    page_icon="🎓",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_FILES = {
    "K-Nearest Neighbor": "model_knn.pkl",
    "Decision Tree": "model_decision_tree.pkl",
    "Random Forest": "model_random_forest.pkl"
}
FEATURE_FILE = "fitur_model.pkl"

# Nilai evaluasi diambil dari hasil pengujian yang sudah ada
# pada kode aplikasi sebelumnya.
EVALUATION_DATA = {
    "Algoritma": [
        "K-Nearest Neighbor",
        "Decision Tree",
        "Random Forest"
    ],
    "Accuracy": [0.8354, 0.9241, 0.9114],
    "Precision": [0.8377, 0.9090, 0.8971],
    "Recall": [0.7794, 0.9238, 0.9046],
    "F1-Score": [0.7980, 0.9156, 0.9006]
}


# =========================================================
# 2. MEMUAT MODEL DAN FITUR
# =========================================================
# Setiap file model sebaiknya berisi Pipeline lengkap,
# yaitu preprocessing + algoritma klasifikasi.
@st.cache_resource
def load_models():
    loaded_models = {}

    for model_name, filename in MODEL_FILES.items():
        model_path = BASE_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"File {filename} tidak ditemukan di folder aplikasi."
            )

        loaded_models[model_name] = joblib.load(model_path)

    feature_path = BASE_DIR / FEATURE_FILE

    if not feature_path.exists():
        raise FileNotFoundError(
            f"File {FEATURE_FILE} tidak ditemukan di folder aplikasi."
        )

    loaded_features = joblib.load(feature_path)

    if not isinstance(loaded_features, (list, tuple)):
        raise TypeError(
            "fitur_model.pkl harus berisi list atau tuple nama fitur."
        )

    return loaded_models, list(loaded_features)


try:
    models, features = load_models()
except Exception as error:
    st.error(f"Gagal memuat model atau fitur: {error}")
    st.info(
        "Pastikan app.py, ketiga file model .pkl, dan "
        "fitur_model.pkl berada dalam satu folder."
    )
    st.stop()


# =========================================================
# 3. FUNGSI PENDUKUNG
# =========================================================
def normalize_name(name):
    """Menyamakan nama fitur tanpa membedakan huruf besar/kecil."""
    return str(name).strip().lower().replace("_", "").replace(" ", "")


def create_input_dataframe(input_values):
    """Membuat DataFrame sesuai nama dan urutan fitur model."""
    normalized_values = {
        normalize_name(key): value
        for key, value in input_values.items()
    }

    row = {}
    missing_features = []

    for feature in features:
        normalized_feature = normalize_name(feature)

        if normalized_feature in normalized_values:
            row[feature] = normalized_values[normalized_feature]
        else:
            missing_features.append(feature)

    if missing_features:
        raise ValueError(
            "Fitur berikut belum tersedia pada formulir: "
            + ", ".join(missing_features)
        )

    return pd.DataFrame([row], columns=features)


def get_estimator_classes(model):
    """Mengambil kelas target dari model biasa atau Pipeline."""
    classes = getattr(model, "classes_", None)

    if classes is None and hasattr(model, "named_steps"):
        final_estimator = list(model.named_steps.values())[-1]
        classes = getattr(final_estimator, "classes_", None)

    return classes


def convert_prediction_to_label(prediction):
    """
    Mengubah kode kelas hasil prediksi menjadi label yang ditampilkan.
    Pemetaan mengikuti kode aplikasi sebelumnya:
    1 = Berprestasi dan 0 = Tidak Berprestasi.
    Fungsi ini hanya mengubah tampilan label, bukan menentukan prediksi.
    """
    value = prediction.item() if hasattr(prediction, "item") else prediction

    if isinstance(value, str):
        label = value.strip().lower()

        if "tidak berprestasi" in label or label in {"0", "tidak"}:
            return "Tidak Berprestasi"

        if "berprestasi" in label or label in {"1", "ya"}:
            return "Berprestasi"

        return str(prediction)

    if value == 1:
        return "Berprestasi"

    if value == 0:
        return "Tidak Berprestasi"

    return str(value)


def predict_one(model, input_df):
    """
    Meminta model menghasilkan prediksi dari data input.
    Label prediksi berasal dari model.predict(), bukan ditentukan manual.
    """
    prediction = model.predict(input_df)[0]
    label = convert_prediction_to_label(prediction)
    confidence = None

    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(input_df)[0]
            classes = get_estimator_classes(model)

            if classes is not None:
                class_list = list(classes)
                predicted_index = class_list.index(prediction)
                confidence = float(probabilities[predicted_index])

        except (ValueError, TypeError, IndexError):
            confidence = None

    return label, confidence


def show_prediction(label, confidence=None):
    """Menampilkan hasil prediksi satu algoritma."""
    if label == "Berprestasi":
        st.success("🎉 Hasil Prediksi: BERPRESTASI")
    elif label == "Tidak Berprestasi":
        st.warning("Hasil Prediksi: TIDAK BERPRESTASI")
    else:
        st.info(f"Hasil Prediksi: {label}")

    if confidence is not None:
        st.metric(
            "Probabilitas kelas yang diprediksi",
            f"{confidence:.2%}"
        )
        st.caption(
            "Probabilitas merupakan keluaran model, bukan jaminan "
            "bahwa prediksi pasti benar."
        )


def show_evaluation_comparison():
    """Menampilkan evaluasi ketiga algoritma dan algoritma terbaik."""
    evaluation_df = pd.DataFrame(EVALUATION_DATA)
    best_model = evaluation_df.loc[
        evaluation_df["F1-Score"].idxmax()
    ]

    st.subheader("🏆 Kesimpulan Algoritma Terbaik")
    col1, col2 = st.columns([1, 2])

    with col1:
        st.metric(
            "F1-Score Tertinggi",
            f"{best_model['F1-Score']:.2%}"
        )

    with col2:
        st.markdown(f"### 🥇 {best_model['Algoritma']}")
        st.write(
            f"{best_model['Algoritma']} memperoleh nilai F1-Score "
            f"tertinggi sebesar {best_model['F1-Score']:.2%}. "
            "Dengan demikian, algoritma tersebut menjadi yang terbaik "
            "berdasarkan metrik F1-Score pada data testing."
        )

# =========================================================
# 4. NAVIGASI SIDEBAR
# =========================================================
with st.sidebar:
    st.title("🎓 Sistem Klasifikasi Performa Akademik")

    menu = option_menu(
        menu_title="Menu",
        options=[
            "Beranda",
            "K-Nearest Neighbor",
            "Decision Tree",
            "Random Forest",
            "Bandingkan Ketiga Algoritma"
        ],
        icons=[
            "house",
            "search",
            "diagram-3",
            "tree",
            "bar-chart"
        ],
        menu_icon="cast",
        default_index=0,
        orientation="vertical"
    )


# =========================================================
# 5. HALAMAN BERANDA
# =========================================================
if menu == "Beranda":
    st.title("🎓 Aplikasi Klasifikasi Performa Akademik")
    st.write(
        "Aplikasi ini memperkirakan kategori performa akademik siswa "
        "berdasarkan karakteristik yang dimasukkan oleh pengguna."
    )
    st.divider()

    st.subheader("Ringkasan Aplikasi")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Jumlah Algoritma", len(models))

    with col2:
        st.metric("Jumlah Fitur", len(features))

    with col3:
        st.metric("Kategori Target", "2")

    st.divider()

    st.subheader("📈 Distribusi Performa Akademik Siswa")
    st.write(
        "Distribusi siswa berdasarkan kategori performa akademik "
        "yang dibentuk dari nilai akhir (G3), dengan batas nilai 10."
    )

    data_performa = pd.DataFrame({
        "Kategori": ["Berprestasi", "Tidak Berprestasi"],
        "Jumlah Siswa": [265, 130]
    })

    col1, col2 = st.columns([1.3, 1])

    with col1:
        fig_performa = px.pie(
            data_performa,
            names="Kategori",
            values="Jumlah Siswa",
            hole=0.45,
            color="Kategori",
            color_discrete_map={
                "Berprestasi": "#16A34A",
                "Tidak Berprestasi": "#F59E0B"
            }
        )

        fig_performa.update_traces(
            textinfo="percent+label",
            textposition="inside"
        )

        fig_performa.update_layout(
            height=350,
            margin=dict(t=30, b=20, l=20, r=20),
            showlegend=False
        )

        st.plotly_chart(fig_performa, use_container_width=True)

    with col2:
        st.markdown("#### Ringkasan Kategori")
        st.metric("Berprestasi", "265 Siswa")
        st.metric("Tidak Berprestasi", "130 Siswa")

    st.divider()

    show_evaluation_comparison()
    st.divider()

    st.subheader("⚙️ Alur Proses Klasifikasi")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.info("**1. Input Data**\n\nMemasukkan karakteristik siswa.")

    with col2:
        st.info("**2. Preprocessing**\n\nMempersiapkan data.")

    with col3:
        st.info("**3. Klasifikasi**\n\nMemproses data menggunakan algoritma.")

    with col4:
        st.info("**4. Hasil Prediksi**\n\nMenampilkan kategori performa siswa.")

    st.divider()
    st.caption(
        "Aplikasi Klasifikasi Performa Akademik Siswa "
        "| KNN, Decision Tree, dan Random Forest"
    )


# =========================================================
# 6. HALAMAN PENGUJIAN ALGORITMA
#    Setiap halaman memiliki input dan prediksi tersendiri.
# =========================================================
else:
    is_comparison_page = menu == "Bandingkan Ketiga Algoritma"

    st.title("🎓 Klasifikasi Performa Akademik Siswa")

    if is_comparison_page:
        st.write(
            "Masukkan data siswa pada formulir berikut untuk menguji "
            "KNN, Decision Tree, dan Random Forest secara bersamaan. "
            "Formulir ini merupakan pengujian baru dan tidak mengambil "
            "hasil input dari halaman algoritma lainnya."
        )
    else:
        st.write(
            f"Masukkan data siswa untuk memperoleh prediksi menggunakan "
            f"algoritma **{menu}** saja."
        )

    st.divider()
    st.subheader("📝 Formulir Input Data Siswa")

    # Formulir ini ditampilkan pada halaman yang sedang dipilih.
    # Pada halaman perbandingan, satu input yang sama dikirim ke 3 model.
    with st.form(key=f"form_prediksi_{menu}"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Usia",
                min_value=13,
                max_value=30,
                value=17,
                step=1
            )

            sex_label = st.selectbox(
                "Jenis Kelamin",
                ["Laki-laki", "Perempuan"]
            )

            school_label = st.selectbox(
                "Sekolah",
                [
                    "Gabriel Pereira (GP)",
                    "Mousinho da Silveira (MS)"
                ]
            )

            studytime = st.selectbox(
                "Waktu Belajar per Minggu",
                [1, 2, 3, 4],
                format_func=lambda value: {
                    1: "1) Kurang dari 2 jam",
                    2: "2) 2 sampai 5 jam",
                    3: "3) 5 sampai 10 jam",
                    4: "4) Lebih dari 10 jam"
                }[value]
            )

            paid_label = st.selectbox(
                "Mengikuti Les Tambahan",
                ["Ya", "Tidak"]
            )

            internet_label = st.selectbox(
                "Memiliki Akses Internet",
                ["Ya", "Tidak"]
            )

            absences = st.number_input(
                "Jumlah Ketidakhadiran",
                min_value=0,
                max_value=100,
                value=0,
                step=1
            )

        with col2:
            activities_label = st.selectbox(
                "Mengikuti Kegiatan Ekstrakurikuler",
                ["Ya", "Tidak"]
            )

            famrel = st.slider(
                "Hubungan Keluarga (1 = Buruk, 5 = Sangat Baik)",
                1, 5, 3
            )

            freetime = st.slider(
                "Waktu Luang (1 = Sangat Sedikit, 5 = Sangat Banyak)",
                1, 5, 3
            )

            health = st.slider(
                "Kondisi Kesehatan (1 = Sangat Buruk, 5 = Sangat Baik)",
                1, 5, 3
            )

            goout = st.slider(
                "Frekuensi Keluar Bersama Teman (1-5)",
                1, 5, 3
            )

            g1 = st.number_input(
                "Nilai Akademik G1",
                min_value=0,
                max_value=20,
                value=10,
                step=1
            )

            g2 = st.number_input(
                "Nilai Akademik G2",
                min_value=0,
                max_value=20,
                value=10,
                step=1
            )

        st.caption(
            "Kode kategori disesuaikan dengan dataset training: "
            "jenis kelamin M/F, sekolah GP/MS, dan pilihan ya/tidak "
            "menjadi yes/no."
        )

        submit = st.form_submit_button(
            "🔍 Proses Prediksi",
            use_container_width=True
        )

    # =====================================================
    # 7. PROSES PREDIKSI
    # =====================================================
    if submit:
        input_values = {
            "Age": age,
            "Sex": "M" if sex_label == "Laki-laki" else "F",
            "School": "GP" if school_label.endswith("(GP)") else "MS",
            "Studytime": studytime,
            "Paid": "yes" if paid_label == "Ya" else "no",
            "Internet": "yes" if internet_label == "Ya" else "no",
            "Absences": absences,
            "Activities": "yes" if activities_label == "Ya" else "no",
            "Famrel": famrel,
            "Freetime": freetime,
            "Health": health,
            "Goout": goout,
            "G1": g1,
            "G2": g2
        }

        try:
            input_df = create_input_dataframe(input_values)

            st.divider()
            st.subheader("📋 Data yang Diproses")
            st.dataframe(
                input_df,
                use_container_width=True,
                hide_index=True
            )

            st.divider()
            st.subheader("📊 Hasil Klasifikasi")

            if is_comparison_page:
                # Ketiga model menerima DataFrame input yang sama.
                prediction_results = {}

                for model_name, model in models.items():
                    prediction_results[model_name] = predict_one(
                        model,
                        input_df
                    )

                # Tampilkan hasil tiap algoritma secara terpisah.
                result_columns = st.columns(3)

                for column, model_name in zip(
                    result_columns,
                    models.keys()
                ):
                    label, confidence = prediction_results[model_name]

                    with column:
                        with st.container(border=True):
                            st.markdown(f"#### {model_name}")
                            show_prediction(label, confidence)

                # Tabel ringkasan hasil prediksi dari input yang sama.
                summary_rows = []

                for model_name, (label, confidence) in prediction_results.items():
                    summary_rows.append({
                        "Algoritma": model_name,
                        "Hasil Prediksi": label,
                        "Probabilitas": (
                            f"{confidence:.2%}"
                            if confidence is not None
                            else "Tidak tersedia"
                        )
                    })
                prediction_counts = pd.Series(
                    [
                        result[0]
                        for result in prediction_results.values()
                    ]
                ).value_counts()

                highest_count = prediction_counts.max()
                majority_labels = prediction_counts[
                    prediction_counts == highest_count
                ].index.tolist()

                st.subheader("Kesimpulan Hasil Prediksi")
                if len(majority_labels) == 1:
                    st.info(
                        f"Sebagian besar algoritma memprediksi siswa "
                        f"**{majority_labels[0]}** "
                        f"({highest_count} dari {len(models)} algoritma)."
                    )
                else:
                    st.warning(
                        "Hasil prediksi ketiga algoritma terbagi sama "
                        "sehingga tidak terdapat satu kategori mayoritas."
                    )

                st.caption(
                    "Kesimpulan mayoritas hanya merangkum prediksi untuk "
                    "data siswa yang sedang diuji. Kesimpulan ini tidak "
                    "menentukan algoritma terbaik."
                )

                st.divider()

            else:
                # Halaman algoritma tunggal hanya menjalankan model terpilih.
                selected_model = models[menu]
                label, confidence = predict_one(
                    selected_model,
                    input_df
                )

                show_prediction(label, confidence)
                st.write(f"**Algoritma yang digunakan:** {menu}")

        except Exception as error:
            st.error(f"Prediksi tidak dapat dilakukan: {error}")
            st.info(
                "Periksa kesesuaian nama fitur, urutan fitur, dan kode "
                "kategori input dengan preprocessing serta model "
                "yang disimpan dari notebook."
            )
