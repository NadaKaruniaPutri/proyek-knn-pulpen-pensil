import joblib
from pathlib import Path
import cv2
import numpy as np

from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Lokasi folder penelitian
folder_utama = Path(__file__).resolve().parent
folder_dataset = folder_utama / "hasil_preprocessing"

# Nama kategori gambar
kategori = ["Pulpen", "Pensil"]

fitur = []
label = []

# Membaca gambar dan mengambil fitur HOG
for kelas in kategori:
    folder_kelas = folder_dataset / kelas

    for file_gambar in folder_kelas.iterdir():
        if file_gambar.suffix.lower() not in [".png", ".jpg", ".jpeg"]:
            continue

        gambar = cv2.imread(str(file_gambar), cv2.IMREAD_GRAYSCALE)

        if gambar is None:
            print(f"Gambar gagal dibaca: {file_gambar.name}")
            continue

        ciri_hog = hog(
            gambar,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )

        fitur.append(ciri_hog)
        label.append(kelas)

# Mengubah fitur dan label menjadi array
X = np.array(fitur)
y = np.array(label)

print("Jumlah gambar terbaca:", len(y))
print("Jumlah citra Pulpen:", np.sum(y == "Pulpen"))
print("Jumlah citra Pensil:", np.sum(y == "Pensil"))

if len(y) < 10 or len(set(y)) < 2:
    raise ValueError(
        "Dataset kurang atau salah satu kategori tidak ditemukan. "
        "Periksa folder hasil_preprocessing."
    )

# Membagi data: 80% data latih dan 20% data uji
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nJumlah data latih:", len(X_train))
print("Jumlah data uji:", len(X_test))

# Membuat dan melatih model KNN
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Menyimpan model KNN yang sudah dilatih
lokasi_model = folder_utama / "model_knn.pkl"
joblib.dump(model, lokasi_model)

print(f"Model berhasil disimpan: {lokasi_model}")

# Menyimpan data fitur dan label
lokasi_fitur = folder_utama / "data_fitur_label.npz"
np.savez(lokasi_fitur, fitur=X, label=y)

print(f"Data fitur dan label berhasil disimpan: {lokasi_fitur}")


# Menguji model
prediksi = model.predict(X_test)

# Menampilkan hasil evaluasi
akurasi = accuracy_score(y_test, prediksi)

print("\n=== HASIL KLASIFIKASI KNN ===")
print(f"Akurasi: {akurasi * 100:.2f}%")

print("\nLaporan klasifikasi:")
print(classification_report(
    y_test, prediksi,
    labels=["Pulpen", "Pensil"],
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(
    y_test, prediksi,
    labels=["Pulpen", "Pensil"]
))


# Menyimpan model KNN yang sudah dilatih
import joblib

lokasi_model = folder_utama / "model_knn.pkl"
joblib.dump(model, lokasi_model)

print(f"Model berhasil disimpan: {lokasi_model}")

# Menyimpan data fitur dan label
lokasi_fitur = folder_utama / "data_fitur_label.npz"
np.savez(lokasi_fitur, fitur=X, label=y)

print(f"Data fitur dan label berhasil disimpan: {lokasi_fitur}")
