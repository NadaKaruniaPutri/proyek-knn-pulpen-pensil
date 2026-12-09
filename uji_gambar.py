
from pathlib import Path
import cv2
import joblib

from skimage.feature import hog

# Lokasi folder penelitian
folder_utama = Path(__file__).resolve().parent

# Membaca model KNN yang sudah disimpan
lokasi_model = folder_utama / "model_knn.pkl"
model = joblib.load(lokasi_model)

# Memasukkan lokasi foto yang ingin diuji
lokasi_gambar = input(
    "Masukkan lokasi lengkap foto yang ingin diuji: "
).strip().strip('"')

# Membaca gambar dan mengubahnya menjadi grayscale
gambar = cv2.imread(lokasi_gambar)

if gambar is None:
    print("Gambar tidak dapat dibaca. Periksa lokasi file.")
    raise SystemExit

grayscale = cv2.cvtColor(gambar, cv2.COLOR_BGR2GRAY)

# Menyamakan ukuran gambar dengan data penelitian
gambar_ubah = cv2.resize(
    grayscale, (128, 128),
    interpolation=cv2.INTER_AREA
)

# Mengambil fitur HOG dengan pengaturan yang sama
ciri_hog = hog(
    gambar_ubah,
    orientations=9,
    pixels_per_cell=(16, 16),
    cells_per_block=(2, 2),
    block_norm="L2-Hys"
)

# Memprediksi kategori gambar
hasil = model.predict([ciri_hog])[0]

print("\n=== HASIL PENGUJIAN CITRA ===")
print("Nama file:", Path(lokasi_gambar).name)
print("Hasil prediksi:", hasil)
