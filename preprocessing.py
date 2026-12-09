
from pathlib import Path
import cv2

# Lokasi folder utama penelitian
folder_utama = Path(__file__).resolve().parent

# Folder sumber dan hasil preprocessing
kategori = ["Pulpen", "Pensil"]
folder_hasil = folder_utama / "hasil_preprocessing"

ukuran = (128, 128)
jumlah_berhasil = 0
jumlah_gagal = 0

for kelas in kategori:
    folder_input = folder_utama / kelas
    folder_output = folder_hasil / kelas
    folder_output.mkdir(parents=True, exist_ok=True)

    for file_gambar in folder_input.iterdir():
        if file_gambar.suffix.lower() not in [
            ".jpg", ".jpeg", ".png", ".bmp"
        ]:
            continue

        gambar = cv2.imread(str(file_gambar))

        if gambar is None:
            print(f"Gagal membaca: {file_gambar.name}")
            jumlah_gagal += 1
            continue

        # Mengubah gambar menjadi grayscale
        grayscale = cv2.cvtColor(gambar, cv2.COLOR_BGR2GRAY)

        # Menyamakan ukuran gambar menjadi 128 x 128
        gambar_ubah = cv2.resize(
            grayscale, ukuran, interpolation=cv2.INTER_AREA
        )

        # Menyimpan gambar hasil preprocessing
        nama_hasil = file_gambar.stem + "_hasil.png"
        lokasi_hasil = folder_output / nama_hasil
        cv2.imwrite(str(lokasi_hasil), gambar_ubah)

        jumlah_berhasil += 1
        print(f"Berhasil: {kelas}/{file_gambar.name}")

print("\nPreprocessing selesai!")
print(f"Berhasil diproses: {jumlah_berhasil}")
print(f"Gagal diproses: {jumlah_gagal}")
