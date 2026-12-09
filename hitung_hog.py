from pathlib import Path
import cv2
import csv
from skimage.feature import hog

# Lokasi folder program
folder_utama = Path(__file__).resolve().parent
folder_hasil = folder_utama / "hasil_preprocessing"

# File hasil ekstraksi fitur
file_csv = folder_utama / "fitur_hog_asli.csv"

kategori = ["Pulpen", "Pensil"]

# Pengaturan HOG
ukuran_sel = (8, 8)
ukuran_blok = (2, 2)
jumlah_bin = 9

jumlah_berhasil = 0
jumlah_gagal = 0

with open(file_csv, "w", newline="", encoding="utf-8-sig") as file:
    penulis = csv.writer(file)

    header = ["Nama Gambar", "Kelas"]
    header += [
        f"HOG_{i+1}" for i in range(8100)
    ]
    penulis.writerow(header)

    for kelas in kategori:
        folder_kelas = folder_hasil / kelas

        if not folder_kelas.exists():
            print(f"Folder tidak ditemukan: {folder_kelas}")
            continue

        for gambar_file in sorted(folder_kelas.iterdir()):
            if gambar_file.suffix.lower() not in [
                ".jpg", ".jpeg", ".png", ".bmp"
            ]:
                continue

            gambar = cv2.imread(
                str(gambar_file),
                cv2.IMREAD_GRAYSCALE
            )

            if gambar is None:
                print(f"Gagal membaca: {gambar_file.name}")
                jumlah_gagal += 1
                continue

            gambar = cv2.resize(gambar, (128, 128))

            fitur = hog(
                gambar,
                orientations=jumlah_bin,
                pixels_per_cell=ukuran_sel,
                cells_per_block=ukuran_blok,
                block_norm="L2-Hys",
                feature_vector=True
            )

            baris = [
                gambar_file.name,
                kelas
            ] + fitur.tolist()

            penulis.writerow(baris)

            jumlah_berhasil += 1
            print(f"HOG berhasil: {kelas}/{gambar_file.name}")

print("\nEkstraksi HOG selesai!")
print(f"Berhasil: {jumlah_berhasil}")
print(f"Gagal: {jumlah_gagal}")
print(f"File hasil: {file_csv}")