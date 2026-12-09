
from pathlib import Path
import cv2

folder = Path("hasil_preprocessing")

for kategori in ["Pulpen", "Pensil"]:
    print("\nKategori:", kategori)

    jumlah = 0

    for nomor in range(1, 31):
        file = folder / kategori / f"{kategori}_{nomor}.png"

        gambar = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)

        if gambar is None:
            print("Tidak ditemukan:", file)
        else:
            jumlah += 1
            print(file.name, gambar.shape)

    print("Jumlah terbaca:", jumlah)
