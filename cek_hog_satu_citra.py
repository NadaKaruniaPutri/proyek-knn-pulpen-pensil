import numpy as np
import csv
from pathlib import Path
from tkinter import Tk, filedialog
from PIL import Image
from skimage.feature import hog

# Membuka jendela untuk memilih gambar
root = Tk()
root.withdraw()

file_gambar = filedialog.askopenfilename(
    title="Pilih gambar pulpen atau pensil",
    filetypes=[("File gambar", "*.png *.jpg *.jpeg")]
)

if not file_gambar:
    print("Tidak ada gambar yang dipilih.")
    exit()

# Membaca dan mempersiapkan citra
gambar = Image.open(file_gambar).convert("L")
gambar = gambar.resize((128, 128))
gambar_array = np.array(gambar)

# Ekstraksi fitur HOG
fitur_hog = hog(
    gambar_array,
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    feature_vector=True
)

print("\n=== HASIL EKSTRAKSI HOG ===")
print("Nama gambar:", Path(file_gambar).name)
print("Ukuran citra:", gambar_array.shape)
print("Jumlah fitur HOG:", len(fitur_hog))
print("10 nilai fitur pertama:")
print(fitur_hog[:10])

# Menyimpan seluruh nilai fitur ke CSV
lokasi_csv = Path(file_gambar).parent / "hasil_fitur_hog.csv"

with open(lokasi_csv, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(
        [f"HOG_{i+1}" for i in range(len(fitur_hog))]
    )
    writer.writerow(fitur_hog)

print("\nSeluruh fitur disimpan di:")
print(lokasi_csv)