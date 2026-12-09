
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tkinter import Tk, filedialog, messagebox
from skimage.feature import hog
from sklearn.model_selection import train_test_split

def pilih_folder():
    root = Tk()
    root.withdraw()

    folder = filedialog.askdirectory(
        title="Pilih folder hasil_preprocessing"
    )

    root.destroy()
    return folder

def proses_dataset():

    folder = pilih_folder()

    if not folder:
        return

    folder_dataset = Path(folder)
    kategori = ["Pulpen", "Pensil"]

    fitur = []
    label = []
    nama_file = []

    # Membaca gambar mengikuti urutan kategori
    # dan urutan iterasi folder seperti kode classifier
    for kelas in kategori:

        folder_kelas = folder_dataset / kelas

        if not folder_kelas.exists():
            messagebox.showerror(
                "Folder tidak ditemukan",
                f"Folder {kelas} tidak ditemukan!"
            )
            return

        for file_gambar in folder_kelas.iterdir():

            if file_gambar.suffix.lower() not in [
                ".png", ".jpg", ".jpeg"
            ]:
                continue

            gambar = cv2.imread(
                str(file_gambar),
                cv2.IMREAD_GRAYSCALE
            )

            if gambar is None:
                print("Gagal membaca:", file_gambar.name)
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
            nama_file.append(file_gambar.name)

    if len(fitur) == 0:
        messagebox.showerror(
            "Error",
            "Tidak ada gambar yang berhasil dibaca."
        )
        return

    X = np.array(fitur)
    y = np.array(label)

    # Membagi data menggunakan konfigurasi classifier
    indeks = np.arange(len(y))

    indeks_latih, indeks_uji = train_test_split(
        indeks,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Membuat tabel semua data
    data_semua = pd.DataFrame(X)

    data_semua.columns = [
        f"HOG_{i+1}" for i in range(X.shape[1])
    ]

    data_semua.insert(0, "Nama_File", nama_file)
    data_semua.insert(1, "Label", y)

    data_semua["Jenis_Data"] = "Data Latih"
    data_semua.loc[indeks_uji, "Jenis_Data"] = "Data Uji"

    # Data latih
    data_latih = data_semua.iloc[
        indeks_latih
    ].copy()

    # Data uji
    data_uji = data_semua.iloc[
        indeks_uji
    ].copy()

    # Ringkasan jumlah data
    ringkasan = pd.DataFrame({
        "Keterangan": [
            "Total gambar berhasil dibaca",
            "Jumlah fitur HOG",
            "Jumlah data latih",
            "Jumlah data uji",
            "Persentase data latih",
            "Persentase data uji",
            "Orientations",
            "Pixels per cell",
            "Cells per block",
            "Block normalization",
            "Random state",
            "Stratify"
        ],
        "Nilai": [
            len(y),
            X.shape[1],
            len(indeks_latih),
            len(indeks_uji),
            "80%",
            "20%",
            9,
            "(16, 16)",
            "(2, 2)",
            "L2-Hys",
            42,
            "y"
        ]
    })

    # Ringkasan 10 fitur pertama
    kolom_fitur = [
        f"HOG_{i+1}" for i in range(min(10, X.shape[1]))
    ]

    ringkas_10 = data_semua[
        ["Nama_File", "Label", "Jenis_Data"] + kolom_fitur
    ].copy()

    # Simpan Excel
    lokasi_simpan = filedialog.asksaveasfilename(
        title="Simpan hasil Excel",
        defaultextension=".xlsx",
        filetypes=[("Excel Workbook", "*.xlsx")],
        initialfile="Dataset_HOG_Latih_Uji.xlsx"
    )

    if not lokasi_simpan:
        return

    with pd.ExcelWriter(
        lokasi_simpan,
        engine="openpyxl"
    ) as writer:

        ringkasan.to_excel(
            writer,
            sheet_name="Ringkasan",
            index=False
        )

        data_semua.to_excel(
            writer,
            sheet_name="Semua_Data",
            index=False
        )

        data_latih.to_excel(
            writer,
            sheet_name="Data_Latih",
            index=False
        )

        data_uji.to_excel(
            writer,
            sheet_name="Data_Uji",
            index=False
        )

        ringkas_10.to_excel(
            writer,
            sheet_name="Ringkas_10_Fitur",
            index=False
        )

    messagebox.showinfo(
        "Berhasil",
        f"Excel berhasil dibuat!\n\n"
        f"Total gambar: {len(y)}\n"
        f"Data latih: {len(indeks_latih)}\n"
        f"Data uji: {len(indeks_uji)}\n"
        f"Jumlah fitur HOG: {X.shape[1]}\n\n"
        f"Lokasi:\n{lokasi_simpan}"
    )

# GUI utama
root = Tk()
root.title("Ekspor Dataset HOG ke Excel")
root.geometry("450x220")

judul = __import__("tkinter").Label(
    root,
    text="EKSPOR DATASET HOG KE EXCEL",
    font=("Arial", 14, "bold")
)
judul.pack(pady=25)

tombol = __import__("tkinter").Button(
    root,
    text="PILIH FOLDER DAN BUAT EXCEL",
    font=("Arial", 11),
    command=proses_dataset,
    width=32,
    height=2
)
tombol.pack(pady=10)

root.mainloop()