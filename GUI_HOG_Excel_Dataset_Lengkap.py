import os
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import hog
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}


def extract_hog(path):
    img = Image.open(path).convert('L').resize((128, 128))
    arr = np.asarray(img, dtype=np.uint8)
    features = hog(
        arr,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        visualize=False,
        feature_vector=True
    )
    return features


def style_sheet(ws, freeze='A2'):
    ws.freeze_panes = freeze
    ws.auto_filter.ref = ws.dimensions
    for cell in ws[1]:
        cell.font = Font(bold=True, color='FFFFFF')
        cell.fill = PatternFill('solid', fgColor='24527A')
        cell.alignment = Alignment(horizontal='center')
    ws.row_dimensions[1].height = 22


def main():
    root = tk.Tk()
    root.withdraw()
    messagebox.showinfo(
        'Pilih folder dataset',
        'Pilih folder hasil_preprocessing yang di dalamnya terdapat folder Pulpen dan Pensil.'
    )
    folder = filedialog.askdirectory(title='Pilih folder hasil_preprocessing')
    if not folder:
        return

    base = Path(folder)
    records = []
    errors = []
    expected = ['Pulpen', 'Pensil']
    for label in expected:
        class_dir = base / label
        if not class_dir.is_dir():
            errors.append(f'Folder kelas tidak ditemukan: {class_dir}')
            continue
        files = sorted([p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
        for p in files:
            try:
                feats = extract_hog(p)
                records.append((label, p.name, str(p), feats))
            except Exception as e:
                errors.append(f'{p.name}: {e}')

    if not records:
        messagebox.showerror('Tidak ada gambar', 'Tidak ada gambar yang berhasil diproses. Pastikan folder Pulpen dan Pensil ada.')
        return

    n_features = len(records[0][3])
    if any(len(r[3]) != n_features for r in records):
        messagebox.showerror('Fitur tidak konsisten', 'Ada gambar yang menghasilkan jumlah fitur berbeda.')
        return

    out_path = filedialog.asksaveasfilename(
        title='Simpan workbook Excel',
        initialfile='Hasil_Ekstraksi_HOG_Dataset.xlsx',
        defaultextension='.xlsx',
        filetypes=[('Excel Workbook', '*.xlsx')]
    )
    if not out_path:
        return

    wb = Workbook()
    ws_info = wb.active
    ws_info.title = 'Ringkasan'
    summary = [
        ['Keterangan', 'Nilai'],
        ['Folder dataset', str(base)],
        ['Jumlah gambar berhasil', len(records)],
        ['Jumlah Pulpen', sum(1 for r in records if r[0] == 'Pulpen')],
        ['Jumlah Pensil', sum(1 for r in records if r[0] == 'Pensil')],
        ['Ukuran citra setelah resize', '128 × 128 piksel'],
        ['Konversi', 'Grayscale'],
        ['HOG orientations', 9],
        ['pixels_per_cell', '(8, 8)'],
        ['cells_per_block', '(2, 2)'],
        ['block_norm', 'L2-Hys'],
        ['Jumlah fitur per gambar', n_features],
        ['Catatan', 'Setiap baris pada Vektor_Fitur mewakili satu gambar; kolom HOG berisi descriptor hasil ekstraksi.'],
    ]
    for row in summary:
        ws_info.append(row)
    style_sheet(ws_info)
    ws_info.column_dimensions['A'].width = 31
    ws_info.column_dimensions['B'].width = 95

    ws = wb.create_sheet('Vektor_Fitur')
    headers = ['Label', 'Nama_Gambar', 'Lokasi_File'] + [f'HOG_{i}' for i in range(1, n_features + 1)]
    ws.append(headers)
    for label, name, path, feats in records:
        ws.append([label, name, path] + [float(v) for v in feats])
    style_sheet(ws)
    ws.column_dimensions['A'].width = 14
    ws.column_dimensions['B'].width = 24
    ws.column_dimensions['C'].width = 70
    # Keep descriptor columns compact; do not format all 8,100 columns individually.

    ws_sample = wb.create_sheet('Contoh_10_Fitur')
    ws_sample.append(['Label', 'Nama_Gambar'] + [f'HOG_{i}' for i in range(1, min(10, n_features) + 1)])
    for label, name, path, feats in records:
        ws_sample.append([label, name] + [float(v) for v in feats[:10]])
    style_sheet(ws_sample)
    ws_sample.column_dimensions['A'].width = 14
    ws_sample.column_dimensions['B'].width = 24

    # Sheet tambahan: penjelasan konsep gradien untuk membantu dokumentasi.
    ws_grad = wb.create_sheet('Ilustrasi_Gradien')
    grad_rows = [
        ['ILUSTRASI KONSEP GRADIEN HOG'],
        ['Tahap', 'Penjelasan'],
        ['1. Grayscale', 'Citra warna diubah menjadi intensitas grayscale sebelum ekstraksi.'],
        ['2. Gradien horizontal (Gx)', 'Mengukur perubahan intensitas arah kiri-kanan; pendekatan pusat: (kanan - kiri) / 2.'],
        ['3. Gradien vertikal (Gy)', 'Mengukur perubahan intensitas arah atas-bawah; pendekatan pusat: (bawah - atas) / 2.'],
        ['4. Magnitude', 'Kekuatan gradien: sqrt(Gx^2 + Gy^2).'],
        ['5. Orientation', 'Arah gradien dihitung dari atan2(Gy, Gx), lalu dibin ke histogram orientasi.'],
        ['6. Histogram cell', 'Nilai magnitude menyumbang ke bin orientasi pada cell.'],
        ['7. Block normalization', 'Histogram cell dinormalisasi per block (pada konfigurasi ini L2-Hys).'],
        ['Penting', 'Sheet ini menjelaskan alur konsep, bukan hitungan manual lengkap 8.100 descriptor. Nilai descriptor sebenarnya terdapat di sheet Vektor_Fitur.']
    ]
    for row in grad_rows:
        ws_grad.append(row)
    style_sheet(ws_grad)
    ws_grad.column_dimensions['A'].width = 30
    ws_grad.column_dimensions['B'].width = 115

    wb.save(out_path)
    msg = f'Berhasil! {len(records)} gambar diproses, masing-masing {n_features} fitur.\n\nFile Excel:\n{out_path}'
    if errors:
        msg += '\n\nCatatan beberapa file/folder tidak diproses:\n' + '\n'.join(errors[:12])
    messagebox.showinfo('Selesai', msg)


if __name__ == '__main__':
    main()
