import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
from PIL import Image
from skimage.feature import hog
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

EXTS={'.jpg','.jpeg','.png','.bmp'}
def extract(path):
    with Image.open(path) as im:
        gray=np.asarray(im.convert('L').resize((128,128)),dtype=np.uint8)
    return hog(gray, orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2), block_norm='L2-Hys', visualize=False, feature_vector=True)
def style(ws):
    ws.freeze_panes='A2'
    if ws.max_row>1: ws.auto_filter.ref=ws.dimensions
    for c in ws[1]:
        c.font=Font(bold=True,color='FFFFFF'); c.fill=PatternFill('solid',fgColor='24527A'); c.alignment=Alignment(horizontal='center')
def main():
    root=tk.Tk(); root.withdraw()
    messagebox.showinfo('Pilih dataset','Pilih folder induk yang berisi subfolder Pulpen dan Pensil.')
    folder=filedialog.askdirectory(title='Pilih folder induk Pulpen dan Pensil')
    if not folder:return
    base=Path(folder); rows=[]
    for label in ('Pulpen','Pensil'):
        d=base/label
        if not d.is_dir(): messagebox.showerror('Folder tidak ditemukan',str(d)); return
        files=sorted([p for p in d.iterdir() if p.is_file() and p.suffix.lower() in EXTS],key=lambda p:p.name.lower())
        if not files: messagebox.showerror('Kosong',f'Tidak ada JPG/JPEG/PNG/BMP di {d}'); return
        for p in files:
            try: rows.append((label,p.name,str(p),extract(p)))
            except Exception as e: messagebox.showerror('Gagal membaca',f'{p.name}\n{e}'); return
    nf=len(rows[0][3])
    if any(len(r[3])!=nf for r in rows): messagebox.showerror('Error','Panjang fitur tidak konsisten'); return
    out=filedialog.asksaveasfilename(title='Simpan Excel',initialfile='Hasil_Ekstraksi_HOG_Nama_Rapi.xlsx',defaultextension='.xlsx',filetypes=[('Excel Workbook','*.xlsx')])
    if not out:return
    wb=Workbook(); ws=wb.active; ws.title='Ringkasan'
    for row in [['Keterangan','Nilai'],['Folder dataset',str(base)],['Jumlah gambar',len(rows)],['Pulpen',sum(r[0]=='Pulpen' for r in rows)],['Pensil',sum(r[0]=='Pensil' for r in rows)],['Format didukung','JPG/JPEG/PNG/BMP'],['Input HOG','128×128 grayscale'],['Orientations',9],['Pixels per cell','(8,8)'],['Cells per block','(2,2)'],['Block normalization','L2-Hys'],['Jumlah fitur per gambar',nf],['Catatan','Nama file diambil langsung dari folder dataset.']]: ws.append(row)
    style(ws); ws.column_dimensions['A'].width=32; ws.column_dimensions['B'].width=95
    w=wb.create_sheet('Vektor_Fitur'); w.append(['Label','Nama_Gambar','Lokasi_File']+[f'HOG_{i}' for i in range(1,nf+1)])
    for label,name,path,f in rows:w.append([label,name,path]+[float(x) for x in f])
    style(w); w.column_dimensions['A'].width=14; w.column_dimensions['B'].width=24; w.column_dimensions['C'].width=75
    s=wb.create_sheet('Contoh_10_Fitur'); s.append(['Label','Nama_Gambar']+[f'HOG_{i}' for i in range(1,11)])
    for label,name,path,f in rows:s.append([label,name]+[float(x) for x in f[:10]])
    style(s); s.column_dimensions['A'].width=14; s.column_dimensions['B'].width=24
    g=wb.create_sheet('Ilustrasi_Gradien')
    for row in [['Tahap','Penjelasan'],['Grayscale','Citra diubah menjadi grayscale dan resize 128×128.'],['Gradien','Mengukur perubahan intensitas horizontal (Gx) dan vertikal (Gy).'],['Magnitude','Menggambarkan kekuatan gradien.'],['Orientasi','Arah gradien memberi kontribusi pada bin histogram.'],['Histogram cell','Mengumpulkan magnitude berdasarkan orientasi pada cell.'],['Normalisasi block','Histogram block dinormalisasi dengan L2-Hys.'],['Catatan','Ini ringkasan konsep, bukan hitungan manual lengkap 8100 nilai.']]:g.append(row)
    style(g); g.column_dimensions['A'].width=25; g.column_dimensions['B'].width=110
    try:wb.save(out)
    except PermissionError:messagebox.showerror('Excel terbuka','Tutup workbook Excel tujuan lalu ulangi.');return
    messagebox.showinfo('Berhasil',f'Excel selesai dibuat.\nGambar: {len(rows)}\nFitur per gambar: {nf}\n\n{out}')
if __name__=='__main__':main()
