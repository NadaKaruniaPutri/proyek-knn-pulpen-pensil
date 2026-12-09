import cv2

gambar = cv2.imread(
    r"hasil_preprocessing/Pulpen/Pulpen_1.png",
    cv2.IMREAD_GRAYSCALE
)

if gambar is None:
    print("Gambar tidak ditemukan. Periksa nama file.")
else:
    # Ambil area kecil di tengah gambar
    y = gambar.shape[0] // 2
    x = gambar.shape[1] // 2

    area = gambar[y-1:y+2, x-1:x+2]

    print("Ukuran gambar:", gambar.shape)
    print("Nilai 3x3 piksel:")
    print(area)