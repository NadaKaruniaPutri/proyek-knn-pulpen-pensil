
import cv2

gambar = cv2.imread(
    "hasil_preprocessing/Pulpen/Pulpen_1.png",
    cv2.IMREAD_GRAYSCALE
)

y = gambar.shape[0] // 2
x = gambar.shape[1] // 2

area = gambar[y-1:y+2, x-1:x+2]

print("Matriks piksel 3x3:")
print(area)
