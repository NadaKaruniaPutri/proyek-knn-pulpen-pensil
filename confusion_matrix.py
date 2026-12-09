import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import confusion_matrix

# Data hasil pengujian
y_aktual = [
    "Pulpen", "Pulpen", "Pulpen", "Pulpen", "Pulpen", "Pulpen",
    "Pensil", "Pensil", "Pensil", "Pensil", "Pensil", "Pensil"
]

y_prediksi = [
    "Pulpen", "Pulpen", "Pulpen", "Pulpen", "Pulpen", "Pensil",
    "Pulpen", "Pulpen", "Pensil", "Pensil", "Pensil", "Pensil"
]

# Membuat confusion matrix
labels = ["Pulpen", "Pensil"]
cm = confusion_matrix(y_aktual, y_prediksi, labels=labels)

# Membuat visualisasi
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix Klasifikasi Pulpen dan Pensil")
plt.tight_layout()

# Menyimpan gambar
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()