"""
Praktik sederhana:
Mengenali angka tulisan tangan dengan ANN
(Artificial Neural Network)

Ukuran gambar: 5 x 4 pixel

Instalasi:
pip install scikit-learn matplotlib numpy pillow

Jalankan:
python praktik_sederhana.py
"""

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# ==================================================
# 1. MEMUAT DATASET
# ==================================================

# Dataset berisi 1797 gambar angka 0 sampai 9
# Ukuran asli gambar dataset adalah 8 x 8 pixel
digits = load_digits()

# Mengubah ukuran gambar dari 8 x 8 menjadi 5 x 4 pixel
X_gambar = []

for gambar in digits.images:

    # Mengubah nilai pixel ke format 0-255
    gambar_255 = (gambar / 16.0 * 255).astype(np.uint8)

    # Mengubah ukuran menjadi 4 kolom x 5 baris
    gambar_resize = Image.fromarray(gambar_255).resize(
        (4, 5),
        Image.Resampling.LANCZOS
    )

    # Mengubah kembali ke array dan normalisasi 0-1
    gambar_array = np.array(gambar_resize) / 255.0

    X_gambar.append(gambar_array.flatten())

# X = data gambar setelah resize
# y = label atau jawaban yang benar
X = np.array(X_gambar)
y = digits.target

print("Jumlah gambar:", len(X))
print("Ukuran gambar: 5 x 4 pixel")
print("Jumlah piksel per gambar:", X.shape[1])

# ==================================================
# 2. MEMBAGI DATA LATIH DAN DATA UJI
# ==================================================

X_latih, X_uji, y_latih, y_uji = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nUkuran X_latih :", X_latih.shape)
print("Ukuran X_uji   :", X_uji.shape)
print("Ukuran y_latih :", y_latih.shape)
print("Ukuran y_uji   :", y_uji.shape)

print("Variasi angka:", sorted(set(y_latih)))

# ==================================================
# 3. MEMBUAT DAN MELATIH ANN
# ==================================================

# Arsitektur:
# 20 input neuron (5 x 4 pixel)
# 32 hidden neuron
# 10 output neuron (angka 0-9)

model = MLPClassifier(
    hidden_layer_sizes=(32,),
    activation="relu",
    solver="adam",
    max_iter=500,
    random_state=42
)

print("\nSedang melatih ANN...")
model.fit(X_latih, y_latih)

print("Pelatihan selesai!")

# ==================================================
# 4. MENGUJI AKURASI MODEL
# ==================================================

prediksi_latih = model.predict(X_latih)
prediksi_uji = model.predict(X_uji)

akurasi_latih = accuracy_score(y_latih, prediksi_latih)
akurasi_uji = accuracy_score(y_uji, prediksi_uji)

print("\nHASIL PENGUJIAN")
print("-----------------------------")
print("Akurasi data latih:", round(akurasi_latih, 3))
print("Akurasi data uji  :", round(akurasi_uji, 3))

# ==================================================
# 5. MELIHAT 10 HASIL PREDIKSI
# ==================================================

jumlah_gambar = 10

gambar_uji = X_uji[:jumlah_gambar]
jawaban_asli = y_uji[:jumlah_gambar]

tebakan = model.predict(gambar_uji)

print("\nHASIL TEBAKAN ANN")
print("-----------------------------")

for i in range(jumlah_gambar):

    status = "BENAR" if tebakan[i] == jawaban_asli[i] else "SALAH"

    print(
        f"Gambar {i + 1}: "
        f"Asli = {jawaban_asli[i]} | "
        f"Tebakan = {tebakan[i]} | "
        f"{status}"
    )

# ==================================================
# 6. MENAMPILKAN GAMBAR DAN HASIL PREDIKSI
# ==================================================

fig, axes = plt.subplots(2, 5, figsize=(10, 5))

for ax, gambar, asli, tebak in zip(
    axes.ravel(),
    gambar_uji,
    jawaban_asli,
    tebakan
):

    # Menampilkan gambar dalam ukuran 5 x 4 pixel
    ax.imshow(
        gambar.reshape(5, 4),
        cmap="gray_r",
        interpolation="nearest"
    )

    warna = "green" if asli == tebak else "red"

    ax.set_title(
        f"Asli: {asli} | Tebak: {tebak}",
        fontsize=10,
        color=warna
    )

    ax.axis("off")

plt.suptitle(
    "Pengenalan Angka Tulisan Tangan dengan ANN (5 x 4 Pixel)",
    fontsize=13
)

plt.tight_layout()

# Menyimpan gambar hasil prediksi
plt.savefig("hasil_tebakan.png", dpi=150)

print("\nGambar berhasil disimpan: hasil_tebakan.png")

# Menampilkan gambar
plt.show()