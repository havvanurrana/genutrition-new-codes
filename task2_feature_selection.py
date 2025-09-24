# task2_feature_selection.py

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import matplotlib.pyplot as plt
from collections import Counter
##from task1_familya import veri_seti_hazirla
#from task1_order import veri_seti_hazirla
#from task1_species import veri_seti_hazirla
#from task1_genus import veri_seti_hazirla
#from task1_phylum import veri_seti_hazirla
from task1_class import veri_seti_hazirla
# Veriyi yükle
X, y = veri_seti_hazirla("gender microbiota.xlsx")

# Test edilecek k değerleri her taxonomik düzey için güncellenerek kullanılmıştır.
k_degerleri = [10, 20, 30]

# Sonuçları tut
sonuclar = []

for k in k_degerleri:
    print(f"\n--- k={k} özelliği ile model eğitiliyor ---")

    # Özellik seçimi
    secici = SelectKBest(score_func=f_classif, k=k)
    X_selected = secici.fit_transform(X, y)

    # Normalizasyon ve split
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_selected)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Model
    model = Sequential([
        Dense(32, activation='relu', input_shape=(X_train.shape[1],)),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # Eğitim
    history = model.fit(X_train, y_train, epochs=50, batch_size=8,
                        validation_data=(X_test, y_test), verbose=0)

    # Değerlendirme
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"k={k} için test doğruluğu: {acc * 100:.2f}%")

    sonuclar.append((k, acc * 100))
    #Her taksonomik düzey için uygun şekilde değiştirilip kullanılmıştır.
    if round(acc * 100, 2) >= 80.0:
        model_path = f"model_class_{k}k_{int(acc * 100)}acc.h5"
        model.save(model_path)
        print(f"✅ Model kaydedildi: {model_path}")

        # ✅ Grafik: sadece doğruluk yüksekse göster
        plt.figure(figsize=(8, 5))
        plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu')
        plt.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
        plt.title(f"k={k} | Doğruluk: {acc * 100:.2f}%")
        plt.xlabel("Epoch")
        plt.ylabel("Doğruluk")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

# Özet
print("\n🔎 K değerlerine göre test doğrulukları:")
for k, acc in sonuclar:
    print(f"k={k}: {acc:.2f}%")

# Grafik
k_listesi = [k for k, _ in sonuclar]
acc_listesi = [acc for _, acc in sonuclar]



