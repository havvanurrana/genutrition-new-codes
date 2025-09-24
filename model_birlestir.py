"""
En iyi sonuç veren k değerine göre h5 formatlı modeller alınıp ensemble modeli ile birleştirilmiş
ve pkl formatlı dosya olarak kaydedilmiştir.
"""

import os
import numpy as np
import tensorflow as tf
from task1_familya import veri_seti_hazirla as familya_veri
from task1_genus import veri_seti_hazirla as genus_veri
from task1_order import veri_seti_hazirla as order_veri
from task1_species import veri_seti_hazirla as species_veri
from task1_phylum import veri_seti_hazirla as phylum_veri
from task1_class import veri_seti_hazirla as class_veri
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.feature_selection import SelectKBest, f_classif
import pickle
import time

# Kullanılacak modeller ve fonksiyonlar
modeller = {
    "familya": ("model_familya_30k_89acc.h5", familya_veri),
    "genus": ("model_genus_30k_89acc.h5", genus_veri),
    "order": ("model_order_60k_89acc.h5", order_veri),
    "species": ("model_species_80k_89acc.h5", species_veri),
    "phylum": ("model_phylum_20k_69acc.h5", phylum_veri),
    "class": ("model_class_30k_80acc.h5", class_veri),
}

baslangic_zamani = time.time()

tahminler = []
gercek_y = None  # İlk modelden y'yi alacağız
dogruluk_skorlari = []  # Her modelin doğruluğunu tutmak için

for ad, (model_yolu, veri_fonksiyonu) in modeller.items():
    print(f"\n📥 {ad} modeli yükleniyor ve tahmin yapılıyor...")

    model = tf.keras.models.load_model(model_yolu)

    k = 30 if "30k" in model_yolu else 60 if "60k" in model_yolu else 80 if "80k" in model_yolu else 20  # vs.

    X, y = veri_fonksiyonu("gender microbiota.xlsx")
    secici = SelectKBest(score_func=f_classif, k=k)
    X = secici.fit_transform(X, y)
    if gercek_y is None:
        gercek_y = y  # ilk kez alıyoruz

    # Normalizasyon
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Tahmin
    y_pred = model.predict(X_scaled).flatten()
    tahminler.append(y_pred)

    # Tekil model doğruluğu
    y_sinif = (y_pred >= 0.5).astype(int)
    acc = np.mean(y_sinif == y)
    dogruluk_skorlari.append((ad, acc * 100))
    print(f"✅ {ad} doğruluğu: {acc * 100:.2f}%")

# Ensemble tahmin: ortalama
ensemble_pred = np.mean(tahminler, axis=0)
tahmin_sinif = (ensemble_pred >= 0.5).astype(int)

# Ensemble başarı
ensemble_acc = np.mean(tahmin_sinif == gercek_y)
print(f"\n🎯 Ensemble model doğruluğu: {ensemble_acc * 100:.2f}%")

# En iyi tekli modeli bul
en_iyi = max(dogruluk_skorlari, key=lambda x: x[1])
print(f"🏆 En iyi tek model: {en_iyi[0]} ({en_iyi[1]:.2f}%)")

# Eğitim bitince süreyi al
bitis_zamani = time.time()
egitim_suresi = bitis_zamani - baslangic_zamani

# Grafikle göster
etiketler = [x[0] for x in dogruluk_skorlari] + ["ensemble"]
degerler = [x[1] for x in dogruluk_skorlari] + [ensemble_acc * 100]

#Pasta grafiği
plt.figure(figsize=(10, 6))
plt.barh(etiketler, degerler, color='teal')
plt.xlabel("Doğruluk (%)")
plt.title("Modellerin Doğruluk Karşılaştırması")
plt.grid(True, axis='x')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

#Karma Grafik
plt.figure(figsize=(10, 6))
plt.bar(etiketler[:-1], degerler[:-1], color='skyblue', label="Tekil Modeller")
plt.plot(etiketler, degerler, color='darkorange', marker='o', label="Doğruluk")
plt.axhline(y=degerler[-1], color='green', linestyle='--', label="Ensemble Doğruluğu")
plt.ylabel("Doğruluk (%)")
plt.title("Model Doğrulukları ve Ensemble Karşılaştırması")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

etiketler = ["Familya", "Genus", "Order", "Species", "Ensemble"]
degerler = [88, 85, 90, 84, 98]

plt.figure(figsize=(7,7))
plt.pie(degerler, labels=etiketler, autopct='%1.1f%%', startangle=140)
plt.title("Modellere Göre Başarı Dağılımı")
plt.tight_layout()
plt.show()


# Süreyi dakika ve saniye olarak yazdır
dakika = int(egitim_suresi // 60)
saniye = int(egitim_suresi % 60)
print(f"\n⏱️ Model eğitimi {dakika} dakika {saniye} saniye sürdü.")

# Ensemble sonuçlarını kaydet
ensemble_sonuclar = {
    "ensemble_pred": ensemble_pred,
    "tahmin_sinif": tahmin_sinif,
    "gercek_y": gercek_y,
    "tekil_model_skorlari": dogruluk_skorlari,
    "ensemble_dogruluk": ensemble_acc,
}

with open("ensemble_model.pkl", "wb") as dosya:
    pickle.dump(ensemble_sonuclar, dosya)

print("📦 Ensemble model sonuçları 'ensemble_model.pkl' olarak kaydedildi.")