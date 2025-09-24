"""
Veriyi hazırlar,

Modelin temel iskeletini kurar,

İlk eğitimi yapar.


"""
# Gerekli Kütüphanelerin Yüklenmesi
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf  # Yapay sinir ağı için TensorFlow kullanılacak

# 1. Veri Setinin Yüklenmesi ve Hazırlanması
def veri_seti_hazirla(dosya_yolu):
    # Excel dosyasını oku
    veri = pd.read_excel(dosya_yolu)

    # 'Taxon' ve 'Taxonomy' sütunlarını kaldır
    veri = veri.drop(['Taxon', 'Taxonomy'], axis=1)

    # Veriyi transpoze et (kişiler satırlara gelsin)
    veri = veri.transpose()

    # Cinsiyet etiketlerini çıkar
    cinsiyetler = []
    for isim in veri.index:
        if isim.startswith('Kadin'):
            cinsiyetler.append(0)  # Kadın: 0
        elif isim.startswith('Erkek'):
            cinsiyetler.append(1)  # Erkek: 1
        else:
            raise ValueError(f"Bilinmeyen isim: {isim}")

    # Özellikler ve etiketler
    X = veri.values  # Mikrobiyota oranları
    y = np.array(cinsiyetler)  # Cinsiyet bilgisi

    return X, y

# 2. Verinin Normalizasyonu ve Eğitim/Test Ayrımı
def veriyi_isle(X, y):
    # Özellikleri ölçeklendir
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Eğitim ve test verisine böl (örnek: %80 eğitim, %20 test)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    return X_train, X_test, y_train, y_test

# 3. Basit Bir Yapay Sinir Ağı Modeli Oluşturma (İskelet)
def model_olustur(input_shape):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_shape,)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')  # İkili sınıflandırma için
    ])

    # Modeli derle
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    return model

# 4. Ana Fonksiyon (Çalıştırma)
def ana():
    # Dosya yolu (sen kendi dosya yoluna göre ayarlarsın)
    dosya_yolu = "C:/Users/Dell/Desktop/mikrop/mikrop/gender microbiota.xlsx"

    # Veriyi hazırla
    X, y = veri_seti_hazirla(dosya_yolu)

    # Veriyi işle
    X_train, X_test, y_train, y_test = veriyi_isle(X, y)

    # Modeli oluştur
    model = model_olustur(X_train.shape[1])

    # İlk model eğitimi taslağı (ayrıntılı eğitim henüz yapılmıyor)
    model.fit(X_train, y_train, epochs=10, batch_size=8, verbose=1)

    # Modeli test setinde değerlendir
    kayip, dogruluk = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Seti Doğruluk: {dogruluk:.4f}")

if __name__ == "__main__":
    ana()

"""
Çıktı şunları anlatıyor:

Model ne kadar iyi öğrendi?
(Accuracy ile ölçülüyor, yani doğru bildiği oran.)
Model yanlışlardan ne kadar kayıp yaşadı?
(Loss ile ölçülüyor, loss küçük olursa iyi.)

Alan	Anlamı
Epoch 1/10	10 kere çalışacak model, şu anda 1. kere çalışıyor.
5/5	5 batch (küçük veri parçası) tamamlandı.
1s	Bu epoch'un çalışması 1 saniye sürdü.
5ms/step	Her bir batch'i işlerken 5 milisaniye harcadı.
accuracy: 0.4542	Eğitim seti doğruluğu %45.42
loss: 0.8240	Eğitim kaybı (loss) değeri 0.8240
rastgele eğitildiği için doğruluk oranı her seferinde farklı çıkabilir
"""
