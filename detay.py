"""
Şimdi Tek Tek Ne Yaptık?

Bölüm	Açıklama
SEED Ayarı	Her çalışmada aynı sonuçları almak için random, numpy, tensorflow seed ayarladık.
CNN Modeli	Mikrobiyota oranları gibi özellikleri taramak için 1D Convolutional Neural Network kullandık.
BatchNormalization	Eğitim sırasında verilerin dengeli kalması için uyguladık.
Dropout	Rastgele nöronları kapatarak overfitting'i önledik.
EarlyStopping	Eğitim sırasında validation loss iyileşmezse erken durduk, zaman kazandık.
Eğitim-Validation Split	Eğitim verisinin %20'sini validation için ayırdık.
Eğitim Grafikleri	Hem doğruluk (accuracy) hem kayıp (loss) grafikleri çizdik, model davranışını görselleştirdik.
Rastgele Tahmin	Eğitim sonrası rastgele bir kişiyi alıp gerçek cinsiyet ile model tahminini kıyasladık.
"""
import numpy as np
import pandas as pd
import random
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout, BatchNormalization, Conv1D, GlobalAveragePooling1D
from tensorflow.keras.callbacks import EarlyStopping

# 📌 1. SEED AYARLAMAK (Her çalıştırmada aynı sonuçları almak için)
np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

def veriyi_yukle_ve_hazirla(dosya_yolu):
    try:
        veri = pd.read_excel(dosya_yolu)

        veri = veri.drop(['Taxon', 'Taxonomy'], axis=1)
        veri = veri.transpose()

        cinsiyetler = []
        for isim in veri.index:
            if isim.startswith("Kadin"):
                cinsiyetler.append(0)
            elif isim.startswith("Erkek"):
                cinsiyetler.append(1)
            else:
                raise ValueError(f"Bilinmeyen kişi ismi: {isim}")

        X = veri.values
        y = np.array(cinsiyetler)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        ozellikler = veri.columns

        return X_scaled, y, ozellikler, scaler, X, veri
    except Exception as e:
        print(f"Hata oluştu: {str(e)}")
        return None, None, None, None, None, None

def mikrobiyota_analizi_derin_ogrenme():
    dosya_yolu = "C:/Users/Dell/Desktop/mikrop/mikrop/gender microbiota.xlsx"
    X_scaled, y, ozellikler, scaler, X_raw, df = veriyi_yukle_ve_hazirla(dosya_yolu)

    if X_scaled is None:
        return

    # 📌 2. Veri Setini Eğitim-Test olarak Bölme (Validation split de ayrıca yapılacak)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # 📌 3. CNN için Veri Biçimi Değişikliği
    X_train_cnn = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test_cnn = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    # 📌 4. MODELİ KURMA (CNN + Dense katmanlar)
    model = Sequential()
    model.add(Input(shape=(X_train_cnn.shape[1], 1)))
    model.add(Conv1D(32, 3, activation='relu'))  # CNN katmanı: 3 uzunlukta kernel ile tarama
    model.add(BatchNormalization())              # Ağırlıkları normalize eder
    model.add(Dropout(0.3))                       # %30 rastgele nöron kapatma
    model.add(GlobalAveragePooling1D())           # CNN çıktısını sıkıştırır (ortalama alır)
    model.add(Dense(64, activation='relu'))       # Tam bağlı katman
    model.add(Dropout(0.3))
    model.add(Dense(1, activation='sigmoid'))     # Çıkış (binary classification için)

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # 📌 5. EarlyStopping Ayarı (Boşa eğitim yapmasın)
    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    # 📌 6. MODELİ EĞİTME
    history = model.fit(
        X_train_cnn, y_train,
        validation_split=0.2,  # Eğitim verisinin %20'si validation
        epochs=100,
        batch_size=8,
        callbacks=[early_stopping],
        verbose=1
    )

    # 📌 7. MODELİ TEST SETİNDE DEĞERLENDİRME
    y_pred_prob = model.predict(X_test_cnn)
    y_pred = (y_pred_prob > 0.5).astype(int).reshape(-1)

    print("\n📈 Model Performansı (CNN ile Derin Öğrenme):")
    print(f"Doğruluk: {accuracy_score(y_test, y_pred):.4f}")
    print("\nSınıflandırma Raporu:")
    print(classification_report(y_test, y_pred,zero_division=0))

    # 📌 8. EĞİTİM GRAFİKLERİNİ ÇİZME
    plt.figure(figsize=(12, 5))

    # Eğitim ve Doğrulama Doğruluğu
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu')
    plt.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
    plt.xlabel('Epoch')
    plt.ylabel('Doğruluk')
    plt.title('Eğitim vs Doğrulama Doğruluğu')
    plt.legend()

    # Eğitim ve Doğrulama Kayıpları (Loss)
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Eğitim Kaybı')
    plt.plot(history.history['val_loss'], label='Doğrulama Kaybı')
    plt.xlabel('Epoch')
    plt.ylabel('Kayıp (Loss)')
    plt.title('Eğitim vs Doğrulama Kayıpları')
    plt.legend()

    plt.tight_layout()
    plt.show()

    # 📌 9. RASTGELE BİR KİŞİ İÇİN TAHMİN
    print("\n🔍 Rastgele bir kişinin mikrobiyota verisi seçiliyor ve tahmin yapılıyor...\n")
    index = random.randint(0, len(X_raw) - 1)
    secilen_veri = X_raw[index].reshape(1, -1)
    secilen_scaled = scaler.transform(secilen_veri)
    secilen_scaled = secilen_scaled.reshape((secilen_scaled.shape[0], secilen_scaled.shape[1], 1))

    tahmin_prob = model.predict(secilen_scaled)[0][0]
    tahmin = 1 if tahmin_prob > 0.5 else 0
    gercek = y[index]

    print(f"Seçilen Kişi No: {index} ({'Kadin' if gercek == 0 else 'Erkek'})")
    print(f"Gerçek Cinsiyet: {'Kadın' if gercek == 0 else 'Erkek'}")
    print(f"Model Tahmini: {'Kadın' if tahmin == 0 else 'Erkek'} ({tahmin_prob:.4f} olasılıkla)")

    if tahmin == gercek:
        print("✅ Tahmin doğru!")
    else:
        print("❌ Tahmin yanlış!")


if __name__ == "__main__":
    mikrobiyota_analizi_derin_ogrenme()
