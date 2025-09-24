"""
Bu kod senin istediğin adımları birebir uygular:

Kütüphane yükleme ✔️

Excel dosyası okuma ✔️

Cinsiyet verisinin sayısallaştırılması ✔️

Giriş-çıkış verilerinin ayrılması ✔️

Normalleştirme (StandardScaler) ✔️

Eğitim/Test ayırımı ✔️

Derin öğrenme modeli kurma ✔️

Model derleme ve eğitme ✔️

Model performansını değerlendirme ✔️

Rastgele bir kişi üzerinden tahmin yapma ✔️
"""
import numpy as np
import pandas as pd
import random
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input


def veriyi_yukle_ve_hazirla(dosya_yolu):
    try:
        veri = pd.read_excel(dosya_yolu)

        # "Taxon" ve "Taxonomy" sütunlarını sil, sadece kişi verilerini al
        veri = veri.drop(['Taxon', 'Taxonomy'], axis=1)

        # Veri setini transpoze et (satırlar kişiler olacak)
        veri = veri.transpose()

        # Cinsiyet bilgisi: "Kadin" ile başlayanlar 0, "Erkek" ile başlayanlar 1
        cinsiyetler = []
        for isim in veri.index:
            if isim.startswith("Kadin"):
                cinsiyetler.append(0)
            elif isim.startswith("Erkek"):
                cinsiyetler.append(1)
            else:
                raise ValueError(f"Bilinmeyen kişi ismi: {isim}")

        X = veri.values  # Özellikler
        y = np.array(cinsiyetler)  # Cinsiyet etiketleri

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        ozellikler = veri.columns  # Mikrobiyota isimleri

        return X_scaled, y, ozellikler, scaler, X, veri
    except Exception as e:
        print(f"Hata oluştu: {str(e)}")
        return None, None, None, None, None, None


def mikrobiyota_analizi_derin_ogrenme():
    dosya_yolu = "C:/Users/Dell/Desktop/mikrop/mikrop/gender microbiota.xlsx"
    X_scaled, y, ozellikler, scaler, X_raw, df = veriyi_yukle_ve_hazirla(dosya_yolu)

    if X_scaled is None:
        return

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.5, random_state=42)

    # Derin Öğrenme Modeli
    model = Sequential()
    model.add(Input(shape=(X_train.shape[1],)))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    model.fit(X_train, y_train, epochs=50, batch_size=8, verbose=0)

    # Tahmin
    y_pred_prob = model.predict(X_test)
    y_pred = (y_pred_prob > 0.5).astype(int).reshape(-1)

    print("\n📈 Model Performansı (Derin Öğrenme):")
    print(f"Doğruluk: {accuracy_score(y_test, y_pred):.4f}")
    print("\nSınıflandırma Raporu:")
    print(classification_report(y_test, y_pred))

    # Rastgele kişi tahmini
    print("\n🔍 Rastgele bir kişinin mikrobiyota verisi seçiliyor ve tahmin yapılıyor...\n")

    index = random.randint(0, len(X_raw) - 1)
    secilen_veri = X_raw[index].reshape(1, -1)
    secilen_scaled = scaler.transform(secilen_veri)

    tahmin_prob = model.predict(secilen_scaled)[0][0]
    tahmin = 1 if tahmin_prob > 0.5 else 0
    gercek = y[index]

    print(f"Seçilen Kişi No: {index} ({'Kadin' if gercek == 0 else 'Erkek'})")
    print(f"Mikrobiyota oranları: {dict(zip(ozellikler, X_raw[index]))}")
    print(f"Gerçek Cinsiyet: {'Kadın' if gercek == 0 else 'Erkek'}")
    print(f"Model Tahmini: {'Kadın' if tahmin == 0 else 'Erkek'} ({tahmin_prob:.4f} olasılıkla)")

    if tahmin == gercek:
        print("✅ Tahmin doğru!")
    else:
        print("❌ Tahmin yanlış!")


if __name__ == "__main__":
    mikrobiyota_analizi_derin_ogrenme()
