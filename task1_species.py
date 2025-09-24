#task1_species.py
## Species seviyesine ait veri seti hazırlayan yapıdır.
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def veri_seti_hazirla(dosya_yolu):
    veri = pd.read_excel(dosya_yolu)

    # Family yerine Taxon kullan
    veri["Species"] = veri["Taxon"].str.strip()

    # Kullanılmayan sütunları kaldır
    veri = veri.drop(["Taxon", "Taxonomy"], axis=1)

    # Species bazında grupla ve ortalamasını al
    veri_grouped = veri.groupby("Species").mean()

    # Transpose et (kişiler satırda olacak)
    veri_grouped = veri_grouped.transpose()

    # Cinsiyet etiketlerini oluştur
    cinsiyetler = []
    for isim in veri_grouped.index:
        if isim.startswith("Kadin"):
            cinsiyetler.append(0)
        elif isim.startswith("Erkek"):
            cinsiyetler.append(1)
        else:
            raise ValueError(f"Bilinmeyen örnek ismi: {isim}")

    X = veri_grouped.values
    y = np.array(cinsiyetler)

    return X, y

def veriyi_isle(X, y):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return train_test_split(X_scaled, y, test_size=0.2, random_state=42)
