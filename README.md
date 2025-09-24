# 👩 Genutrition: Mikrobiyota Tabanlı Cinsiyet Tahmini

Bu proje, mikrobiyota verilerini kullanarak 
bir bireyin cinsiyetini tahmin etmeyi amaçlamaktadır. 
Farklı taksonomik seviyelerde (phylum, class, order, family, genus, species)
özellik seçimi yapılmış ve yapay sinir ağı (ANN) modelleri eğitilmiştir. 
En başarılı modeller daha sonra **ensemble (birleştirme)** yöntemiyle bir araya getirilmiştir.

---

##  Proje Yapısı
 ```

├── gender microbiota.xlsx # Ana veri dosyası
├── task1_familya.py # Familya seviyesinde veri işleme
├── task1_genus.py # Genus seviyesinde veri işleme
├── task1_order.py # Order seviyesinde veri işleme
├── task1_species.py # Species seviyesinde veri işleme
├── task1_phylum.py # Phylum seviyesinde veri işleme
├── task1_class.py # Class seviyesinde veri işleme
├── task2_feature_selection.py # Seçilen k özellikleriyle ANN modeli eğitimi
├── model_birlestir.py # En iyi modellerin birleştirilmesi (ensemble)
├── ensemble_model.pkl # Ensemble sonucu .pkl formatında çıktı.
├── detay.py  # Veri CNN modeli ile eğitildi.
├── mikrop.py  # Veri işlendi.
├── task1.py  # Modelin iskeletini kurar ve ilk eğitime başlar.
├── README.md # Bu dosya
```

##  Kullanılan Yöntemler

- **Özellik Seçimi**: `SelectKBest` + `f_classif`
- **Veri Ön İşleme**: `StandardScaler`
- **Model**: `TensorFlow Keras` ile yapay sinir ağı (ANN)
- **Birleştirme (Ensemble)**: Farklı modellerin tahminlerinin ortalaması
- **Model Kaydetme**: `.h5` (Keras modelleri), `.pkl` (ensemble çıktısı)



##  Kurulum

```

Gerekenler:

pandas

numpy

matplotlib

scikit-learn

tensorflow

Nasıl Çalıştırılır?

1. Veri hazırlığı (taksonomiye göre)
bash
Kopyala
Düzenle
python task1_familya.py
python task1_genus.py

2. Model eğitimi (feature selection + ANN)
python task2_feature_selection.py

3. Modelleri birleştirme

python model_birlestir.py
```

## Ensemble Başarısı
Tüm modellerin tahminleri birleştirilerek elde edilen doğruluk:

- **Ensemble model doğruluğu:** 98.00%
Bu skor .pkl dosyasına kaydedilir ve tekrar kullanılabilir.

### **Kaydedilen Dosyalar**:
- *model_xxx.h5* :En iyi performans gösteren ANN modelleri (her taksonomik seviye için ayrı)
- *ensemble_model.pkl*: Bütünleşik modelin (ensemble) tahmin çıktıları

## Notlar
- *Taksonomi sıralaması*: Phylum > Class > Order > Family > Genus > Species

- *Her seviyeye göre ayrı model eğitildi ve ardından en başarılısı seçildi.*

- *K değeri (özellik sayısı) modelden modele farklı olabilir. Bu, birleşik modelde sorun oluşturmaz.*

## Hazırlayan :
### GeneSoft Takımı 

