# 👁️ Diyabetik Retinopati Sınıflandırma (CNN ile PyTorch)

Bu proje, **Evrişimsel Sinir Ağları (CNN)** kullanarak retina görüntülerinden diyabetik retinopati seviyelerini sınıflandırmayı amaçlayan bir **eğitim materyalidir**.

📦 **Veri Seti Kaynağı:** [Kaggle - Diabetic Retinopathy](https://www.kaggle.com/datasets/shajinrp/diabetic-retinopathy)

## 📚 Proje Yapısı

```
CNN-Ornek/
├── Dataset/                    # Retina görüntüleri
│   ├── No_DR/                 # Diyabetik retinopati yok
│   ├── Mild/                  # Hafif DR
│   ├── Moderate/              # Orta DR
│   ├── Severe/                # Şiddetli DR
│   └── Proliferate_DR/        # Proliferatif DR
├── images/                    # README için EDA görselleri
├── cnn_diabetic_retinopathy.ipynb  # Ana eğitim notebook
├── README.md                  # Bu dosya
├── LICENSE                    # MIT Lisansı
└── .gitignore                 # Git için hariç tutulan dosyalar
```

---

## 📊 Keşifsel Veri Analizi (EDA)

### Sınıf Dağılımı

Veri setimiz **dengesiz** bir dağılıma sahip. En az örnek Moderate (395), en çok örnek Proliferate_DR (1089) sınıfında.

![Sınıf Dağılımı](images/sinif_dagilimi.png)

### Örnek Görüntüler

Her sınıftan örnek retina fundus görüntüleri:

![Örnek Görüntüler](images/ornek_goruntuler.png)

---

## 🎯 Sınıflar ve Görüntü Sayıları

| Sınıf | Açıklama | Görüntü Sayısı |
|-------|----------|----------------|
| No_DR | Diyabetik Retinopati Yok | 968 |
| Mild | Hafif NPDR (Non-Proliferative DR) | 527 |
| Moderate | Orta NPDR | 395 |
| Severe | Şiddetli NPDR | 575 |
| Proliferate_DR | Proliferatif DR (en ileri seviye) | 1089 |

**Toplam:** 3,554 görüntü

---

## 📖 Kavramların Açıklamaları

### 1. Neden CNN (Evrişimsel Sinir Ağı)?

**CNN**, görüntü işleme için özel tasarlanmış bir derin öğrenme mimarisidir:

- **Özellik Çıkarımı**: CNN, görüntüdeki kenarlar, dokular ve şekiller gibi özellikleri otomatik öğrenir
- **Yerel Bağıntı**: Her nöron sadece görüntünün küçük bir bölgesine bakar (receptive field)
- **Parametre Paylaşımı**: Aynı filtreler tüm görüntüde kullanılır → daha az parametre

### 2. Neden PyTorch?

- **Dinamik Hesaplama Grafı**: Debug ve deneme yapmak kolay
- **Pythonic**: Python'a yakın sözdizimi
- **Araştırma için Popüler**: Akademik çalışmalarda yaygın kullanılır
- **GPU Desteği**: CUDA ile hızlı eğitim

### 3. Neden ImageNet Normalizasyonu?

```python
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
```

**Neden bu değerler?**

- ImageNet veri setinden hesaplanmış ortalama ve standart sapma
- Transfer learning yaparken tutarlılık sağlar
- Modelin daha hızlı yakınsamasına yardımcı olur

### 4. Neden Veri Artırma (Data Augmentation)?

```python
transforms.RandomHorizontalFlip(p=0.5)    # Yatay çevirme
transforms.RandomVerticalFlip(p=0.5)      # Dikey çevirme
transforms.RandomRotation(degrees=20)     # Döndürme
transforms.ColorJitter(brightness=0.2)    # Parlaklık değişimi
```

**Faydaları:**

- Veri setini "yapay olarak" büyütür
- Overfitting'i azaltır
- Modelin genelleme yeteneğini artırır

### 5. Neden WeightedRandomSampler?

Veri setimiz **dengesiz** (Moderate: 395, Proliferate_DR: 1089).

```python
class_weights = 1.0 / class_sample_counts  # Az olan sınıfa daha yüksek ağırlık
sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
```

**Ne işe yarar?**

- Her batch'te tüm sınıflardan dengeli örnek alınır
- Az sayıda görüntüye sahip sınıflar daha sık örneklenir
- Model tüm sınıfları eşit öğrenir

### 6. Neden Weighted CrossEntropyLoss?

```python
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
```

**Ne işe yarar?**

- Az temsil edilen sınıflardaki hatalar daha ağır cezalandırılır
- Model dengesiz veri setinde adil öğrenir

### 7. Model Mimarisi Neden Böyle?

```
Input (224x224x3)
    ↓
[Conv Block 1: 32 filtre] → 112x112x32
    ↓
[Conv Block 2: 64 filtre] → 56x56x64
    ↓
[Conv Block 3: 128 filtre] → 28x28x128
    ↓
[Conv Block 4: 256 filtre] → 14x14x256
    ↓
[Flatten] → 50,176 nöron
    ↓
[FC 512] → [FC 256] → [FC 5 (çıkış)]
```

**Her blokta:**

- **Conv2d**: Özellik çıkarımı
- **BatchNorm**: Eğitimi stabilize eder, daha hızlı yakınsama
- **ReLU**: Non-linearity ekler
- **MaxPool**: Boyut küçültme, en önemli özellikleri tutar
- **Dropout**: Overfitting'i önler

### 8. Neden Adam Optimizer?

```python
optimizer = optim.Adam(model.parameters(), lr=0.001)
```

**Avantajları:**

- Momentum + RMSProp kombinasyonu
- Learning rate'i adaptif ayarlar
- Çoğu problem için iyi varsayılan seçim

### 9. Neden ReduceLROnPlateau Scheduler?

```python
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3
)
```

**Ne yapar?**

- Validation loss iyileşmezse learning rate'i yarıya düşürür
- `patience=3`: 3 epoch boyunca iyileşme olmazsa tetiklenir
- Modelin daha ince ayar yapmasını sağlar

### 10. Neden Early Stopping?

```python
if patience_counter >= 5:
    print("Early stopping!")
    break
```

**Faydaları:**

- Overfitting'i önler
- Gereksiz eğitim süresinden tasarruf
- En iyi model kaydedilir

---

## 🔍 Değerlendirme Metrikleri

### Confusion Matrix

Her sınıf için doğru/yanlış tahminleri gösterir.

### Classification Report

- **Precision**: Tahmin edilen pozitiflerin ne kadarı gerçekten pozitif?
- **Recall**: Gerçek pozitiflerin ne kadarı doğru tahmin edildi?
- **F1-Score**: Precision ve Recall'un harmonik ortalaması

---

## 🛠️ Kurulum

```bash
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn pillow
```

## 🚀 Kullanım

1. Repoyu klonlayın (Dataset dahil)
2. `cnn_diabetic_retinopathy.ipynb` notebook'unu açın
3. Hücreleri sırasıyla çalıştırın

## 📄 Lisans

MIT License - Eğitim amaçlı kullanım serbesttir.
