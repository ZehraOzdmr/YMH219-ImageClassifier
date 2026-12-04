
# YMH219-ImageClassifier

## 1. Proje Adı ve Kısa Açıklama

**YMH219-ImageClassifier – ML.NET ile Görüntü Sınıflandırma** (Nesne Tabanlı Programlama YMH 219, Ek Ödev 7)

Bu proje, ML.NET kullanarak kedi ve köpek fotoğraflarını sınıflandıran bir Windows Forms uygulamasıdır. Kullanıcı bir görüntü seçer, görüntü ekranda gösterilir. Uygulama tahmin edilen etiketi (cat / dog), güven yüzdesini ve tüm sınıfların olasılıklarını gösterir. Model uygulamanın içinden eğitilebilir.

- **Veri seti:** Kaggle "Dogs vs. Cats" veri setinin küçük bir örneği (Zenodo, "Cats and Dogs sample", lisans CC BY 4.0): https://zenodo.org/record/5226945
- **Kategori sayısı:** 2 (cat, dog)
- **Eğitim ortamı:** CPU (GPU kullanılmadı), .NET 10, Windows
- **Sonuç:** 955 geçerli görüntü kullanıldı (eğitim 756, test 199). Test doğruluğu %98,5, eğitim süresi yaklaşık 12 saniye.

## 2. Kullanılan Teknolojiler ve NuGet Paketleri

- C#, .NET 10 (`net10.0-windows`), Windows Forms, Visual Studio

| NuGet paketi | Sürüm | Görevi |
|---|---|---|
| Microsoft.ML | 3.0.1 | ML.NET çekirdeği: veri hattı, eğitici, modeli kaydetme ve yükleme |
| Microsoft.ML.ImageAnalytics | 3.0.1 | Görüntü yükleme, boyutlandırma, piksel çıkarma |
| Microsoft.ML.OnnxTransformer | 3.0.1 | ONNX modelini çalıştırma |
| Microsoft.ML.DnnImageFeaturizer.ResNet18 | 0.21.1 | Önceden eğitilmiş ResNet18 ağı |

**Yöntem (transfer öğrenme):** Hazır eğitilmiş ResNet18 ağı her görüntüden özellik çıkarır, bunun üzerine LbfgsMaximumEntropy sınıflandırıcısı kedi/köpek için eğitilir. Hat sırası: MapValueToKey, LoadImages, ResizeImages (224x224), ExtractPixels, DnnFeaturizeImage (ResNet18), LbfgsMaximumEntropy, MapKeyToValue.

## 3. Kurulum ve Çalıştırma Adımları

1. Depoyu indir: GitHub sayfasında **Code → Download ZIP** (ya da `git clone https://github.com/ZehraOzdmr/YMH219-ImageClassifier.git`). ZIP ise klasöre çıkar.
2. Çözüm dosyasını (`.slnx`) Visual Studio ile aç (.NET masaüstü geliştirme iş yükü ve .NET 10 SDK gerekir).
3. İnternet bağlantısıyla NuGet paketleri otomatik geri yüklenir (ilk seferde biraz sürebilir).
4. **Hata Ayıkla → Hata ayıklama olmadan başlat** (`Ctrl+F5`) ile çalıştır.
5. Hazır model (`Models/model.zip`) uygulama açılırken otomatik yüklenir. **Görüntü Seç...** düğmesiyle `SampleImages` klasöründeki örnek resimlerden birini seç.
6. (İsteğe bağlı) Yeniden eğitim: Veri setini indirip çıkar. Resimler ya alt klasör adı etiket olacak şekilde (`cats`, `dogs`) ya da dosya adı etiketle başlayacak şekilde (`cat.1.jpg`, `dog.1.jpg`) olmalıdır. **Model Eğit...** düğmesine bas, resimlerin olduğu klasörü seç (ör. `train`). Eğitim bitince doğruluk gösterilir.

## 4. Ana Özellikler

- Seçilen görüntüyü PictureBox içinde gösterir.
- Tahmin edilen etiketi, güven yüzdesini ve ilerleme çubuğunu gösterir.
- Tüm sınıfların olasılıklarını listeler.
- Uygulama içinden model eğitir: klasör seçilir, veri %80 eğitim ve %20 test olarak ayrılır, doğruluk raporu gösterilir. Eğitim arka planda çalışır, arayüz donmaz.
- Modeli dosyaya kaydeder (`model.zip`), açılışta otomatik yükler, istenirse başka model yüklenebilir.
- Hata yönetimi: model yoksa, geçersiz veya bozuk resim seçilirse, model dosyası bozuksa veya eğitim klasörü yanlışsa anlamlı uyarı verir.
- Bozuk resimleri eğitimden önce eler.

### Sınıflar

| Dosya | Görevi |
|---|---|
| `ImageData.cs` | ML.NET giriş (`ImageData`) ve çıkış (`ImagePrediction`) sınıfları |
| `ResultModels.cs` | `ClassScore`, `ClassificationResult`, `TrainingReport` sonuç sınıfları |
| `ImageClassifierTrainer.cs` | Veri toplama, eğitim, test, doğruluk ölçme, modeli kaydetme |
| `ImageClassifierService.cs` | Modeli yükleme, tahmin yapma, sınıf adlarını okuma |
| `Form1.cs` | Arayüz ve olay işlemleri |

## 5. Ekran Görüntüleri

**Ekran 1 – Kedi resmi tahmini**

<img width="1140" height="752" alt="Ekran görüntüsü 2026-12-04 214323" src="https://github.com/user-attachments/assets/8dc8c13e-593c-4b3a-928a-af0539aa73f0" />


**Ekran 2 – Köpek resmi tahmini**

<img width="1143" height="747" alt="Ekran görüntüsü 2026-12-04 214243" src="https://github.com/user-attachments/assets/d9b1946c-6997-415c-a768-f8391288636d" />

**Ekran 3 - Farklı Dosya Seçildiğinde**

<img width="428" height="222" alt="Ekran görüntüsü 2026-12-04 214435" src="https://github.com/user-attachments/assets/36ff86b5-2588-44b7-aa5e-da2b193c044c" />


## 6. Bilinen Sınırlamalar ve Geliştirme Notları

- Yalnızca 2 sınıfı (cat, dog) tanır. Başka bir nesnenin (ör. araba) resmini de bu iki sınıftan birine atar, çünkü model başka sınıf bilmez.
- Veri seti küçüktür. %98,5 doğruluk 199 resimlik test kümesinde ölçüldü, farklı fotoğraflarda daha düşük çıkabilir.
- Eğitim yalnızca CPU ile yapıldı.
- ML.NET 3.0.1 kullanıldı. Daha yeni sürümde (6.0.0) kullanılan ONNX Runtime geliştirme bilgisayarında çöktüğü için eski ve kararlı sürüme geçildi.
- `model.zip` içinde ResNet18 ağı gömülü olduğu için büyük bir dosyadır. Veri seti boyutu nedeniyle depoya eklenmedi.
- Yalnızca Windows'ta çalışır (Windows Forms).
- Geliştirme fikirleri: daha fazla kategori, bir klasördeki tüm resimleri toplu tahmin etme, sonuçları dosyaya kaydetme, GPU ile eğitim.

**Kaynaklar:** Zenodo "Cats and Dogs sample" (https://zenodo.org/record/5226945), Kaggle "Dogs vs. Cats" (https://www.kaggle.com/c/dogs-vs-cats), ML.NET dokümantasyonu.

## 7. Öğrenci Bilgileri

- **Ad Soyad:** Zehra Özdemir
- **Öğrenci No:** 250541082
- **Ders:** Nesne Tabanlı Programlama (YMH 219) – Ek Ödev 7
- **GitHub:** ZehraOzdmr
