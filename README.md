# Kalp Hastalığı Risk Faktörleri Analizi 🫀

**Büyük Veri Analizi – Final Projesi**
Heart Disease Risk Factors and Patient Health Survey Dataset

Bu projede `Heart_Dataset_Cleaned.csv` veri seti kullanılarak bireylerin demografik, yaşam tarzı ve klinik özellikleri ile kalp hastalığı arasındaki ilişki incelenmiş; ardından kalp hastalığını tahmin eden makine öğrenmesi modelleri kurulmuştur.

## 📁 Dosyalar

| Dosya | Açıklama |
|-------|----------|
| `Kalp_Hastaligi_Analizi.ipynb` | Tüm analiz kodu (Google Colab, çıktılarıyla birlikte) |
| `kalp_hastaligi_analizi.py` | Aynı kodun `.py` sürümü |
| `Analiz_Raporu.docx` | Detaylı analiz raporu (grafikler ve tablolar dahil) |
| `Sonuc_Ozeti.docx` | 1 sayfalık kısa sonuç özeti |
| `Heart_Dataset_Cleaned.csv` | Kullanılan veri seti |
| `figurler/` | Raporda kullanılan grafikler |

## 🔧 Kullanılan Kütüphaneler
`pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`

## 🧪 Yöntem
1. **Veri tanıma** – boyut, değişken tipleri, eksik/tekrar kontrolü
2. **Tanımlayıcı istatistikler** – sayısal özetler, frekans tabloları
3. **Görselleştirme** – 10+ grafik (dağılımlar, çapraz tablolar, korelasyon)
4. **Risk faktörü analizi** – her faktör için ki-kare testi, BMI için t-testi
5. **Modelleme** – Lojistik Regresyon, Karar Ağacı, Random Forest, KNN (%80/%20 ayrım)
6. **Değerlendirme** – Accuracy, Precision, Recall, F1, ROC-AUC, karışıklık matrisi

## 📊 Öne Çıkan Bulgular
- Kalp hastalığıyla **anlamlı ve beklenen yönde** ilişkili faktörler: **yaş, kan basıncı, diyabet, fiziksel aktivite**.
- 50 yaş üstünde kalp hastalığı oranı **%51**, 35 yaş altında **%12**.
- Sigara, aile öyküsü ve BMI bu veri setinde anlamlı ilişki göstermedi (veri küçük ve beyana dayalı).
- Modeller arasında **Random Forest** en yüksek AUC'ye, **KNN** en yüksek F1'e sahip.

## ▶️ Çalıştırma
Notebook'u Google Colab'da açıp `Heart_Dataset_Cleaned.csv` dosyasını yükledikten sonra hücreleri sırayla çalıştırmanız yeterlidir.
