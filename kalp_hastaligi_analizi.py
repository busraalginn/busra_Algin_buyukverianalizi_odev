# -*- coding: utf-8 -*-
# Kalp Hastaligi Risk Faktorleri Analizi - Buyuk Veri Final Projesi
# Notebook ile ayni kod (Google Colab).

# # Kalp Hastalığı Risk Faktörleri Analizi 🫀
#
# **Büyük Veri Analizi – Final Projesi**
#
# Bu notebook'ta `Heart_Dataset_Cleaned.csv` veri setini kullanarak:
# - veriyi tanıyacak,
# - tanımlayıcı istatistikler ve görselleştirmeler üretecek,
# - risk faktörlerini istatistiksel olarak inceleyecek,
# - ve kalp hastalığını tahmin eden makine öğrenmesi modelleri kuracağız.
#
# > Ortam: Google Colab · Python 3 · pandas, matplotlib, seaborn, scikit-learn

# ## 1. Kütüphaneler ve Veri Setinin Yüklenmesi

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, ttest_ind

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 110

# Colab'da dosyayı yükledikten sonra okuyoruz
df = pd.read_csv("Heart_Dataset_Cleaned.csv")
df.columns = [c.strip() for c in df.columns]   # baş/son boşlukları temizle
df.head()

# ## 2. Veri Setini Tanıma
# Kaç satır/sütun var, değişken tipleri, eksik ve tekrar eden kayıtlar?

print("Satır ve sütun sayısı:", df.shape)
print("\nDeğişken tipleri:")
print(df.dtypes)

print("Toplam eksik değer:", df.isna().sum().sum())
print("Tekrar eden kayıt sayısı:", df.duplicated().sum())

# Sayısal ve kategorik değişkenleri ayıralım
num_cols = ["Height (cm)", "Weight", "BMI"]
target = "Heart patient"
cat_cols = [c for c in df.columns if c not in num_cols + [target]]
print("Sayısal:", num_cols)
print("Kategorik değişken sayısı:", len(cat_cols))
print("Hedef değişken:", target)

# **Yorum:** Veri seti 327 satır ve 21 sütundan oluşuyor. Hiç eksik veya tekrar eden kayıt yok
# (dosya zaten "Cleaned"). Age, Blood Pressure, Diabetes gibi değişkenler sayısal değil, kategorik
# aralıklar şeklinde verilmiş; bu yüzden onları kategorik kabul ediyoruz.

# ## 3. Tanımlayıcı İstatistikler

# Sayısal değişkenlerin özeti
df[num_cols].describe().round(2)

# Hedef değişkenin dağılımı
print(df[target].value_counts())
print()
print((df[target].value_counts(normalize=True)*100).round(1))

n_hasta = (df[target]=="Yes").sum()
print(f"Kalp hastası birey sayısı: {n_hasta}")
print(f"Kalp hastası oranı: %{n_hasta/len(df)*100:.1f}")
print("\nCinsiyet dağılımı:")
print(df["Gender"].value_counts())
print("\nEn yaygın yaş grubu:", df["Age"].value_counts().idxmax())
print("En yaygın kan basıncı:", df["Blood Pressure"].value_counts().idxmax())

# Birkaç kategorik değişken için frekans tablosu
for c in ["Age", "Blood Pressure", "Diabetes"]:
    print("==>", c)
    print(df[c].value_counts())
    print()

# ## 4. Görselleştirmeler
# En az 6 grafik üretiyoruz. Tüm grafiklerde başlık ve eksen isimleri var.

# ### 4.1 Kalp hastası dağılımı

vc = df[target].value_counts()
plt.figure(figsize=(5.5,4))
plt.bar(["Hayır","Evet"], [vc["No"], vc["Yes"]], color=["#4C9BE0","#E06C5E"], width=0.6)
for i,v in enumerate([vc["No"], vc["Yes"]]):
    plt.text(i, v+3, f"{v} (%{v/len(df)*100:.1f})", ha="center", fontweight="bold")
plt.title("Kalp Hastası Dağılımı"); plt.ylabel("Kişi sayısı"); plt.ylim(0, vc.max()*1.15)
plt.tight_layout(); plt.show()

# ### 4.2 Yaş grubuna göre kalp hastalığı

def yigili_oran(col, order=None, title=""):
    ct = pd.crosstab(df[col], df[target])
    if order: ct = ct.reindex(order)
    ctp = ct.div(ct.sum(axis=1), axis=0)*100
    ax = ctp[["No","Yes"]].plot(kind="bar", stacked=True, figsize=(7,4.2),
                                color=["#4C9BE0","#E06C5E"], edgecolor="white")
    plt.title(title); plt.ylabel("Yüzde (%)"); plt.xlabel(col)
    plt.legend(["Hayır","Evet"], title="Kalp hastası", loc="lower right")
    plt.xticks(rotation=15)
    plt.tight_layout(); plt.show()

yigili_oran("Age", ["< 35","35–50","> 50"], "Yaş Grubuna Göre Kalp Hastalığı")

# ### 4.3 Cinsiyete göre kalp hastalığı

yigili_oran("Gender", ["Female","Male"], "Cinsiyete Göre Kalp Hastalığı")

# ### 4.4 BMI dağılımı (histogram + boxplot)

fig, ax = plt.subplots(1,2, figsize=(10,4))
ax[0].hist(df["BMI"], bins=20, color="#6FB07F", edgecolor="white")
ax[0].axvline(df["BMI"].mean(), color="k", ls="--", label=f"Ort={df['BMI'].mean():.1f}")
ax[0].set_title("BMI Dağılımı"); ax[0].set_xlabel("BMI"); ax[0].set_ylabel("Frekans"); ax[0].legend()
sns.boxplot(data=df, x=target, y="BMI", order=["No","Yes"],
            palette={"No":"#4C9BE0","Yes":"#E06C5E"}, ax=ax[1])
ax[1].set_title("Gruplara Göre BMI"); ax[1].set_xticklabels(["Hayır","Evet"]); ax[1].set_xlabel("")
plt.tight_layout(); plt.show()

# ### 4.5 Kan basıncı ve kalp hastalığı

yigili_oran("Blood Pressure", ["Hypotension","Normal","Pre-hypertension","Hypertension"], "Kan Basıncına Göre Kalp Hastalığı")

# ### 4.6 Fiziksel aktivite ve kalp hastalığı

yigili_oran("Physical activity", ["Rarely / Never","Less than 2 days per week","2–4 days per week","5 or more days per week"], "Fiziksel Aktiviteye Göre Kalp Hastalığı")

# ### 4.7 Korelasyon matrisi

corr_df = df[num_cols].copy()
corr_df["Kalp hastası"] = (df[target]=="Yes").astype(int)
corr_df["Yaş (>50)"]   = (df["Age"]=="> 50").astype(int)
corr_df["Hipertansiyon"]= (df["Blood Pressure"]=="Hypertension").astype(int)
corr_df["Diyabet"]     = (df["Diabetes"]=="Diabetes").astype(int)
plt.figure(figsize=(7,5.5))
sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True)
plt.title("Korelasyon Matrisi"); plt.tight_layout(); plt.show()

# **Yorum:** Yaş arttıkça ve kan basıncı yükseldikçe kalp hastalığı oranı belirgin biçimde
# artıyor. Korelasyon matrisinde de hedef değişken en çok hipertansiyon (0.32) ve ileri yaş (0.31)
# ile ilişkili. BMI ile ilişki neredeyse yok (0.03).

# ## 5. Risk Faktörü Analizi (Ki-kare ve t-testi)
# Her faktörün hedefle ilişkisini istatistiksel olarak test ediyoruz.

risk_factors = ["Age","Gender","Blood Pressure","Diabetes","Physical activity",
                "Smoke or Tobacco","Family Heart problems History","Feel stressed",
                "Food habits","Sleep at night","Depression","Alcohol","Medicines"]
sonuc = []
for c in risk_factors:
    ct = pd.crosstab(df[c], df[target])
    chi2, p, dof, _ = chi2_contingency(ct)
    sonuc.append([c, round(chi2,2), round(p,4), "Evet" if p<0.05 else "Hayır"])
risk_tablo = pd.DataFrame(sonuc, columns=["Faktör","Ki-kare","p değeri","Anlamlı (p<0.05)"])
risk_tablo.sort_values("Ki-kare", ascending=False, ignore_index=True)

# BMI için t-testi (sayısal değişken)
g_yes = df.loc[df[target]=="Yes","BMI"]
g_no  = df.loc[df[target]=="No","BMI"]
t, p = ttest_ind(g_yes, g_no, equal_var=False)
print(f"BMI ortalaması  -> Hasta: {g_yes.mean():.2f} | Sağlıklı: {g_no.mean():.2f}")
print(f"t = {t:.2f}, p = {p:.3f}  ->", "anlamlı" if p<0.05 else "anlamlı DEĞİL")

# **Yorum:** Yaş, kan basıncı, diyabet ve fiziksel aktivite hedefle anlamlı şekilde ilişkili
# (p < 0.05) ve hepsi beklenen yönde. İlaç kullanımı da çok anlamlı, ama bu ters nedensellik
# (kişi hasta olduğu için ilaç kullanıyor). Sigara, aile öyküsü ve BMI ise beklenenin aksine
# **anlamlı çıkmadı** — bu, veri setinin küçük ve beyana dayalı olmasıyla ilgili olabilir.

# ## 6. Makine Öğrenmesi Modelleri
# Kategorikleri sayısallaştırıp 4 model eğitiyoruz: Lojistik Regresyon, Karar Ağacı, Random Forest, KNN.

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, roc_curve)

# Hedefi 0/1'e, kategorikleri one-hot encoding'e çevir
y = (df[target]=="Yes").astype(int)
X = pd.concat([pd.get_dummies(df[cat_cols], drop_first=True), df[num_cols]], axis=1)
print("Özellik sayısı (encoding sonrası):", X.shape[1])

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20,
                                          random_state=42, stratify=y)
print("Eğitim:", X_tr.shape[0], "| Test:", X_te.shape[0])

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_te_s = scaler.transform(X_te)

models = {
    "Lojistik Regresyon": (LogisticRegression(max_iter=2000, random_state=42), True),
    "Karar Ağacı":        (DecisionTreeClassifier(max_depth=5, random_state=42), False),
    "Random Forest":      (RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42), False),
    "KNN":                (KNeighborsClassifier(n_neighbors=15), True),
}
satir = []
roc_store = {}
cm_store = {}
for ad, (mdl, scaled) in models.items():
    Xtr, Xte = (X_tr_s, X_te_s) if scaled else (X_tr, X_te)
    mdl.fit(Xtr, y_tr)
    pred  = mdl.predict(Xte)
    proba = mdl.predict_proba(Xte)[:,1]
    satir.append([ad,
                  round(accuracy_score(y_te, pred),3),
                  round(precision_score(y_te, pred),3),
                  round(recall_score(y_te, pred),3),
                  round(f1_score(y_te, pred),3),
                  round(roc_auc_score(y_te, proba),3)])
    roc_store[ad] = roc_curve(y_te, proba) + (roc_auc_score(y_te, proba),)
    cm_store[ad]  = confusion_matrix(y_te, pred)

skor = pd.DataFrame(satir, columns=["Model","Accuracy","Precision","Recall","F1","ROC-AUC"])
skor

# ### 6.1 Karışıklık matrisi (en iyi F1'e sahip model)

en_iyi = skor.sort_values("F1", ascending=False).iloc[0]["Model"]
cm = cm_store[en_iyi]
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Tahmin Hayır","Tahmin Evet"],
            yticklabels=["Gerçek Hayır","Gerçek Evet"])
plt.title(f"Karışıklık Matrisi - {en_iyi}"); plt.tight_layout(); plt.show()

# ### 6.2 ROC eğrileri

plt.figure(figsize=(6.2,5))
for ad,(fpr,tpr,thr,auc) in roc_store.items():
    plt.plot(fpr, tpr, lw=2, label=f"{ad} (AUC={auc:.3f})")
plt.plot([0,1],[0,1],"--",color="grey")
plt.title("ROC Eğrileri"); plt.xlabel("Yanlış Pozitif Oranı"); plt.ylabel("Doğru Pozitif Oranı")
plt.legend(loc="lower right"); plt.tight_layout(); plt.show()

# ### 6.3 Değişken önemi (Random Forest)

rf = models["Random Forest"][0]
onem = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(12)
plt.figure(figsize=(8,5))
onem[::-1].plot(kind="barh", color="#5E8FB0", edgecolor="white")
plt.title("Random Forest - En Önemli 12 Değişken"); plt.xlabel("Önem skoru")
plt.tight_layout(); plt.show()

# ## 7. Sonuç ve Yorum
#
# - Kalp hastalığıyla en güçlü ilişkili faktörler **yaş, kan basıncı, diyabet ve fiziksel aktivite**.
#   Hepsi tıbbi literatürle uyumlu yönde.
# - **Accuracy tek başına yeterli değil**: sınıflar dengesiz (%67 sağlıklı), bu yüzden recall ve F1'e bakıyoruz.
# - **Recall önemli** çünkü asıl maliyetli hata, gerçek bir kalp hastasını "sağlıklı" demek. En iyi modelde
#   recall orta düzeyde kaldı; yani model hastaların bir kısmını kaçırıyor.
# - Random Forest en yüksek AUC'ye, KNN en yüksek F1'e sahip.
# - **Sınırlılıklar:** veri küçük (327 kişi) ve beyana dayalı; bu yüzden klinik karar için tek başına
#   yeterli değil. Kolesterol, EKG gibi ölçülmüş değişkenlerle daha güvenilir sonuç alınabilir.
