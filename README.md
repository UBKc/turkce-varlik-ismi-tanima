# Türkçe Varlık İsmi Tanıma: CRF ve BERTurk

*Turkish named entity recognition (person, location, organization) on the Turkish part of WikiANN. A hand-crafted feature CRF baseline versus BERTurk fine-tuned on my RTX 3050 Ti. Entity-level test F1 goes from 0.861 to 0.922; the biggest gain is on entities never seen in training (0.753 → 0.866) and on words with Turkish suffixes after an apostrophe (0.821 → 0.936).*

Duygu analizi projesinde BERTurk'ü cümle sınıflandırma için kullanmıştım. Burada aynı modeli kelime düzeyinde bir göreve uyguladım: metindeki kişi, yer ve kurum adlarını bulmak. Merak ettiğim, Türkçe'nin eklerinin ("Ankara'da", "TBMM'ye") klasik bir yöntemi ne kadar zorladığı ve BERTurk'ün daha önce hiç görmediği isimlerde ne yaptığıydı.

## Veri

[WikiANN](https://huggingface.co/datasets/unimelb-nlp/wikiann) (Pan ve ark., 2017; Rahimi ve ark., 2019), Türkçe bölümü. Hugging Face kartında lisansı "unknown" yazıyor. Etiketler Vikipedi bağlantılarından **otomatik** üretilmiş, yani insan eliyle etiketlenmemiş.

| | Eğitim | Doğrulama | Test |
|---|---|---|---|
| Cümle | 20.000 | 10.000 | 10.000 |
| Kelime | 149.786 | 75.930 | 75.731 |
| Kişi (PER) | 8.833 | 4.374 | 4.519 |
| Yer (LOC) | 9.679 | 5.014 | 4.914 |
| Kurum (ORG) | 7.970 | 4.129 | 4.154 |

Etiketler otomatik olduğu için gürültülü. Örneğin "Bazı şarkılarda Arabesk tınıları vardır" cümlesinde "Arabesk" kurum, "Kızıl geyik" ise yer olarak etiketlenmiş. "Milwaukee'den" ise hiç etiketlenmemiş. Sonuçlar bu etiketlere göre ölçülüyor, bu yüzden %100'e yaklaşmak zaten mümkün değil.

Ölçü olarak **varlık düzeyinde F1** kullandım (seqeval). Bir isim ancak sınırları ve türü tam doğruysa doğru sayılıyor.

## Yöntemler

**CRF (`crf.py`):** Elle seçtiğim özelliklerle koşullu rastgele alan (sklearn-crfsuite). Kelime başına özellikler: Türkçe küçük harfe çevrilmiş kelime, son 2/3/4 harf, ilk 3 harf, büyük harfle başlıyor mu, hepsi büyük mü, sayı mı, kesme işareti var mı. Kesmeden önceki kısmı ("Ankara'da" → "ankara") ayrı bir özellik yaptım, çünkü ismin kendisi o. Bir de solundaki ve sağındaki 2 kelimenin aynı özellikleri. Python'un `lower()` fonksiyonu "I" harfini "i" yapıyor, Türkçe'de doğrusu "ı", küçük harfe çevirmeyi bu yüzden kendim yazdım. L1/L2 düzenlileştirme katsayılarını (c1, c2) doğrulama setinde 12 kombinasyon arasından seçtim (c1 = 0,1, c2 = 0,05).

**BERTurk (`berturk.py`):** [dbmdz/bert-base-turkish-cased](https://huggingface.co/dbmdz/bert-base-turkish-cased) üzerine kelime sınıflandırma katmanı. BERT kelimeleri alt parçalara bölüyor ("Gandhinagar'dır" → birkaç parça). Etiketi sadece her kelimenin **ilk parçasına** verdim, diğer parçalar kayba girmiyor. Eğitim döngüsü düz PyTorch:
- AdamW, öğrenme oranı 3e-5, %6 ısınma + lineer azalma
- batch 16 (4 GB kartta batch 32 bellek taşırıyor, duygu projesinde yaşamıştım), FP16, gradyan kırpma
- 3 epoch, en iyi epoch'u doğrulama F1'ine göre seçtim (ikisinde de 3. epoch)

## Sonuçlar

Test setinde (10.000 cümle, 13.587 varlık):

| Yöntem | F1 | Kişi | Yer | Kurum | Eğitim | Cümle başına |
|---|---|---|---|---|---|---|
| CRF | 0,861 | 0,892 | 0,858 | 0,828 | 51 sn (işlemci) | 0,07 ms (özellik çıkarma hariç) |
| **BERTurk** (seed 0) | **0,922** | **0,945** | **0,924** | **0,893** | 13 dk (RTX 3050 Ti) | 3,1 ms |
| BERTurk (seed 1) | 0,922 | 0,945 | 0,924 | 0,895 | | |

BERTurk'ü farklı seed ile ikinci kez eğittim, test F1 0,9216 ve 0,9222 çıktı. CRF'i ikinci kez çalıştırınca birebir aynı sonucu verdi.

WikiANN'de 10.000 test cümlesinin 1.306'sı eğitim setinde de birebir geçiyor. Veriyi hazır bölmesiyle kullandığım için yukarıdaki tabloda onlar da var. Bu cümleleri çıkarınca F1 CRF'te 0,843'e, BERTurk'te iki seed'de de 0,913'e iniyor. Aradaki fark 6,1 puandan 7,0 puana çıkıyor, yani sıralama değişmiyor.

Alt gruplara göre F1:

| Grup | Varlık | CRF | BERTurk | Fark |
|---|---|---|---|---|
| Eğitimde aynısı geçen isimler | 7.046 | 0,962 | 0,975 | +0,013 |
| **Eğitimde hiç geçmeyen isimler** | 6.541 | 0,753 | 0,866 | **+0,113** |
| Kesme işaretli ("Ankara'da") | 2.243 | 0,821 | 0,936 | **+0,115** |
| Tek kelimelik | 4.660 | 0,819 | 0,891 | +0,072 |
| 3 kelime ve daha uzun | 3.912 | 0,862 | 0,920 | +0,058 |

![tür ve gruplara göre F1](sonuclar/tur_f1.png)

Hata türleri (test, 13.587 varlık):

| | CRF | BERTurk |
|---|---|---|
| Tamamen doğru | 11.595 | 12.624 |
| Yeri doğru, türü yanlış | 770 | 506 |
| Sınırı yanlış (fazla ya da eksik kelime) | 786 | 344 |
| Hiç bulunamadı | 436 | 113 |
| Olmayan bir isim bulundu | 293 | 223 |

## Çıkardığım sonuçlar

- **Fark asıl yeni isimlerde.** Eğitimde birebir geçen isimlerde CRF de çok iyi (0,962). Ama hiç görmediği isimlerde 0,753'e düşüyor. BERTurk önceden çok büyük bir Türkçe metinle eğitildiği için yeni isimlerde 0,866'yı koruyor. Gerçek kullanımda isimlerin çoğu yeni olacağı için bu satır, ortalama F1'den daha önemli.
- **Türkçe ekler CRF'i zorluyor.** Kesme işaretli isimlerde fark 11,5 puan. Kesmeden önceki kısmı ayrı özellik yapmama rağmen CRF yine geride kaldı.
- **CRF'in en büyük sorunu sınırlar.** Sınırı yanlış bulunan isim sayısı CRF'te 786, BERTurk'te 344. Örneğin "Dallas ( dizi , 2012 )" adını CRF kapanış parantezinden önce kesiyor.
- **BERTurk'ün en büyük hata kalemi tür karışıklığı** (506 isim). Örneklerde gördüğüm kadarıyla yeri doğru bulup türü karıştırıyor: "Tupac Shakur"u kurum diye etiketledi. Etiketlerin otomatik üretilmiş olması da bu kalemi büyütüyor olabilir (bu benim tahminim).
- **Hız farkı büyük.** CRF işlemcide cümle başına 0,07 ms (özellik çıkarma hariç, onu ayrıca ölçmedim), BERTurk ekran kartında 64'lük gruplarla yaklaşık 2-3 ms (iki çalıştırmada 3,1 ve 1,9 ms; farklı donanımlar, birebir karşılaştırma değil).

## Yaptığım hatalar

- **CRF ilk çalıştırmada sonucu kaydederken çöktü.** CRF'in tahminleri numpy dizisi olarak döndüğü için JSON'a yazılamadı. Düzelttikten sonra CRF'i baştan çalıştırdım. Aynı sonuçları verdi, bu da ikinci doğrulama yerine geçti.
- **İkinci BERTurk eğitimini, ekran kartında başka bir eğitim sürerken başlattım.** 4 GB bellek iki işe yetmedi. İlk 200 adım normalde 32 saniye sürerken 431 saniye sürdü. Diğer iş bitince hız normale döndü, ama eğitim 13 yerine 24 dakika sürdü. Sonuca etkisi yok.
- **CRF'teki kesme özelliği sadece düz kesmeye (') bakıyor.** Veride bazı yerlerde kıvrık kesme (’) de var ("Çanakkale’nin"). Testte bu şekilde 209 kelime var. Örnek cümlelerde CRF'in "Çanakkale’nin"i kaçırdığını gördüm. Sayısı az olduğu için düzeltip yeniden çalıştırmadım.

## Dosyalar

| Dosya | Ne işe yarıyor |
|---|---|
| `veri_indir.py` | WikiANN Türkçe dosyalarını Hugging Face'ten indiriyor |
| `veri.py` | okuma, etiket listesi, Türkçe küçük harf |
| `crf.py` | CRF, doğrulamada c1/c2 seçimi |
| `berturk.py` | BERTurk ince ayarı (düz PyTorch döngüsü) |
| `analiz.py` | alt gruplar, hata türleri, örnekler, grafik |
| `sonuclar/ornekler.txt` | sadece BERTurk'ün doğru bulduğu ve ikisinin de kaçırdığı örnek cümleler |
| `sonuclar/` | sonuçlar ve tahminler |

## Çalıştırma

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python veri_indir.py
python crf.py
python berturk.py
python berturk.py --seed 1 --kayit model/berturk_ner_s1 --ek _s1
python analiz.py
```

İlk satır PyTorch'un ekran kartı (CUDA) sürümünü kuruyor; Windows'ta sadece `requirements.txt` ile kurulunca işlemci sürümü geliyor. `berturk.py` ekran kartı bulamazsa işlemciye geçiyor ama eğitim çok yavaş olur.

`berturk.py` eğitilmiş modeli `model/` klasörüne kaydediyor (yaklaşık 440 MB, GitHub'a koymadım).

## Lisans

Kod MIT. WikiANN'in lisansı Hugging Face kartında belirtilmemiş ("unknown"); veriyi bu repoya koymadım (`sonuclar/ornekler.txt`'deki 30 örnek cümle hariç), `veri_indir.py` ile indiriliyor. BERTurk MIT lisanslı.
