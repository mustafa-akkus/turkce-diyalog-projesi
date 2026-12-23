# Zorunlu Hata Analizi Raporu (Yönerge Madde 14): Model A vs. Model B vs. Model C

## 1. Doğru Yanıtlanan 5 Örnek (Top-5 Başarılı Üretim)

### Doğru Örnek #1 (Test İndeksi: `740` | Model C ROUGE-L: `%100.00`)
- **Soru:** Hindistan'de hangi para birimi kullanılıyor
- **Referans Cevap:** Hindistan'de Rupi kullanılır.
- **Model A (TF-IDF Baseline — ROUGE-L `%50.00`):** Rusya'de Ruble kullanılır.
- **Model B (Sıfırdan Seq2Seq — ROUGE-L `%0.00`):** istanbul da
- **Model C (Turkish-GPT2 LoRA — ROUGE-L `%100.00`):** Hindistan'de Rupi kullanılır.

### Doğru Örnek #2 (Test İndeksi: `962` | Model C ROUGE-L: `%100.00`)
- **Soru:** fransa başkenti
- **Referans Cevap:** Fransa'nin başkenti Paris.
- **Model A (TF-IDF Baseline — ROUGE-L `%50.00`):** Türkiye'nin başkenti Ankara.
- **Model B (Sıfırdan Seq2Seq — ROUGE-L `%44.44`):** osmanlı devleti nin başkenti kahire
- **Model C (Turkish-GPT2 LoRA — ROUGE-L `%100.00`):** Fransa'nin başkenti Paris.

### Doğru Örnek #3 (Test İndeksi: `1398` | Model C ROUGE-L: `%100.00`)
- **Soru:** Darbe sonrasında iktidar kimin eline geçmiştir ?
- **Referans Cevap:** İttihat ve Terakki'nin
- **Model A (TF-IDF Baseline — ROUGE-L `%0.00`):** Osmanlı
- **Model B (Sıfırdan Seq2Seq — ROUGE-L `%0.00`):** ı mustafa nın
- **Model C (Turkish-GPT2 LoRA — ROUGE-L `%100.00`):** İttihat ve Terakki'nin

### Doğru Örnek #4 (Test İndeksi: `1414` | Model C ROUGE-L: `%100.00`)
- **Soru:** Almanya başkenti?
- **Referans Cevap:** Almanya'nin başkenti Berlin.
- **Model A (TF-IDF Baseline — ROUGE-L `%11.76`):** Almanya, Avrupa'nın en büyük ekonomisine sahip, teknoloji ve mühendislikte lider bir ülkedir.
- **Model B (Sıfırdan Seq2Seq — ROUGE-L `%50.00`):** türkiye nin başkenti kahire
- **Model C (Turkish-GPT2 LoRA — ROUGE-L `%100.00`):** Almanya'nin başkenti Berlin.

### Doğru Örnek #5 (Test İndeksi: `1858` | Model C ROUGE-L: `%100.00`)
- **Soru:** Muhibbe Darga 1975'te hangi kurumun üyesi olmuştur?
- **Referans Cevap:** Türk Tarih Kurumu
- **Model A (TF-IDF Baseline — ROUGE-L `%100.00`):** Türk Tarih Kurumu
- **Model B (Sıfırdan Seq2Seq — ROUGE-L `%0.00`):** istanbul üniversitesi
- **Model C (Turkish-GPT2 LoRA — ROUGE-L `%100.00`):** Türk Tarih Kurumu

## 2. Hatalı Yanıtlanan 5 Örnek ve Kök Neden Analizi (Top-5 Hatalı Üretim)

### Hatalı Örnek #1 (Test İndeksi: `1707` | Model C ROUGE-L: `%0.00`)
- **Soru:** Erol Tümertekin University Of Wisconsin’de kimin öğrencisi olmuştur?
- **Referans Cevap:** coğrafi metodolojinin önde gelen adlarından Richard Hartshorne’nun, iklim çalışmalarıyla ünlü Glenn Trewartha’nın, ünlü fiziki coğrafyacı Vernor Finch’in ve o sıralarda adı geçen üniversitede misafir öğretim üyesi olarak bulunan, Alman "çağdaş" coğrafyasının önderlerinden Carl Troll’ün
- **Model A (TF-IDF Baseline — ROUGE-L `%0.00`):** ABD.’de
- **Model B (Sıfırdan Seq2Seq — ROUGE-L `%4.88`):** osmanlı imparatorluğu nun
- **Model C (Turkish-GPT2 LoRA — ROUGE-L `%0.00`):** Prof. Dr. Isaac Newton’un
- **Hata Kök Nedeni (Teşhis):** Eksik Kapsam / Kısa Özetleyici Yanıt (Under-generation)

### Hatalı Örnek #2 (Test İndeksi: `285` | Model C ROUGE-L: `%0.00`)
- **Soru:** İstanbul'un Fethi'nin alanı nedir?
- **Referans Cevap:** Klasik Antik Çağ ve Orta Çağ'ın kültür hazineleriyle dolu olan şehri yakıp yok eden Haçlılar; 1204'te, kendi Orta Çağ ve Katolik inançlarına uyan Latin İmparatorluğu'nu kurdular ve Bizans İmparatorluğu'nun parçalanmasına neden oldular.
- **Model A (TF-IDF Baseline — ROUGE-L `%0.00`):** İstanbul'un Fethi, Kostantiniyye'nin Fethi veya Batı dünyasındaki adıyla Konstantinopolis'in Düşüşü (Yunanca: Άλωση της Κωνσταντινούπολης), 6 Nisan – 29 Mayıs 1453 tarihleri arasında, 53 gün süren yoğun bir kuşatmanın sonucunda Osmanlı padişahı II.
- **Model B (Sıfırdan Seq2Seq — ROUGE-L `%0.00`):** istanbul a
- **Model C (Turkish-GPT2 LoRA — ROUGE-L `%0.00`):** İstanbul'un fethi, Fatih Sultan Mehmet'in İstanbul'u fethetmesi ile başlar.
- **Hata Kök Nedeni (Teşhis):** Sayısal / Tarihsel Olgusal Bilgi Halüsinasyonu (Insufficient Entity Memorization)

### Hatalı Örnek #3 (Test İndeksi: `920` | Model C ROUGE-L: `%0.00`)
- **Soru:** Türü ne olduğu sorulacak bir satranç tahtası üzerinde kilit taşların sayısı kaçtır?
- **Referans Cevap:** Türü ne olduğu sorulacak bir satranç tahtası üzerinde kilit taşların sayısı 8'dir. Kilit taşı, satranç tahtasının köşeleri ve orta kısımlarında bulunan taşlardır. Bu taşlar, satranç tahtasının şeklini belirler ve oyunun kurallarını etkiler.
- **Model A (TF-IDF Baseline — ROUGE-L `%0.00`):** 2
- **Model B (Sıfırdan Seq2Seq — ROUGE-L `%0.00`):** 360
- **Model C (Turkish-GPT2 LoRA — ROUGE-L `%0.00`):** 10
- **Hata Kök Nedeni (Teşhis):** Sayısal / Tarihsel Olgusal Bilgi Halüsinasyonu (Insufficient Entity Memorization)

### Hatalı Örnek #4 (Test İndeksi: `798` | Model C ROUGE-L: `%0.00`)
- **Soru:** Oltenitsa nerede geçen bir dizi çarpışmadır ?
- **Referans Cevap:** Bükreş'in 60 km güney doğusunda Tuna Nehrinin kuzey kıyısında yer alan Oltenitsa (günümüzde Olteniţa, Călăraşi ili, Romanya) ve karşı kıyıdaki Turtukaya (günümüzde Tutrakan, Silistre ili, Bulgaristan) kasabalarının olduğu bölgede
- **Model A (TF-IDF Baseline — ROUGE-L `%5.26`):** Osmanlı ve Rus orduları arasında
- **Model B (Sıfırdan Seq2Seq — ROUGE-L `%0.00`):** istanbul da
- **Model C (Turkish-GPT2 LoRA — ROUGE-L `%0.00`):** Kiev'de
- **Hata Kök Nedeni (Teşhis):** Sayısal / Tarihsel Olgusal Bilgi Halüsinasyonu (Insufficient Entity Memorization)

### Hatalı Örnek #5 (Test İndeksi: `1425` | Model C ROUGE-L: `%0.00`)
- **Soru:** Mustafa Kemal Atatürk ne zaman gerçekleşti?
- **Referans Cevap:** Mustafa Kemal Atatürk (1881, Selanik - 10 Kasım 1938, İstanbul), Türk mareşal, devlet adamı, yazar, Türk Kurtuluş Savaşı'nın başkomutanı, Türkiye Cumhuriyeti'nin kurucusu ve ilk cumhurbaşkanıdır.
- **Model A (TF-IDF Baseline — ROUGE-L `%100.00`):** Mustafa Kemal Atatürk (1881, Selanik - 10 Kasım 1938, İstanbul), Türk mareşal, devlet adamı, yazar, Türk Kurtuluş Savaşı'nın başkomutanı, Türkiye Cumhuriyeti'nin kurucusu ve ilk cumhurbaşkanıdır.
- **Model B (Sıfırdan Seq2Seq — ROUGE-L `%0.00`):** 1566 yılında
- **Model C (Turkish-GPT2 LoRA — ROUGE-L `%0.00`):** 19 Mayıs 1919'da
- **Hata Kök Nedeni (Teşhis):** Sayısal / Tarihsel Olgusal Bilgi Halüsinasyonu (Insufficient Entity Memorization)

