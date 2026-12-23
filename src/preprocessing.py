import os
import re
import sys
import json
import random
from collections import Counter, defaultdict

# Windows terminalinde Türkçe karakterlerin düzgün görünmesi için UTF-8 ayarı
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Tekrarlanabilirlik (Reproducibility) için sabit tohum değeri
RANDOM_SEED = 42


def turkce_kucuk_harf(metin):
    """
    Neden kullanıyoruz?
    Python'daki standart .lower() fonksiyonu Türkçe 'I' harfini 'i'ye veya
    'İ' harfini bozuk bir karaktere dönüştürebilir. Türkçe morfolojisini
    bozmamak için önce I -> ı ve İ -> i dönüşümü yapıyoruz.
    """
    if not isinstance(metin, str):
        return ""
    metin = metin.replace("İ", "i").replace("I", "ı")
    return metin.lower()


def metin_temizle(metin):
    """
    Neden kullanıyoruz?
    1. Türkçe uyumlu küçük harfe çevirerek 'Kitap' ve 'kitap' kelimelerinin
       farklı kelimeler gibi algılanmasını önleriz.
    2. Noktalama işaretlerini, markdown sembollerini (*, # vb.) ve gereksiz
       boşlukları temizleyerek TF-IDF matrisinin ve Seq2Seq modelinin gürültüden
       arınmasını sağlarız.
    """
    metin = turkce_kucuk_harf(metin)
    # Sadece harfleri (Türkçe karakterler dahil), rakamları ve boşlukları tut
    metin = re.sub(r"[^a-z0-9çğıöşü\s]", " ", metin)
    # Fazla boşlukları ve satır sonlarını tek boşluğa indir
    metin = re.sub(r"\s+", " ", metin).strip()
    return metin


class SubwordBPETokenizer:
    """
    Türkçenin sondan eklemeli (agglutinative) yapısına uygun, sıfırdan geliştirilen
    Alt-Kelime Byte-Pair Encoding (BPE) Tokenizasyon Sınıfı (Sennrich et al., 2016).

    Neden kullanıyoruz?
    - Veri setinde 58.426 benzersiz kelime bulunmaktadır. Kelime tabanlı (word-level)
      bir yaklaşımda nadir çekim ekleri (ör. 'kitaplarımızdan', 'üniversitelerin')
      yüzünden yüksek oranda Sözlük Dışı Kelime (<unk> / OOV) oluşur.
    - BPE algoritması kelimeleri kök ve sık geçen ek alt-parçalarına (subword)
      ayırarak kelime haznesini kompakt bir boyutta (ör. 6.000 token) tutarken
      OOV oranını neredeyse sıfıra (%0.05'in altına) indirir.
    """

    PAD_TOKEN = "<pad>"
    SOS_TOKEN = "<sos>"
    EOS_TOKEN = "<eos>"
    UNK_TOKEN = "<unk>"

    PAD_ID = 0
    SOS_ID = 1
    EOS_ID = 2
    UNK_ID = 3

    def __init__(self, vocab_size=6000):
        self.vocab_size = vocab_size
        self.token2id = {
            self.PAD_TOKEN: self.PAD_ID,
            self.SOS_TOKEN: self.SOS_ID,
            self.EOS_TOKEN: self.EOS_ID,
            self.UNK_TOKEN: self.UNK_ID,
        }
        self.id2token = {v: k for k, v in self.token2id.items()}
        self.merges = []          # Sıralı (sol, sağ) birleştirme kuralları
        self.merge_ranks = {}     # Hızlı kodlama için (sol, sağ) -> sıra_no
        self.word_cache = {}      # Kelime -> alt-kelime ID listesi önbelleği

    def fit(self, metin_listesi, max_unique_words=12000, min_freq=2):
        """
        Sadece eğitim (train) metinleri üzerinden BPE birleştirme kurallarını öğrenir.
        """
        kelime_sayaci = Counter()
        for metin in metin_listesi:
            kelime_sayaci.update(metin.split())

        # En sık geçen kelimeleri al ve sonuna kelime sonu işareti '</w>' ekle
        en_sik_kelimeler = [
            (kelime, frekans)
            for kelime, frekans in kelime_sayaci.most_common(max_unique_words)
            if frekans >= min_freq
        ]

        # Temel karakter dağarcığını (alfabe + '</w>') oluştur
        temel_semboller = set(["</w>"])
        kelime_sembol_listesi = []
        kelime_frekanslari = []

        for kelime, frekans in en_sik_kelimeler:
            semboller = list(kelime) + ["</w>"]
            for s in semboller:
                temel_semboller.add(s)
            temel_semboller.add(kelime[-1] + "</w>")
            # Son karakter ile '</w>' sembolünü başlangıçta birleştir: ör. ['k','i','t','a','p</w>']
            ilk_semboller = list(kelime[:-1]) + [kelime[-1] + "</w>"] if len(kelime) > 1 else [kelime + "</w>"]
            kelime_sembol_listesi.append(ilk_semboller)
            kelime_frekanslari.append(frekans)

        # Tüm Türkçe karakterlerin ve rakamların temel sözlükte olduğundan emin ol
        for ch in "abcçdefgğhıijklmnoöprsştuüvyz0123456789":
            temel_semboller.add(ch)
            temel_semboller.add(ch + "</w>")

        for sembol in sorted(temel_semboller):
            if sembol not in self.token2id:
                yeni_id = len(self.token2id)
                self.token2id[sembol] = yeni_id
                self.id2token[yeni_id] = sembol

        hedef_birlesim = max(0, self.vocab_size - len(self.token2id))

        # Başlangıç ikili (pair) frekanslarını ve hangi kelimelerde geçtiğini indeksle
        pair_counts = defaultdict(int)
        pair_to_words = defaultdict(set)

        for w_idx, semboller in enumerate(kelime_sembol_listesi):
            frekans = kelime_frekanslari[w_idx]
            for i in range(len(semboller) - 1):
                pair = (semboller[i], semboller[i + 1])
                pair_counts[pair] += frekans
                pair_to_words[pair].add(w_idx)

        for adim in range(hedef_birlesim):
            if not pair_counts:
                break

            # En yüksek frekanslı sembol çiftini bul
            en_iyi_pair = max(pair_counts.items(), key=lambda x: x[1])[0]
            if pair_counts[en_iyi_pair] < 2:
                break

            sol, sag = en_iyi_pair
            yeni_sembol = sol + sag

            self.merges.append(en_iyi_pair)
            self.merge_ranks[en_iyi_pair] = adim

            if yeni_sembol not in self.token2id:
                yeni_id = len(self.token2id)
                self.token2id[yeni_sembol] = yeni_id
                self.id2token[yeni_id] = yeni_sembol

            # Sadece bu çifti içeren kelimeleri güncelle (Artımlı / Incremental BPE)
            etkilenen_kelimeler = list(pair_to_words.pop(en_iyi_pair, set()))
            pair_counts.pop(en_iyi_pair, None)

            for w_idx in etkilenen_kelimeler:
                eski_semboller = kelime_sembol_listesi[w_idx]
                frekans = kelime_frekanslari[w_idx]

                # Eski çift sayılarını düş
                for i in range(len(eski_semboller) - 1):
                    p = (eski_semboller[i], eski_semboller[i + 1])
                    if p in pair_counts:
                        pair_counts[p] -= frekans
                        if pair_counts[p] <= 0:
                            pair_counts.pop(p, None)

                # Sembol dizisinde (sol, sag) çiftini yeni_sembol ile değiştir
                yeni_semboller = []
                i = 0
                n = len(eski_semboller)
                while i < n:
                    if i < n - 1 and eski_semboller[i] == sol and eski_semboller[i + 1] == sag:
                        yeni_semboller.append(yeni_sembol)
                        i += 2
                    else:
                        yeni_semboller.append(eski_semboller[i])
                        i += 1

                kelime_sembol_listesi[w_idx] = yeni_semboller

                # Yeni çift sayılarını ekle
                for i in range(len(yeni_semboller) - 1):
                    p = (yeni_semboller[i], yeni_semboller[i + 1])
                    pair_counts[p] += frekans
                    pair_to_words[p].add(w_idx)

        self.word_cache.clear()
        print(f"      BPE Tokenizer eğitildi -> Toplam Alt-Kelime Sözlük Boyutu: {len(self.token2id)} token ({len(self.merges)} birleştirme kuralı)")

    def _kelimeyi_parcala(self, kelime):
        """Tek bir kelimeyi öğrenilen BPE kurallarına göre alt-kelime ID'lerine böler."""
        if not kelime:
            return []
        if kelime in self.word_cache:
            return self.word_cache[kelime]

        semboller = list(kelime[:-1]) + [kelime[-1] + "</w>"] if len(kelime) > 1 else [kelime + "</w>"]

        while len(semboller) > 1:
            # Mevcut sembol dizisindeki en öncelikli (en düşük rank'lı) çifti bul
            en_iyi_rank = float("inf")
            en_iyi_pair = None
            for i in range(len(semboller) - 1):
                pair = (semboller[i], semboller[i + 1])
                rank = self.merge_ranks.get(pair, float("inf"))
                if rank < en_iyi_rank:
                    en_iyi_rank = rank
                    en_iyi_pair = pair

            if en_iyi_pair is None:
                break

            sol, sag = en_iyi_pair
            yeni_sembol = sol + sag
            yeni_liste = []
            i = 0
            while i < len(semboller):
                if i < len(semboller) - 1 and semboller[i] == sol and semboller[i + 1] == sag:
                    yeni_liste.append(yeni_sembol)
                    i += 2
                else:
                    yeni_liste.append(semboller[i])
                    i += 1
            semboller = yeni_liste

        ids = [self.token2id.get(s, self.UNK_ID) for s in semboller]
        self.word_cache[kelime] = ids
        return ids

    def encode(self, metin, max_len=None, add_special_tokens=True):
        """Metni alt-kelime (subword) token ID dizisine dönüştürür."""
        temiz = metin_temizle(metin)
        ids = []
        for kelime in temiz.split():
            ids.extend(self._kelimeyi_parcala(kelime))

        if max_len is not None:
            rezerv = 2 if add_special_tokens else 0
            ids = ids[: max(1, max_len - rezerv)]

        if add_special_tokens:
            ids = [self.SOS_ID] + ids + [self.EOS_ID]

        return ids

    def decode(self, token_ids, skip_special_tokens=True):
        """Alt-kelime token ID dizisini tekrar okunabilir Türkçe metne birleştirir."""
        ozel_idler = {self.PAD_ID, self.SOS_ID, self.EOS_ID, self.UNK_ID}
        parcalar = []
        for tid in token_ids:
            tid = int(tid)
            if skip_special_tokens and tid == self.EOS_ID:
                break
            if skip_special_tokens and tid in ozel_idler:
                continue
            token = self.id2token.get(tid, "")
            parcalar.append(token)

        birlesik = "".join(parcalar)
        # '</w>' işaretlerini boşluğa dönüştür
        metin = birlesik.replace("</w>", " ")
        return re.sub(r"\s+", " ", metin).strip()

    def kaydet(self, dosya_yolu):
        os.makedirs(os.path.dirname(dosya_yolu), exist_ok=True)
        veri = {
            "vocab_size": self.vocab_size,
            "token2id": self.token2id,
            "merges": self.merges,
            "word_cache": self.word_cache,
        }
        with open(dosya_yolu, "w", encoding="utf-8") as f:
            json.dump(veri, f, ensure_ascii=False)

    @classmethod
    def yukle(cls, dosya_yolu):
        with open(dosya_yolu, "r", encoding="utf-8") as f:
            veri = json.load(f)
        tok = cls(vocab_size=veri["vocab_size"])
        tok.token2id = veri["token2id"]
        tok.id2token = {int(v): k for k, v in tok.token2id.items()}
        tok.merges = [tuple(m) for m in veri["merges"]]
        tok.merge_ranks = {pair: i for i, pair in enumerate(tok.merges)}
        tok.word_cache = veri.get("word_cache", {})
        return tok


def veri_yukle_ve_bol(kaynak_json_yolu, cikti_klasoru, seed=RANDOM_SEED):
    """
    Veri setini yükler, tekrar eden (duplicate) soruları temizleyerek veri
    sızıntısını (data leakage) önler ve %80 Eğitim, %10 Doğrulama, %10 Test
    olarak böler.
    """
    print(f"[1/4] Veri seti okunuyor: {kaynak_json_yolu}")
    with open(kaynak_json_yolu, "r", encoding="utf-8") as f:
        ham_veri = json.load(f)

    print(f"      Toplam ham örnek sayısı: {len(ham_veri)}")

    # Tekrar eden soruları temizleme (Veri sızıntısını önlemek için)
    gorulen_sorular = set()
    temiz_veri = []

    for kayit in ham_veri:
        soru = kayit.get("input", "").strip()
        cevap = kayit.get("output", "").strip()

        if not soru or not cevap:
            continue

        temiz_soru = metin_temizle(soru)
        temiz_cevap = metin_temizle(cevap)
        if not temiz_soru or not temiz_cevap:
            continue

        # Eğer aynı soru daha önce eklendiyse atla (Data Leakage önlemi)
        if temiz_soru in gorulen_sorular:
            continue

        gorulen_sorular.add(temiz_soru)
        temiz_veri.append({
            "input": soru,
            "output": cevap,
            "clean_input": temiz_soru,
            "clean_output": temiz_cevap
        })

    print(f"      Tekrar eden sorular temizlendikten sonra kalan örnek: {len(temiz_veri)}")

    # Sabit random seed ile karıştırma
    random.seed(seed)
    random.shuffle(temiz_veri)

    # %80 Eğitim (Train), %10 Doğrulama (Validation), %10 Test bölünmesi
    toplam = len(temiz_veri)
    train_bitis = int(toplam * 0.80)
    val_bitis = int(toplam * 0.90)

    train_veri = temiz_veri[:train_bitis]
    val_veri = temiz_veri[train_bitis:val_bitis]
    test_veri = temiz_veri[val_bitis:]

    print(f"[2/4] Veri bölündü -> Eğitim: {len(train_veri)}, Doğrulama: {len(val_veri)}, Test: {len(test_veri)}")

    os.makedirs(cikti_klasoru, exist_ok=True)
    for dosya_adi, veri in [("train.json", train_veri), ("val.json", val_veri), ("test.json", test_veri)]:
        dosya_yolu = os.path.join(cikti_klasoru, dosya_adi)
        with open(dosya_yolu, "w", encoding="utf-8") as f:
            json.dump(veri, f, ensure_ascii=False, indent=2)

    print(f"      Bölünmüş veri setleri '{cikti_klasoru}' klasörüne kaydedildi.")
    return train_veri, val_veri, test_veri


def bpe_egit_ve_analiz_et(train_veri, val_veri, test_veri, model_klasoru, sonuc_klasoru, vocab_size=6000):
    """
    Sadece eğitim verisi üzerinde BPE alt-kelime tokenizer eğitir, kaydeder ve
    Seq2Seq modeli için token uzunluk dağılımı (padding/truncation eşiği) analizini üretir.
    """
    print(f"[3/4] Alt-Kelime (Subword BPE) Tokenizer eğitiliyor (Hedef Vocab: {vocab_size})...")
    tokenizer = SubwordBPETokenizer(vocab_size=vocab_size)
    egitim_metinleri = [k["clean_input"] for k in train_veri] + [k["clean_output"] for k in train_veri]
    tokenizer.fit(egitim_metinleri)

    os.makedirs(model_klasoru, exist_ok=True)
    tokenizer_yolu = os.path.join(model_klasoru, "bpe_tokenizer.json")

    # Token uzunluklarını ve OOV oranını analiz et
    soru_token_sayilari = []
    cevap_token_sayilari = []
    toplam_token = 0
    unk_token_sayisi = 0

    for kayit in train_veri + val_veri + test_veri:
        s_ids = tokenizer.encode(kayit["clean_input"], add_special_tokens=True)
        c_ids = tokenizer.encode(kayit["clean_output"], add_special_tokens=True)
        soru_token_sayilari.append(len(s_ids))
        cevap_token_sayilari.append(len(c_ids))
        toplam_token += len(s_ids) + len(c_ids)
        unk_token_sayisi += s_ids.count(tokenizer.UNK_ID) + c_ids.count(tokenizer.UNK_ID)

    tokenizer.kaydet(tokenizer_yolu)
    print(f"      BPE Tokenizer (önbellekli) kaydedildi: {tokenizer_yolu}")

    sirali_soru = sorted(soru_token_sayilari)
    sirali_cevap = sorted(cevap_token_sayilari)
    p95_soru = sirali_soru[int(len(sirali_soru) * 0.95)]
    p95_cevap = sirali_cevap[int(len(sirali_cevap) * 0.95)]
    ort_soru_tok = sum(soru_token_sayilari) / len(soru_token_sayilari)
    ort_cevap_tok = sum(cevap_token_sayilari) / len(cevap_token_sayilari)
    unk_orani = (unk_token_sayisi / max(1, toplam_token)) * 100

    # Örnek Türkçe morfolojik BPE parçalanma örnekleri
    ornek_kelimeler = ["üniversitelerin", "osmanlı", "cumhuriyetimizin", "değerlendirilmektedir", "öğreniyorum"]
    ornek_parcalanmalar = {}
    for kel in ornek_kelimeler:
        ids = tokenizer._kelimeyi_parcala(kel)
        parcalar = [tokenizer.id2token[i] for i in ids]
        ornek_parcalanmalar[kel] = " + ".join(parcalar)

    bpe_rapor = (
        "=== ALT-KELİME (SUBWORD BPE) TOKENİZASYON ANALİZİ ===\n"
        f"BPE Sözlük Boyutu (Vocab Size)     : {len(tokenizer.token2id)} token\n"
        f"Birleştirme Kuralı (Merges) Sayısı : {len(tokenizer.merges)}\n"
        f"Ortalama Soru Token Uzunluğu       : {ort_soru_tok:.2f} token (%95 Persentil: {p95_soru} token)\n"
        f"Ortalama Cevap Token Uzunluğu      : {ort_cevap_tok:.2f} token (%95 Persentil: {p95_cevap} token)\n"
        f"Bilinmeyen Token (<unk> / OOV)     : %{unk_orani:.4f}\n"
        f"Seçilen Seq2Seq Sabit Eşik         : MAX_INPUT_LEN=40, MAX_OUTPUT_LEN=64\n\n"
        "Örnek Türkçe Kelimelerin BPE Alt-Kelime Parçalanması:\n"
    )
    for kel, parca in ornek_parcalanmalar.items():
        bpe_rapor += f"  - {kel:<24} -> {parca}\n"

    os.makedirs(sonuc_klasoru, exist_ok=True)
    with open(os.path.join(sonuc_klasoru, "bpe_token_analizi.txt"), "w", encoding="utf-8") as f:
        f.write(bpe_rapor)

    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

        s_filt = [x for x in soru_token_sayilari if x <= 70]
        c_filt = [x for x in cevap_token_sayilari if x <= 200]

        axes[0].hist(s_filt, bins=28, color="#2563eb", edgecolor="black", alpha=0.82)
        axes[0].axvline(40, color="#dc2626", linestyle="--", linewidth=2, label="MAX_INPUT_LEN = 40")
        axes[0].set_title("Soru (Encoder Input) BPE Token Uzunluk Dağılımı")
        axes[0].set_xlabel("BPE Alt-Kelime Token Sayısı")
        axes[0].set_ylabel("Örnek Sayısı")
        axes[0].legend()

        axes[1].hist(c_filt, bins=32, color="#059669", edgecolor="black", alpha=0.82)
        axes[1].axvline(64, color="#dc2626", linestyle="--", linewidth=2, label="MAX_OUTPUT_LEN = 64")
        axes[1].set_title("Cevap (Decoder Target) BPE Token Uzunluk Dağılımı")
        axes[1].set_xlabel("BPE Alt-Kelime Token Sayısı")
        axes[1].set_ylabel("Örnek Sayısı")
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(os.path.join(sonuc_klasoru, "eda_bpe_token_dagilimi.png"), dpi=150)
        plt.close()
    except ImportError:
        pass

    return tokenizer


def eda_yap(veri_listesi, sonuc_klasoru):
    """
    Keşifsel Veri Analizi (EDA):
    Cümle uzunluk dağılımlarını, kelime haznesi (vocabulary) boyutunu hesaplar
    ve histogram grafiklerini oluşturup results/ klasörüne kaydeder.
    """
    print("[4/4] Keşifsel Veri Analizi (EDA) yapılıyor...")
    os.makedirs(sonuc_klasoru, exist_ok=True)

    soru_kelime_sayilari = []
    cevap_kelime_sayilari = []
    soru_kelime_sayaci = Counter()
    tum_kelimeler = set()

    for kayit in veri_listesi:
        soru_kelimeler = kayit["clean_input"].split()
        cevap_kelimeler = kayit["clean_output"].split()

        soru_kelime_sayilari.append(len(soru_kelimeler))
        cevap_kelime_sayilari.append(len(cevap_kelimeler))

        soru_kelime_sayaci.update(soru_kelimeler)
        tum_kelimeler.update(soru_kelimeler)
        tum_kelimeler.update(cevap_kelimeler)

    ort_soru_uzunlugu = sum(soru_kelime_sayilari) / len(soru_kelime_sayilari)
    ort_cevap_uzunlugu = sum(cevap_kelime_sayilari) / len(cevap_kelime_sayilari)

    ozet_metin = (
        "=== KEŞİFSEL VERİ ANALİZİ (EDA) ÖZETİ ===\n"
        f"Toplam Benzersiz Örnek Sayısı : {len(veri_listesi)}\n"
        f"Toplam Kelime Haznesi (Vocab) : {len(tum_kelimeler)} benzersiz kelime\n"
        f"Ortalama Soru Uzunluğu        : {ort_soru_uzunlugu:.2f} kelime (Min: {min(soru_kelime_sayilari)}, Maks: {max(soru_kelime_sayilari)})\n"
        f"Ortalama Cevap Uzunluğu       : {ort_cevap_uzunlugu:.2f} kelime (Min: {min(cevap_kelime_sayilari)}, Maks: {max(cevap_kelime_sayilari)})\n\n"
        "Sorularda En Sık Geçen 15 Kelime:\n"
    )
    for kelime, frekans in soru_kelime_sayaci.most_common(15):
        ozet_metin += f"  - {kelime}: {frekans}\n"

    ozet_yolu = os.path.join(sonuc_klasoru, "eda_ozet_istatistikler.txt")
    with open(ozet_yolu, "w", encoding="utf-8") as f:
        f.write(ozet_metin)

    # Matplotlib ile grafik çizimi
    try:
        import matplotlib.pyplot as plt

        soru_grafik_veri = [x for x in soru_kelime_sayilari if x <= 35]
        cevap_grafik_veri = [x for x in cevap_kelime_sayilari if x <= 250]

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].hist(soru_grafik_veri, bins=25, color="#3b82f6", edgecolor="black", alpha=0.8)
        axes[0].set_title("Soru (Input) Kelime Sayısı Dağılımı (0-35 Kelime)")
        axes[0].set_xlabel("Kelime Sayısı")
        axes[0].set_ylabel("Örnek Sayısı (Frekans)")

        axes[1].hist(cevap_grafik_veri, bins=30, color="#10b981", edgecolor="black", alpha=0.8)
        axes[1].set_title("Cevap (Output) Kelime Sayısı Dağılımı (0-250 Kelime)")
        axes[1].set_xlabel("Kelime Sayısı")
        axes[1].set_ylabel("Örnek Sayısı (Frekans)")

        plt.tight_layout()
        grafik1_yolu = os.path.join(sonuc_klasoru, "eda_uzunluk_dagilimi.png")
        plt.savefig(grafik1_yolu, dpi=150)
        plt.close()

        en_sik = soru_kelime_sayaci.most_common(15)
        kelimeler = [k for k, _ in en_sik][::-1]
        sayilar = [s for _, s in en_sik][::-1]

        plt.figure(figsize=(8, 5))
        plt.barh(kelimeler, sayilar, color="#f59e0b", edgecolor="black", alpha=0.85)
        plt.title("Sorularda En Sık Geçen 15 Kelime")
        plt.xlabel("Frekans")
        plt.tight_layout()
        grafik2_yolu = os.path.join(sonuc_klasoru, "eda_en_sik_kelimeler.png")
        plt.savefig(grafik2_yolu, dpi=150)
        plt.close()

        print(f"      EDA istatistikleri ve grafikleri '{sonuc_klasoru}' klasörüne kaydedildi.")
    except ImportError:
        print("      [Uyarı] matplotlib yüklü olmadığı için sadece metin özeti kaydedildi.")


if __name__ == "__main__":
    proje_dizini = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    yerel_veri = os.path.join(proje_dizini, "data", "data.json")
    masaustu_veri = os.path.join(os.path.dirname(proje_dizini), "data.json")

    kaynak_yol = yerel_veri if os.path.exists(yerel_veri) else masaustu_veri
    veri_klasoru = os.path.join(proje_dizini, "data")
    model_klasoru = os.path.join(proje_dizini, "models")
    sonuc_klasoru = os.path.join(proje_dizini, "results")

    train_v, val_v, test_v = veri_yukle_ve_bol(kaynak_yol, veri_klasoru)
    bpe_egit_ve_analiz_et(train_v, val_v, test_v, model_klasoru, sonuc_klasoru, vocab_size=6000)
    eda_yap(train_v + val_v + test_v, sonuc_klasoru)
