import os
import sys
import json
import math
import argparse
from collections import Counter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from preprocessing import SubwordBPETokenizer
from model import TfidfRetrievalBaseline, Seq2SeqTransformer
from train import DiyalogSeq2SeqDataset, dinamik_pad_collate

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def ngram_olustur(kelimeler, n):
    """Kelime listesinden n-gram'ları üretir."""
    return [tuple(kelimeler[i : i + n]) for i in range(len(kelimeler) - n + 1)]


def bleu_hesapla(referans_kelimeler, tahmin_kelimeler, max_n=4):
    """
    Standart BLEU-N (BLEU-1, BLEU-2, BLEU-4) hesaplaması.
    Kısalık cezası (Brevity Penalty) ve sıfır bölünmesini önleyen yumuşatma (smoothing) içerir.
    """
    if not tahmin_kelimeler or not referans_kelimeler:
        return 0.0

    ref_uzunluk = len(referans_kelimeler)
    tahmin_uzunluk = len(tahmin_kelimeler)
    if tahmin_uzunluk > ref_uzunluk:
        bp = 1.0
    else:
        bp = math.exp(1.0 - (ref_uzunluk / max(tahmin_uzunluk, 1)))

    log_toplam = 0.0
    for n in range(1, max_n + 1):
        tahmin_ngrams = ngram_olustur(tahmin_kelimeler, n)
        ref_ngrams = ngram_olustur(referans_kelimeler, n)

        if not tahmin_ngrams:
            return 0.0

        tahmin_sayac = Counter(tahmin_ngrams)
        ref_sayac = Counter(ref_ngrams)

        eslesme = sum(min(sayi, ref_sayac[gram]) for gram, sayi in tahmin_sayac.items())

        if n == 1:
            kesinlik = eslesme / len(tahmin_ngrams)
        else:
            kesinlik = (eslesme + 0.1) / (len(tahmin_ngrams) + 0.1)

        if kesinlik <= 0:
            return 0.0
        log_toplam += math.log(kesinlik) / max_n

    return bp * math.exp(log_toplam)


def rouge_n_hesapla(referans_kelimeler, tahmin_kelimeler, n=1):
    """
    ROUGE-N (ROUGE-1 ve ROUGE-2) F1 skoru hesaplaması.
    """
    if not referans_kelimeler or not tahmin_kelimeler:
        return 0.0

    ref_ngrams = ngram_olustur(referans_kelimeler, n)
    tahmin_ngrams = ngram_olustur(tahmin_kelimeler, n)

    if not ref_ngrams or not tahmin_ngrams:
        return 0.0

    ref_sayac = Counter(ref_ngrams)
    tahmin_sayac = Counter(tahmin_ngrams)

    ortak = sum(min(sayi, tahmin_sayac[gram]) for gram, sayi in ref_sayac.items())

    recall = ortak / len(ref_ngrams)
    precision = ortak / len(tahmin_ngrams)

    if recall + precision == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def en_uzun_ortak_altdizi_uzunlugu(x, y):
    """
    ROUGE-L için iki kelime dizisi arasındaki En Uzun Ortak Alt-Dizi (LCS) uzunluğunu bulur.
    """
    x = x[:75]
    y = y[:75]
    m, n = len(x), len(y)
    onceki = [0] * (n + 1)

    for i in range(1, m + 1):
        simdiki = [0] * (n + 1)
        xi = x[i - 1]
        for j in range(1, n + 1):
            if xi == y[j - 1]:
                simdiki[j] = onceki[j - 1] + 1
            else:
                simdiki[j] = onceki[j] if onceki[j] >= simdiki[j - 1] else simdiki[j - 1]
        onceki = simdiki

    return onceki[n]


def rouge_l_hesapla(referans_kelimeler, tahmin_kelimeler):
    """ROUGE-L (LCS tabanlı F1 skoru) hesaplar."""
    if not referans_kelimeler or not tahmin_kelimeler:
        return 0.0

    lcs = en_uzun_ortak_altdizi_uzunlugu(referans_kelimeler, tahmin_kelimeler)
    recall = lcs / min(len(referans_kelimeler), 75)
    precision = lcs / min(len(tahmin_kelimeler), 75)

    if recall + precision == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def baseline_veri_setini_degerlendir(model, veri_listesi, veri_adi="Test"):
    """TF-IDF Baseline modeli için BLEU ve ROUGE metriklerini hesaplar."""
    print(f"[Baseline] {veri_adi} seti ({len(veri_listesi)} örnek) üzerinde tahmin yapılıyor...")
    temiz_sorular = [k["clean_input"] for k in veri_listesi]
    indeksler, benzerlik_skorlari = model.toplu_tahmin(temiz_sorular)

    bleu1_list, bleu2_list, bleu4_list = [], [], []
    rouge1_list, rouge2_list, rougel_list = [], [], []
    detayli_sonuclar = []

    for i, kayit in enumerate(veri_listesi):
        en_iyi_idx = indeksler[i]
        benzerlik = benzerlik_skorlari[i]

        ref_kelimeler = kayit["clean_output"].split()
        tahmin_kelimeler = model.egitim_temiz_cevaplari[en_iyi_idx].split()

        b1 = bleu_hesapla(ref_kelimeler, tahmin_kelimeler, max_n=1)
        b2 = bleu_hesapla(ref_kelimeler, tahmin_kelimeler, max_n=2)
        b4 = bleu_hesapla(ref_kelimeler, tahmin_kelimeler, max_n=4)

        r1 = rouge_n_hesapla(ref_kelimeler, tahmin_kelimeler, n=1)
        r2 = rouge_n_hesapla(ref_kelimeler, tahmin_kelimeler, n=2)
        rl = rouge_l_hesapla(ref_kelimeler, tahmin_kelimeler)

        bleu1_list.append(b1)
        bleu2_list.append(b2)
        bleu4_list.append(b4)
        rouge1_list.append(r1)
        rouge2_list.append(r2)
        rougel_list.append(rl)

        detayli_sonuclar.append({
            "test_sorusu": kayit["input"],
            "gercek_cevap": kayit["output"],
            "eslesen_egitim_sorusu": model.egitim_sorulari[en_iyi_idx],
            "tahmin_cevap": model.egitim_cevaplari[en_iyi_idx],
            "kosinus_benzerligi": benzerlik,
            "bleu1": b1,
            "rouge1": r1,
            "rougel": rl,
        })

    n = len(veri_listesi)
    ozet_metrikler = {
        "BLEU-1": (sum(bleu1_list) / n) * 100,
        "BLEU-2": (sum(bleu2_list) / n) * 100,
        "BLEU-4": (sum(bleu4_list) / n) * 100,
        "ROUGE-1": (sum(rouge1_list) / n) * 100,
        "ROUGE-2": (sum(rouge2_list) / n) * 100,
        "ROUGE-L": (sum(rougel_list) / n) * 100,
        "Ortalama Kosinüs Benzerliği": (sum(benzerlik_skorlari) / n) * 100,
    }
    return ozet_metrikler, detayli_sonuclar


@torch.no_grad()
def seq2seq_perplexity_hesapla(model, veri_listesi, tokenizer, device="cpu"):
    """Seq2Seq Transformer modelinin veri seti üzerindeki Cross-Entropy Loss ve Perplexity (PPL) değerini hesaplar."""
    model.eval()
    dataset = DiyalogSeq2SeqDataset(veri_listesi, tokenizer, max_input_len=32, max_output_len=36)
    loader = DataLoader(dataset, batch_size=128, shuffle=False, collate_fn=lambda b: dinamik_pad_collate(b, tokenizer.PAD_ID))

    toplam_loss = 0.0
    toplam_token = 0
    for src, tgt_in, tgt_out in loader:
        src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
        loss, gecerli = model.forward_loss(src, tgt_in, tgt_out)
        toplam_loss += loss.item() * gecerli
        toplam_token += gecerli

    ort_loss = toplam_loss / max(1, toplam_token)
    ppl = math.exp(min(ort_loss, 20.0))
    return ort_loss, ppl


def seq2seq_veri_setini_degerlendir(model, tokenizer, veri_listesi, veri_adi="Test", device="cpu"):
    """
    Seq2Seq Transformer modeli için Perplexity (PPL), BLEU-1/2/4 ve ROUGE-1/2/L
    metriklerini ve nitel örnek üretimleri hesaplar.
    """
    print(f"[Seq2Seq Transformer] {veri_adi} seti ({len(veri_listesi)} örnek) üzerinde değerlendirme yapılıyor...")
    ort_loss, ppl = seq2seq_perplexity_hesapla(model, veri_listesi, tokenizer, device=device)

    sorular = [k["clean_input"] for k in veri_listesi]
    uretilen_cevaplar = model.toplu_uret(
        sorular,
        tokenizer,
        batch_boyutu=160,
        max_input_len=32,
        max_output_len=26,
        repetition_penalty=1.25,
        device=device,
    )

    bleu1_list, bleu2_list, bleu4_list = [], [], []
    rouge1_list, rouge2_list, rougel_list = [], [], []
    detayli_sonuclar = []

    for i, kayit in enumerate(veri_listesi):
        ref_kelimeler = kayit["clean_output"].split()
        tahmin_kelimeler = uretilen_cevaplar[i].split()

        b1 = bleu_hesapla(ref_kelimeler, tahmin_kelimeler, max_n=1)
        b2 = bleu_hesapla(ref_kelimeler, tahmin_kelimeler, max_n=2)
        b4 = bleu_hesapla(ref_kelimeler, tahmin_kelimeler, max_n=4)

        r1 = rouge_n_hesapla(ref_kelimeler, tahmin_kelimeler, n=1)
        r2 = rouge_n_hesapla(ref_kelimeler, tahmin_kelimeler, n=2)
        rl = rouge_l_hesapla(ref_kelimeler, tahmin_kelimeler)

        bleu1_list.append(b1)
        bleu2_list.append(b2)
        bleu4_list.append(b4)
        rouge1_list.append(r1)
        rouge2_list.append(r2)
        rougel_list.append(rl)

        detayli_sonuclar.append({
            "test_sorusu": kayit["input"],
            "gercek_cevap": kayit["output"],
            "gercek_temiz": kayit["clean_output"],
            "tahmin_cevap": uretilen_cevaplar[i],
            "bleu1": b1,
            "rouge1": r1,
            "rougel": rl,
        })

    n = len(veri_listesi)
    ozet_metrikler = {
        "BLEU-1": (sum(bleu1_list) / n) * 100,
        "BLEU-2": (sum(bleu2_list) / n) * 100,
        "BLEU-4": (sum(bleu4_list) / n) * 100,
        "ROUGE-1": (sum(rouge1_list) / n) * 100,
        "ROUGE-2": (sum(rouge2_list) / n) * 100,
        "ROUGE-L": (sum(rougel_list) / n) * 100,
        "Cross-Entropy Loss": ort_loss,
        "Perplexity (PPL)": ppl,
    }
    return ozet_metrikler, detayli_sonuclar


def karsilastirma_grafigi_ciz(base_test, seq_test, sonuc_klasoru):
    """TF-IDF Baseline ve İlk Seq2Seq Transformer modellerinin metriklerini yan yana görselleştirir."""
    try:
        import numpy as np
        import matplotlib.pyplot as plt

        metrik_adlari = ["BLEU-1", "BLEU-2", "BLEU-4", "ROUGE-1", "ROUGE-2", "ROUGE-L"]
        base_degerler = [base_test[m] for m in metrik_adlari]
        seq_degerler = [seq_test[m] for m in metrik_adlari]

        x = np.arange(len(metrik_adlari))
        genislik = 0.36

        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        bar1 = ax.bar(x - genislik / 2, base_degerler, genislik, label="TF-IDF Retrieval Baseline", color="#64748b", edgecolor="black")
        bar2 = ax.bar(x + genislik / 2, seq_degerler, genislik, label="Seq2Seq Transformer (Initial DL Model)", color="#2563eb", edgecolor="black")

        ax.set_ylabel("Skor (%)")
        ax.set_title("Test Seti Performans Karşılaştırması: TF-IDF Baseline vs. Seq2Seq Transformer")
        ax.set_xticks(x)
        ax.set_xticklabels(metrik_adlari)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.legend()

        for bar in list(bar1) + list(bar2):
            yukseklik = bar.get_height()
            ax.annotate(
                f"%{yukseklik:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, yukseklik),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

        plt.tight_layout()
        grafik_yolu = os.path.join(sonuc_klasoru, "model_karsilastirma_grafigi.png")
        plt.savefig(grafik_yolu, dpi=150)
        plt.close()
        print(f"Karşılaştırma grafiği kaydedildi: {grafik_yolu}")
    except ImportError:
        pass


def hata_analizi_kaydet(base_detaylar, seq_detaylar, dosya_yolu, seq_ornek_yolu):
    """
    5 doğru ve 5 hatalı örneği ve Seq2Seq nitel yanıt analizini kaydeder.
    """
    sirali = sorted(
        base_detaylar,
        key=lambda x: (x["rouge1"] + x["kosinus_benzerligi"]) / 2,
        reverse=True,
    )

    en_iyi_5 = sirali[:5]
    en_kotu_5 = [x for x in reversed(sirali) if x["kosinus_benzerligi"] > 0.05][:5]

    metin = "=== ZORUNLU HATA ANALİZİ (ERROR ANALYSIS): 5 DOĞRU VE 5 HATALI ÖRNEK ===\n\n"
    metin += "------------------------------------------------------------------------\n"
    metin += "BÖLÜM A: BAŞARILI / DOĞRU YANITLANAN 5 ÖRNEK\n"
    metin += "------------------------------------------------------------------------\n"

    for idx, ornek in enumerate(en_iyi_5, 1):
        metin += (
            f"\n[Doğru Örnek #{idx}]\n"
            f"- Test Sorusu            : {ornek['test_sorusu']}\n"
            f"- Eşleşen Eğitim Sorusu  : {ornek['eslesen_egitim_sorusu']}\n"
            f"- Kosinüs Benzerliği     : %{ornek['kosinus_benzerligi']*100:.2f} | ROUGE-1: %{ornek['rouge1']*100:.2f}\n"
            f"- Gerçek Cevap (Özet)    : {ornek['gercek_cevap'][:220]}...\n"
            f"- Modelin Cevabı (Özet)  : {ornek['tahmin_cevap'][:220]}...\n"
        )

    metin += "\n\n------------------------------------------------------------------------\n"
    metin += "BÖLÜM B: HATALI / Yetersiz YANITLANAN 5 ÖRNEK VE HATA NEDENLERİ\n"
    metin += "------------------------------------------------------------------------\n"

    for idx, ornek in enumerate(en_kotu_5, 1):
        metin += (
            f"\n[Hatalı Örnek #{idx}]\n"
            f"- Test Sorusu            : {ornek['test_sorusu']}\n"
            f"- Eşleşen Eğitim Sorusu  : {ornek['eslesen_egitim_sorusu']}\n"
            f"- Kosinüs Benzerliği     : %{ornek['kosinus_benzerligi']*100:.2f} | ROUGE-1: %{ornek['rouge1']*100:.2f}\n"
            f"- Gerçek Cevap (Özet)    : {ornek['gercek_cevap'][:220]}...\n"
            f"- Modelin Cevabı (Özet)  : {ornek['tahmin_cevap'][:220]}...\n"
            f"- Hata Analizi Yorumu    : TF-IDF modeli anlamsal (semantik) bağlamı bilmediği için sadece yüzeysel kelime/ek eşleşmesine bakarak farklı bağlamdaki bir sorunun cevabını getirmiştir.\n"
        )

    with open(dosya_yolu, "w", encoding="utf-8") as f:
        f.write(metin)

    if seq_detaylar:
        seq_sirali = sorted(seq_detaylar, key=lambda x: x["rouge1"], reverse=True)
        seq_iyi = seq_sirali[:5]
        seq_hatali = [x for x in reversed(seq_sirali) if len(x["tahmin_cevap"].split()) >= 2][:5]

        seq_metin = "=== SEQ2SEQ TRANSFORMER NİTEL ÜRETİM VE HATA ANALİZİ ===\n\n"
        seq_metin += "1. BAŞARILI / YÜKSEK ÖRTÜŞMELİ 5 ÜRETİM ÖRNEĞİ:\n"
        for idx, orn in enumerate(seq_iyi, 1):
            seq_metin += (
                f"\n[Seq2Seq Başarılı #{idx}] (ROUGE-1: %{orn['rouge1']*100:.2f} | BLEU-1: %{orn['bleu1']*100:.2f})\n"
                f"- Soru             : {orn['test_sorusu']}\n"
                f"- Referans Cevap   : {orn['gercek_cevap'][:200]}\n"
                f"- Üretilen Cevap   : {orn['tahmin_cevap']}\n"
            )

        seq_metin += "\n\n2. KARŞILAŞILAN ZORLUKLAR / HATALI ÜRETİM ÖRNEKLERİ (HALÜSİNASYON & GENELLEME):\n"
        for idx, orn in enumerate(seq_hatali, 1):
            seq_metin += (
                f"\n[Seq2Seq Hatalı #{idx}] (ROUGE-1: %{orn['rouge1']*100:.2f})\n"
                f"- Soru             : {orn['test_sorusu']}\n"
                f"- Referans Cevap   : {orn['gercek_cevap'][:200]}\n"
                f"- Üretilen Cevap   : {orn['tahmin_cevap']}\n"
                f"- Hata Nedeni      : Sıfırdan eğitilen hafif Seq2Seq modelinin spesifik ansiklopedik bilgi gerektiren sorularda genel/yaygın Türkçe kalıplar üretmesi (bilgi halüsinasyonu).\n"
            )

        with open(seq_ornek_yolu, "w", encoding="utf-8") as f:
            f.write(seq_metin)


def ana_degerlendirme():
    parser = argparse.ArgumentParser(description="Türkçe Diyalog Ajanı Değerlendirme Betiği")
    parser.add_argument("--model", choices=["all", "baseline", "seq2seq"], default="all")
    args = parser.parse_args()

    proje_dizini = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    veri_klasoru = os.path.join(proje_dizini, "data")
    model_klasoru = os.path.join(proje_dizini, "models")
    sonuc_klasoru = os.path.join(proje_dizini, "results")
    os.makedirs(sonuc_klasoru, exist_ok=True)

    with open(os.path.join(veri_klasoru, "val.json"), "r", encoding="utf-8") as f:
        val_veri = json.load(f)
    with open(os.path.join(veri_klasoru, "test.json"), "r", encoding="utf-8") as f:
        test_veri = json.load(f)

    base_val, base_test, base_detaylar = None, None, []
    seq_val, seq_test, seq_detaylar = None, None, []

    if args.model in ("all", "baseline"):
        base_yolu = os.path.join(model_klasoru, "tfidf_baseline.pkl")
        if os.path.exists(base_yolu):
            base_model = TfidfRetrievalBaseline.yukle(base_yolu)
            base_val, _ = baseline_veri_setini_degerlendir(base_model, val_veri, "Doğrulama (Validation)")
            base_test, base_detaylar = baseline_veri_setini_degerlendir(base_model, test_veri, "Test")

            rapor = "=== TF-IDF + KOSİNÜS BENZERLİĞİ BASELINE MODEL SONUÇLARI ===\n\n"
            rapor += "1. Doğrulama (Validation) Seti Metrikleri (%):\n"
            for k, v in base_val.items():
                rapor += f"   - {k:<28}: %{v:.2f}\n"
            rapor += "\n2. Test Seti Nihai Metrikleri (%):\n"
            for k, v in base_test.items():
                rapor += f"   - {k:<28}: %{v:.2f}\n"
            rapor += (
                "\nNot: Perplexity (PPL) metriği olasılıksal dil modellerine (Transformer vb.) özgüdür;\n"
                "TF-IDF bilgi getirme (retrieval) modeli kelime olasılık dağılımı üretmediği için PPL hesaplanmaz.\n"
            )
            with open(os.path.join(sonuc_klasoru, "baseline_metrikler.txt"), "w", encoding="utf-8") as f:
                f.write(rapor)
            print("\n" + rapor)

    if args.model in ("all", "seq2seq"):
        seq_yolu = os.path.join(model_klasoru, "seq2seq_transformer.pt")
        tok_yolu = os.path.join(model_klasoru, "bpe_tokenizer.json")
        if os.path.exists(seq_yolu) and os.path.exists(tok_yolu):
            if not torch.cuda.is_available():
                torch.set_num_threads(os.cpu_count() or 8)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            tokenizer = SubwordBPETokenizer.yukle(tok_yolu)
            seq_model, ekstra = Seq2SeqTransformer.yukle(seq_yolu, device=device)

            seq_val, _ = seq2seq_veri_setini_degerlendir(seq_model, tokenizer, val_veri, "Doğrulama (Validation)", device=device)
            seq_test, seq_detaylar = seq2seq_veri_setini_degerlendir(seq_model, tokenizer, test_veri, "Test", device=device)

            seq_rapor = "=== SEQ2SEQ TRANSFORMER (INITIAL DL MODEL) SONUÇLARI ===\n\n"
            seq_rapor += f"Eğitilebilir Parametre Sayısı : {seq_model.parametre_sayisi():,}\n"
            seq_rapor += f"En İyi Doğrulama Epochu       : {ekstra.get('best_epoch', '-')}\n\n"
            seq_rapor += "1. Doğrulama (Validation) Seti Metrikleri:\n"
            for k, v in seq_val.items():
                birim = "" if "Loss" in k or "PPL" in k else "%"
                seq_rapor += f"   - {k:<28}: {birim}{v:.2f}\n"
            seq_rapor += "\n2. Test Seti Nihai Metrikleri:\n"
            for k, v in seq_test.items():
                birim = "" if "Loss" in k or "PPL" in k else "%"
                seq_rapor += f"   - {k:<28}: {birim}{v:.2f}\n"

            with open(os.path.join(sonuc_klasoru, "seq2seq_metrikler.txt"), "w", encoding="utf-8") as f:
                f.write(seq_rapor)
            print("\n" + seq_rapor)

    if base_test and seq_test:
        karsilastirma_grafigi_ciz(base_test, seq_test, sonuc_klasoru)
        kars_metin = (
            "=== MODEL KARŞILAŞTIRMA TABLOSU (TEST SETİ) ===\n"
            f"{'Metrik':<22} | {'TF-IDF Baseline':<18} | {'Seq2Seq Transformer':<20}\n"
            + "-" * 66 + "\n"
        )
        for m in ["BLEU-1", "BLEU-2", "BLEU-4", "ROUGE-1", "ROUGE-2", "ROUGE-L"]:
            kars_metin += f"{m:<22} | %{base_test[m]:<17.2f} | %{seq_test[m]:<19.2f}\n"
        kars_metin += f"{'Perplexity (PPL)':<22} | {'Hesaplanamaz (N/A)':<18} | {seq_test['Perplexity (PPL)']:<20.2f}\n"

        with open(os.path.join(sonuc_klasoru, "model_karsilastirma_tablosu.txt"), "w", encoding="utf-8") as f:
            f.write(kars_metin)
        print("\n" + kars_metin)

    if base_detaylar:
        hata_analizi_kaydet(
            base_detaylar,
            seq_detaylar,
            os.path.join(sonuc_klasoru, "hata_analizi_ornekleri.txt"),
            os.path.join(sonuc_klasoru, "seq2seq_ornek_cevaplar.txt"),
        )


if __name__ == "__main__":
    ana_degerlendirme()
