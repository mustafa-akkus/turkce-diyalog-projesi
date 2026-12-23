import os
import sys
import time
import math
import json
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from preprocessing import (
    RANDOM_SEED,
    veri_yukle_ve_bol,
    bpe_egit_ve_analiz_et,
    eda_yap,
    SubwordBPETokenizer,
)
from model import TfidfRetrievalBaseline, Seq2SeqTransformer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def tohum_sabitle(seed=RANDOM_SEED):
    """Tekrarlanabilirlik (Reproducibility) için tüm rastgelelik kaynaklarını sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DiyalogSeq2SeqDataset(Dataset):
    """
    Soru (input) ve Cevap (output) çiftlerini BPE alt-kelime ID dizilerine
    dönüştüren PyTorch Veri Seti sınıfı.
    """

    def __init__(self, veri_listesi, tokenizer, max_input_len=32, max_output_len=36):
        self.ornekler = []
        for kayit in veri_listesi:
            src_ids = tokenizer.encode(kayit["clean_input"], max_len=max_input_len, add_special_tokens=True)
            tgt_ids = tokenizer.encode(kayit["clean_output"], max_len=max_output_len, add_special_tokens=True)
            if len(src_ids) >= 2 and len(tgt_ids) >= 3:
                self.ornekler.append((src_ids, tgt_ids))

    def __len__(self):
        return len(self.ornekler)

    def __getitem__(self, idx):
        return self.ornekler[idx]


def dinamik_pad_collate(batch, pad_id=0):
    """
    Mini-batch içindeki en uzun cümleye göre dinamik dolgulama (Dynamic Padding) yapar.
    """
    src_list, tgt_list = zip(*batch)
    max_src = max(len(s) for s in src_list)
    max_tgt = max(len(t) for t in tgt_list)

    src_padded = [s + [pad_id] * (max_src - len(s)) for s in src_list]
    tgt_padded = [t + [pad_id] * (max_tgt - len(t)) for t in tgt_list]

    src_tensor = torch.tensor(src_padded, dtype=torch.long)
    tgt_tensor = torch.tensor(tgt_padded, dtype=torch.long)

    tgt_input = tgt_tensor[:, :-1]
    tgt_target = tgt_tensor[:, 1:]

    return src_tensor, tgt_input, tgt_target


def kovalanmis_batchler_olustur(ornekler, batch_size, pad_id=0, karistir=True):
    """
    Uzunluk Kovalaması (Length Bucketing):
    1. Benzer uzunluktaki cümleleri aynı mini-batch içine yerleştirerek <pad> oranını en aza indirir.
    2. Oluşturulan mini-batch listesini her epoch başında rastgele karıştırarak (shuffle)
       modelin kısa ve uzun cümleleri dengeli biçimde öğrenmesini sağlar.
    """
    kopya = list(ornekler)
    if karistir:
        random.shuffle(kopya)
    # 1024'lük havuzlar içinde hedef uzunluğa göre sırala
    havuz_boyutu = batch_size * 12
    sirali = []
    for i in range(0, len(kopya), havuz_boyutu):
        havuz = kopya[i : i + havuz_boyutu]
        havuz.sort(key=lambda x: len(x[1]))
        sirali.extend(havuz)

    batchler = []
    for i in range(0, len(sirali), batch_size):
        dilim = sirali[i : i + batch_size]
        batchler.append(dinamik_pad_collate(dilim, pad_id=pad_id))

    if karistir:
        random.shuffle(batchler)
    return batchler


def baseline_egit(train_veri, model_klasoru):
    print("\n--- [A] TF-IDF + Kosinüs Benzerliği Baseline Modeli Eğitiliyor ---")
    baseline_model = TfidfRetrievalBaseline(ngram_range=(1, 2), max_features=25000)
    baseline_model.fit(train_veri)

    os.makedirs(model_klasoru, exist_ok=True)
    kayit_yolu = os.path.join(model_klasoru, "tfidf_baseline.pkl")
    baseline_model.kaydet(kayit_yolu)
    print(f"      Baseline modeli kaydedildi: {kayit_yolu}")
    return baseline_model


def egitim_grafiklerini_ciz(gecmis, sonuc_klasoru):
    """
    Yönerge Madde 11 (Training Analysis):
    Eğitim/Doğrulama Kaybı (Loss) ve Perplexity (PPL) grafiklerini çizer.
    """
    try:
        import matplotlib.pyplot as plt

        epochlar = [x["epoch"] for x in gecmis]
        train_loss = [x["train_loss"] for x in gecmis]
        val_loss = [x["val_loss"] for x in gecmis]
        train_ppl = [x["train_ppl"] for x in gecmis]
        val_ppl = [x["val_ppl"] for x in gecmis]

        en_iyi_idx = int(np.argmin(val_loss))
        en_iyi_epoch = epochlar[en_iyi_idx]

        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

        axes[0].plot(epochlar, train_loss, marker="o", linewidth=2.2, color="#2563eb", label="Eğitim Kaybı (Train Loss)")
        axes[0].plot(epochlar, val_loss, marker="s", linewidth=2.2, color="#dc2626", label="Doğrulama Kaybı (Val Loss)")
        axes[0].axvline(en_iyi_epoch, color="#059669", linestyle="--", alpha=0.8, label=f"En İyi Model (Epoch {en_iyi_epoch})")
        axes[0].set_title("Seq2Seq Transformer Eğitim ve Doğrulama Kaybı (Loss)")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Cross-Entropy Loss")
        axes[0].grid(True, linestyle=":", alpha=0.6)
        axes[0].legend()

        axes[1].plot(epochlar, train_ppl, marker="o", linewidth=2.2, color="#7c3aed", label="Eğitim Perplexity (Train PPL)")
        axes[1].plot(epochlar, val_ppl, marker="s", linewidth=2.2, color="#ea580c", label="Doğrulama Perplexity (Val PPL)")
        axes[1].axvline(en_iyi_epoch, color="#059669", linestyle="--", alpha=0.8, label=f"En İyi PPL: {val_ppl[en_iyi_idx]:.1f}")
        axes[1].set_title("Seq2Seq Transformer Perplexity (PPL) Değişimi")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Perplexity (exp(Loss))")
        axes[1].grid(True, linestyle=":", alpha=0.6)
        axes[1].legend()

        plt.tight_layout()
        grafik_yolu = os.path.join(sonuc_klasoru, "seq2seq_egitim_analizi.png")
        plt.savefig(grafik_yolu, dpi=150)
        plt.close()
        print(f"      Eğitim analizi grafikleri kaydedildi: {grafik_yolu}")
    except ImportError:
        pass


def seq2seq_egit(
    train_veri,
    val_veri,
    tokenizer,
    model_klasoru,
    sonuc_klasoru,
    epochs=10,
    batch_size=128,
    lr=1.2e-3,
    d_model=128,
    nhead=4,
    num_layers=2,
    dim_feedforward=256,
    dropout=0.15,
    max_input_len=32,
    max_output_len=36,
):
    print("\n--- [B] Seq2Seq Transformer (Encoder-Decoder) Modeli Eğitiliyor ---")
    tohum_sabitle(RANDOM_SEED)

    if not torch.cuda.is_available():
        cpu_cekirdek = os.cpu_count() or 8
        torch.set_num_threads(cpu_cekirdek)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"      Çalışma Cihazı (Device)    : {device} (CPU Threads: {torch.get_num_threads()})")

    train_dataset = DiyalogSeq2SeqDataset(train_veri, tokenizer, max_input_len, max_output_len)
    val_dataset = DiyalogSeq2SeqDataset(val_veri, tokenizer, max_input_len, max_output_len)
    tokenizer.kaydet(os.path.join(model_klasoru, "bpe_tokenizer.json"))
    val_batchler = kovalanmis_batchler_olustur(val_dataset.ornekler, batch_size, pad_id=tokenizer.PAD_ID, karistir=False)

    model = Seq2SeqTransformer(
        vocab_size=len(tokenizer.token2id),
        d_model=d_model,
        nhead=nhead,
        num_encoder_layers=num_layers,
        num_decoder_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        pad_id=tokenizer.PAD_ID,
    ).to(device)

    param_sayisi = model.parametre_sayisi()
    print(f"      Eğitilebilir Parametre     : {param_sayisi:,}")
    print(f"      Hiperparametreler          : d_model={d_model}, nhead={nhead}, layers={num_layers}+{num_layers}, ffn={dim_feedforward}, dropout={dropout}, batch={batch_size}, lr={lr}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.08)

    gecmis = []
    en_iyi_val_loss = float("inf")
    os.makedirs(model_klasoru, exist_ok=True)
    os.makedirs(sonuc_klasoru, exist_ok=True)
    kayit_yolu = os.path.join(model_klasoru, "seq2seq_transformer.pt")

    baslangic_zamani = time.time()

    for epoch in range(1, epochs + 1):
        ep_bas = time.time()
        model.train()
        toplam_train_loss = 0.0
        toplam_train_tokens = 0

        train_batchler = kovalanmis_batchler_olustur(train_dataset.ornekler, batch_size, pad_id=tokenizer.PAD_ID, karistir=True)

        for src, tgt_in, tgt_out in train_batchler:
            src = src.to(device)
            tgt_in = tgt_in.to(device)
            tgt_out = tgt_out.to(device)

            optimizer.zero_grad()
            loss, gecerli_token = model.forward_loss(src, tgt_in, tgt_out)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            toplam_train_loss += loss.item() * gecerli_token
            toplam_train_tokens += gecerli_token

        scheduler.step()
        ort_train_loss = toplam_train_loss / max(1, toplam_train_tokens)
        train_ppl = math.exp(min(ort_train_loss, 20.0))

        # Doğrulama (Validation) Aşaması
        model.eval()
        toplam_val_loss = 0.0
        toplam_val_tokens = 0
        with torch.no_grad():
            for src, tgt_in, tgt_out in val_batchler:
                src = src.to(device)
                tgt_in = tgt_in.to(device)
                tgt_out = tgt_out.to(device)

                loss, gecerli_token = model.forward_loss(src, tgt_in, tgt_out)
                toplam_val_loss += loss.item() * gecerli_token
                toplam_val_tokens += gecerli_token

        ort_val_loss = toplam_val_loss / max(1, toplam_val_tokens)
        val_ppl = math.exp(min(ort_val_loss, 20.0))
        sure = time.time() - ep_bas
        guncel_lr = optimizer.param_groups[0]["lr"]

        gecmis.append({
            "epoch": epoch,
            "train_loss": round(ort_train_loss, 4),
            "val_loss": round(ort_val_loss, 4),
            "train_ppl": round(train_ppl, 2),
            "val_ppl": round(val_ppl, 2),
            "lr": round(guncel_lr, 6),
            "epoch_time_sec": round(sure, 2),
        })

        en_iyi_isaret = ""
        if ort_val_loss < en_iyi_val_loss:
            en_iyi_val_loss = ort_val_loss
            model.kaydet(
                kayit_yolu,
                ekstra_bilgi={
                    "best_epoch": epoch,
                    "best_val_loss": ort_val_loss,
                    "best_val_ppl": val_ppl,
                    "param_count": param_sayisi,
                    "history": gecmis,
                },
            )
            en_iyi_isaret = " [*En İyi*]"

        print(
            f"      Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {ort_train_loss:.4f} (PPL: {train_ppl:6.1f}) | "
            f"Val Loss: {ort_val_loss:.4f} (PPL: {val_ppl:6.1f}) | "
            f"Süre: {sure:.1f}s{en_iyi_isaret}",
            flush=True,
        )

    toplam_sure = time.time() - baslangic_zamani
    print(f"      Seq2Seq eğitimi tamamlandı ({toplam_sure:.1f} saniye). En iyi model: {kayit_yolu}")

    gecmis_yolu = os.path.join(sonuc_klasoru, "seq2seq_egitim_gecmisi.json")
    with open(gecmis_yolu, "w", encoding="utf-8") as f:
        json.dump(
            {
                "param_count": param_sayisi,
                "total_time_sec": round(toplam_sure, 2),
                "hyperparameters": {
                    "vocab_size": len(tokenizer.token2id),
                    "d_model": d_model,
                    "nhead": nhead,
                    "num_encoder_layers": num_layers,
                    "num_decoder_layers": num_layers,
                    "dim_feedforward": dim_feedforward,
                    "dropout": dropout,
                    "batch_size": batch_size,
                    "learning_rate": lr,
                    "epochs": epochs,
                    "max_input_len": max_input_len,
                    "max_output_len": max_output_len,
                    "optimizer": "AdamW (weight_decay=1e-4)",
                    "scheduler": "CosineAnnealingLR",
                },
                "epochs": gecmis,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    egitim_grafiklerini_ciz(gecmis, sonuc_klasoru)
    return model


def ana_egitim():
    parser = argparse.ArgumentParser(description="Türkçe Diyalog Ajanı Eğitim Betiği")
    parser.add_argument("--model", choices=["all", "baseline", "seq2seq"], default="all")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    args = parser.parse_args()

    proje_dizini = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    veri_klasoru = os.path.join(proje_dizini, "data")
    model_klasoru = os.path.join(proje_dizini, "models")
    sonuc_klasoru = os.path.join(proje_dizini, "results")

    train_yolu = os.path.join(veri_klasoru, "train.json")
    val_yolu = os.path.join(veri_klasoru, "val.json")
    tokenizer_yolu = os.path.join(model_klasoru, "bpe_tokenizer.json")

    if not os.path.exists(train_yolu) or not os.path.exists(tokenizer_yolu):
        print("Bölünmüş veri seti veya BPE Tokenizer bulunamadı, ön işleme başlatılıyor...")
        yerel_veri = os.path.join(veri_klasoru, "data.json")
        masaustu_veri = os.path.join(os.path.dirname(proje_dizini), "data.json")
        kaynak_yol = yerel_veri if os.path.exists(yerel_veri) else masaustu_veri

        train_veri, val_veri, test_veri = veri_yukle_ve_bol(kaynak_yol, veri_klasoru)
        tokenizer = bpe_egit_ve_analiz_et(train_veri, val_veri, test_veri, model_klasoru, sonuc_klasoru, vocab_size=6000)
        eda_yap(train_veri + val_veri + test_veri, sonuc_klasoru)
    else:
        with open(train_yolu, "r", encoding="utf-8") as f:
            train_veri = json.load(f)
        with open(val_yolu, "r", encoding="utf-8") as f:
            val_veri = json.load(f)
        tokenizer = SubwordBPETokenizer.yukle(tokenizer_yolu)

    if args.model in ("all", "baseline"):
        baseline_egit(train_veri, model_klasoru)

    if args.model in ("all", "seq2seq"):
        seq2seq_egit(
            train_veri=train_veri,
            val_veri=val_veri,
            tokenizer=tokenizer,
            model_klasoru=model_klasoru,
            sonuc_klasoru=sonuc_klasoru,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )


if __name__ == "__main__":
    ana_egitim()
