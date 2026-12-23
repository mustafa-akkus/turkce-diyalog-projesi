"""
Türkçe Diyalog Ajanı — 3 Modelli Karşılaştırmalı Çıkarım ve Canlı Sohbet Betiği.

Desteklenen Modeller:
- Model A (baseline / model_a) : TF-IDF + Kosinüs Benzerliği Bilgi Getirme (Baseline)
- Model B (seq2seq  / model_b) : Sıfırdan Seq2Seq Encoder-Decoder Transformer (2.2M)
- Model C (gpt2     / model_c) : Turkish-GPT2-Medium PEFT/LoRA İnce Ayarı (355M)
- compare                      : Her üç modelin yanıtını aynı soru için yan yana gösterir
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset_gpt2 import (  # noqa: E402
    DATA_DIR,
    DEFAULT_MODEL_NAME,
    MODEL_C_BEST_DIR,
    MODELS_DIR,
    load_gpt2_tokenizer,
)
from evaluate_gpt2 import (  # noqa: E402
    generate_single_gpt2_answer,
    load_gpt2_for_inference,
)
from model import Seq2SeqTransformer, TfidfRetrievalBaseline  # noqa: E402
from preprocessing import SubwordBPETokenizer  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")


def load_model_a_baseline(base_pkl: Path):
    """Model A (TF-IDF Baseline) yükler; sürüm farkı varsa train.json üzerinden hızlıca yeniden kurar."""
    if base_pkl.exists():
        try:
            return TfidfRetrievalBaseline.yukle(str(base_pkl))
        except Exception as exc:
            print(f"[Bilgi] tfidf_baseline.pkl mevcut ortam için yeniden oluşturuluyor ({exc})...")

    train_json = DATA_DIR / "train.json"
    if train_json.exists():
        with train_json.open("r", encoding="utf-8") as f:
            train_records = json.load(f)
        baseline = TfidfRetrievalBaseline(ngram_range=(1, 2), max_features=25000)
        baseline.fit(train_records)
        return baseline
    return None


def ornek_sorulari_test_et(
    model_a,
    model_b,
    bpe_tokenizer,
    model_c,
    gpt2_tokenizer,
    device="cpu",
):
    """Komut satırından hızlı test için örnek soruları aktif tüm modellerle çalıştırır."""
    ornek_sorular = [
        "17. Osmanlı padişahı kimdir?",
        "İngilizce öğreniyorum ama konuşmaya utanıyorum ne yapmalıyım?",
        "Evden çalışırken odaklanmak için ne önerirsin?",
        "Nazım Hikmet kimdir?",
        "Anksiyete ve stresle nasıl başa çıkabilirim?",
    ]
    print("\n" + "=" * 80)
    print("  3 MODELLİ ÖRNEK SORU - CEVAP KARŞILAŞTIRMALI DEMO TESTİ")
    print("=" * 80)
    for soru in ornek_sorular:
        print("-" * 80)
        print(f"Kullanıcı Sorusu : {soru}")

        if model_a is not None:
            b_sonuc = model_a.cevap_bul(soru)
            ozet = b_sonuc["tahmin_cevap"]
            if len(ozet) > 220:
                ozet = ozet[:220] + "..."
            print(
                f"\n[Model A — TF-IDF Baseline] (Kosinüs Benzerliği: %{b_sonuc['benzerlik_skoru'] * 100:.2f})"
            )
            print(f"    Eşleşen Soru : {b_sonuc['eslesen_egitim_sorusu']}")
            print(f"    Yanıt        : {ozet}")

        if model_b is not None and bpe_tokenizer is not None:
            s_sonuc = model_b.cevap_uret(soru, bpe_tokenizer, device=device)
            print(
                f"\n[Model B — Sıfırdan Seq2Seq Transformer] "
                f"(Üretilen Alt-Kelime: {s_sonuc['uretilen_token_sayisi']})"
            )
            print(f"    Üretilen Yanıt: {s_sonuc['tahmin_cevap']}")

        if model_c is not None and gpt2_tokenizer is not None:
            c_sonuc = generate_single_gpt2_answer(
                model=model_c,
                tokenizer=gpt2_tokenizer,
                question=soru,
                device=torch.device(device),
            )
            print(
                f"\n[Model C — Turkish-GPT2-Medium LoRA] "
                f"(Üretilen Alt-Kelime: {c_sonuc['uretilen_token_sayisi']})"
            )
            print(f"    Üretilen Yanıt: {c_sonuc['tahmin_cevap']}")
        print()


def canli_sohbet(
    model_a,
    model_b,
    bpe_tokenizer,
    model_c,
    gpt2_tokenizer,
    secim="compare",
    device="cpu",
):
    """Kullanıcının terminalden 3 modelle karşılaştırmalı soru sorabileceği interaktif döngü."""
    print("\n" + "=" * 80)
    print("  TÜRKÇE DİYALOG AJANI (MODEL A: TF-IDF | MODEL B: SEQ2SEQ | MODEL C: GPT-2 LoRA)")
    print("  Çıkmak için 'q' veya 'çıkış' yazabilirsiniz.")
    print("=" * 80)

    run_a = secim in ("compare", "baseline", "model_a")
    run_b = secim in ("compare", "seq2seq", "model_b")
    run_c = secim in ("compare", "gpt2", "model_c")

    while True:
        try:
            soru = input("\nSiz: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSohbet sonlandırıldı.")
            break

        if not soru:
            continue
        if soru.lower() in ["q", "quit", "exit", "çıkış", "cikis"]:
            print("Sohbet sonlandırıldı. İyi çalışmalar!")
            break

        if run_a and model_a is not None:
            sonuc = model_a.cevap_bul(soru)
            print(
                f"\n[Model A — TF-IDF Baseline | Eşleşen: '{sonuc['eslesen_egitim_sorusu']}' | "
                f"Benzerlik: %{sonuc['benzerlik_skoru'] * 100:.1f}]"
            )
            print(f"Model A : {sonuc['tahmin_cevap']}")

        if run_b and model_b is not None and bpe_tokenizer is not None:
            s_sonuc = model_b.cevap_uret(soru, bpe_tokenizer, device=device)
            print("\n[Model B — Sıfırdan Seq2Seq Transformer]")
            print(f"Model B : {s_sonuc['tahmin_cevap']}")

        if run_c and model_c is not None and gpt2_tokenizer is not None:
            c_sonuc = generate_single_gpt2_answer(
                model=model_c,
                tokenizer=gpt2_tokenizer,
                question=soru,
                device=torch.device(device),
            )
            print("\n[Model C — Turkish-GPT2-Medium (LoRA Fine-Tuning)]")
            print(f"Model C : {c_sonuc['tahmin_cevap']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Türkçe Diyalog Ajanı 3 Modelli Çıkarım / Sohbet Betiği")
    parser.add_argument("--demo", action="store_true", help="Örnek sorularla 3 modelli hızlı demo testi")
    parser.add_argument(
        "--model",
        choices=["compare", "baseline", "seq2seq", "gpt2", "model_a", "model_b", "model_c"],
        default="compare",
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        default=str(MODEL_C_BEST_DIR),
        help="Model C LoRA adaptör klasörü",
    )
    parser.add_argument(
        "--allow_zeroshot_c",
        action="store_true",
        help="Model C LoRA eğitimi henüz yoksa temel GPT-2 modelini zero-shot yükler",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    need_a = args.model in ("compare", "baseline", "model_a")
    need_b = args.model in ("compare", "seq2seq", "model_b")
    need_c = args.model in ("compare", "gpt2", "model_c")

    model_a = load_model_a_baseline(MODELS_DIR / "tfidf_baseline.pkl") if need_a else None

    model_b, bpe_tokenizer = None, None
    seq_yolu = MODELS_DIR / "seq2seq_transformer.pt"
    tok_yolu = MODELS_DIR / "bpe_tokenizer.json"
    if need_b and seq_yolu.exists() and tok_yolu.exists():
        bpe_tokenizer = SubwordBPETokenizer.yukle(str(tok_yolu))
        model_b, _ = Seq2SeqTransformer.yukle(str(seq_yolu), device=device)

    model_c, gpt2_tokenizer = None, None
    adapter_dir = Path(args.adapter_path)
    if need_c:
        if (adapter_dir / "adapter_config.json").exists():
            tok_src = str(adapter_dir) if (adapter_dir / "tokenizer_config.json").exists() else DEFAULT_MODEL_NAME
            gpt2_tokenizer = load_gpt2_tokenizer(tok_src, padding_side="right")
            model_c, _, _, _ = load_gpt2_for_inference(
                base_model_name=DEFAULT_MODEL_NAME,
                adapter_path=adapter_dir,
                zero_shot=False,
            )
        elif args.allow_zeroshot_c or args.model in ("gpt2", "model_c"):
            gpt2_tokenizer = load_gpt2_tokenizer(DEFAULT_MODEL_NAME, padding_side="right")
            model_c, _, _, _ = load_gpt2_for_inference(
                base_model_name=DEFAULT_MODEL_NAME,
                adapter_path=None,
                zero_shot=True,
            )
        else:
            print(
                f"[Bilgi] Model C LoRA ağırlıkları henüz '{adapter_dir}' içinde bulunamadı. "
                f"(Eğitim tamamlandığında otomatik yüklenecektir.)"
            )

    if model_a is None and model_b is None and model_c is None:
        print("Yüklenecek eğitilmiş model bulunamadı! Lütfen önce eğitim betiklerini çalıştırın.")
        sys.exit(1)

    if args.demo:
        ornek_sorulari_test_et(
            model_a=model_a,
            model_b=model_b,
            bpe_tokenizer=bpe_tokenizer,
            model_c=model_c,
            gpt2_tokenizer=gpt2_tokenizer,
            device=device,
        )
    else:
        canli_sohbet(
            model_a=model_a,
            model_b=model_b,
            bpe_tokenizer=bpe_tokenizer,
            model_c=model_c,
            gpt2_tokenizer=gpt2_tokenizer,
            secim=args.model,
            device=device,
        )
