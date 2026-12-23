"""
Model C (ytu-ce-cosmos/turkish-gpt2-medium) Nihai Test Değerlendirme, Çıkarım (Decoding)
Ablasyonu, 3 Modelli Karşılaştırma (Model A vs. Model B vs. Model C) ve Hata Analizi Betiği.

Proje Model İsimlendirme Standardı:
- Model A : TF-IDF + Kosinüs Benzerliği (İstatistiksel Bilgi Getirme Baseline)
- Model B : Sıfırdan Seq2Seq Transformer (Üretken Encoder-Decoder, 2.2M Parametre)
- Model C : Turkish-GPT2-Medium LoRA (Önceden Eğitilmiş Decoder-Only Causal LM, 355M)

Üretilen Çıktılar (results/model_c/):
1. Test Cross-Entropy Loss, Test Perplexity (PPL = exp(Loss)), BLEU-1/2/4, ROUGE-1/2/L
   (src/evaluate.py ile %100 aynı Türkçe kelime normalizasyonu ve n-gram/LCS formülleri).
2. Model A + Model B + Model C karşılaştırma tabloları (.md, .txt, .csv) ve 300 DPI sütun
   grafiği (results/model_c/model_comparison_3way.png).
3. Decoding & Zero-Shot ablasyon kayıtları (--num_beams, --repetition_penalty, --zero_shot
   -> results/experiments_model_c.csv).
4. Zorunlu Hata Analizi (Yönerge Madde 14):
   - results/model_c/error_analysis_all.csv (1.943 test örneğinin tamamı için 3 model tahmini)
   - results/model_c/top5_best_worst.json (En başarılı 5 doğru ve en başarısız 5 hatalı örnek)
   - results/model_c/hata_analizi_raporu_model_c.md (Otomatik hata nedeni sınıflandırmalı rapor)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset_gpt2 import (  # noqa: E402
    DATA_DIR,
    DEFAULT_MAX_SOURCE_LEN,
    DEFAULT_MAX_TARGET_LEN,
    DEFAULT_MODEL_NAME,
    MODEL_C_BEST_DIR,
    MODEL_C_RESULTS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    build_prompt_token_ids,
    clean_gpt2_text,
    create_test_dataloader,
    extract_answer_from_generated,
    load_gpt2_tokenizer,
    load_train_val_splits,
)
from evaluate import (  # noqa: E402
    baseline_veri_setini_degerlendir,
    bleu_hesapla,
    rouge_l_hesapla,
    rouge_n_hesapla,
    seq2seq_veri_setini_degerlendir,
)
from model import Seq2SeqTransformer, TfidfRetrievalBaseline  # noqa: E402
from preprocessing import SubwordBPETokenizer, metin_temizle  # noqa: E402
from train_gpt2 import (  # noqa: E402
    append_experiment_row,
    detect_compute_precision,
    evaluate_loss_and_ppl,
    set_reproducibility,
    str2bool,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_gpt2_for_inference(
    base_model_name: str = DEFAULT_MODEL_NAME,
    adapter_path: Optional[Path] = MODEL_C_BEST_DIR,
    zero_shot: bool = False,
    load_in_8bit: bool = False,
    attn_implementation: Optional[str] = None,
) -> Tuple[torch.nn.Module, torch.device, torch.dtype, Dict[str, Any]]:
    """
    Eğitilmiş PEFT/LoRA Model C adaptörünü (veya zero_shot=True ise ince ayarsız temel
    turkish-gpt2-medium modelini) çıkarım için yükler.
    """
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, precision_tag, _ = detect_compute_precision(load_in_8bit=load_in_8bit)
    use_8bit = bool(load_in_8bit and torch.cuda.is_available())

    model_kwargs: Dict[str, Any] = {}
    if attn_implementation is not None:
        model_kwargs["attn_implementation"] = attn_implementation

    import transformers as _tf

    _dtype_kw = "dtype" if int(_tf.__version__.split(".")[0]) >= 5 else "torch_dtype"
    if use_8bit:
        try:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            model_kwargs["device_map"] = "auto"
            model_kwargs[_dtype_kw] = amp_dtype
        except Exception as exc:
            print(f"[Bilgi] 8-bit çıkarım açılamadı ({exc}), {precision_tag} moduna geçiliyor.")
            use_8bit = False

    if not use_8bit:
        model_kwargs[_dtype_kw] = amp_dtype

    print(f"[Model C] Temel model yükleniyor: {base_model_name} (Hassasiyet={precision_tag})")
    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name, local_files_only=True, **model_kwargs
        )
    except Exception:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name, local_files_only=False, **model_kwargs
        )
    if not use_8bit and device.type == "cuda":
        base_model.to(device)

    train_meta: Dict[str, Any] = {}
    if not zero_shot and adapter_path is not None and (adapter_path / "adapter_config.json").exists():
        print(f"[Model C] LoRA adaptörü yükleniyor: {adapter_path}")
        model = PeftModel.from_pretrained(base_model, str(adapter_path))
        meta_file = adapter_path / "training_metadata.json"
        if meta_file.exists():
            with meta_file.open("r", encoding="utf-8") as f:
                train_meta = json.load(f)
    else:
        if not zero_shot and adapter_path is not None:
            print(
                f"[Uyarı] LoRA adaptörü bulunamadı ({adapter_path}); "
                f"Zero-Shot '{base_model_name}' ile devam ediliyor."
            )
        else:
            print(f"[Model C] Zero-Shot (İnce Ayarsız) '{base_model_name}' modu aktif.")
        model = base_model

    model.config.use_cache = True
    model.eval()
    return model, device, amp_dtype, train_meta


@torch.no_grad()
def generate_single_gpt2_answer(
    model: torch.nn.Module,
    tokenizer: Any,
    question: str,
    device: torch.device,
    max_source_len: int = DEFAULT_MAX_SOURCE_LEN,
    max_new_tokens: int = DEFAULT_MAX_TARGET_LEN,
    num_beams: int = 4,
    repetition_penalty: float = 1.2,
) -> Dict[str, Any]:
    """Tek bir kullanıcı sorusu için Model C yanıtını üretir (inference.py entegrasyonu için)."""
    model.eval()
    clean_q = clean_gpt2_text(question)
    prompt_ids, _, _ = build_prompt_token_ids(
        tokenizer=tokenizer,
        clean_question=clean_q,
        max_source_len=max_source_len,
    )
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids, device=device)

    generated_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=3 if repetition_penalty > 1.0 else 0,
        early_stopping=(num_beams > 1),
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_ids = generated_ids[0, input_ids.size(1) :]
    raw_decoded = tokenizer.decode(
        new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    answer = extract_answer_from_generated(raw_decoded)
    return {
        "sorgu": question,
        "tahmin_cevap": answer,
        "uretilen_token_sayisi": int(new_ids.numel()),
    }


@torch.no_grad()
def generate_gpt2_predictions(
    model: torch.nn.Module,
    tokenizer: Any,
    questions: List[str],
    device: torch.device,
    max_source_len: int = DEFAULT_MAX_SOURCE_LEN,
    max_new_tokens: int = DEFAULT_MAX_TARGET_LEN,
    num_beams: int = 4,
    repetition_penalty: float = 1.2,
    batch_size: int = 8,
) -> List[str]:
    """
    Test sorularını soldan dolgulamalı (left-padded) mini-batch düzeninde otoregresif
    olarak çözümler; '\nCevap:' soneki hiçbir uzun soruda kırpılmaz ve yalnızca yeni
    üretilen hedef tokenlar decode edilir.
    """
    model.eval()
    predictions: List[str] = []
    total = len(questions)
    pad_id = int(tokenizer.pad_token_id)

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_prompt_ids: List[List[int]] = []
        for q in questions[start:end]:
            clean_q = clean_gpt2_text(q)
            p_ids, _, _ = build_prompt_token_ids(
                tokenizer=tokenizer,
                clean_question=clean_q,
                max_source_len=max_source_len,
            )
            batch_prompt_ids.append(p_ids)

        max_p_len = max(len(ids) for ids in batch_prompt_ids)
        b_size = len(batch_prompt_ids)

        # Decoder-Only toplu üretim için soldan dolgulama (Left-Padding)
        input_ids = torch.full((b_size, max_p_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((b_size, max_p_len), dtype=torch.long, device=device)
        for i, p_ids in enumerate(batch_prompt_ids):
            plen = len(p_ids)
            input_ids[i, max_p_len - plen :] = torch.tensor(p_ids, dtype=torch.long, device=device)
            attention_mask[i, max_p_len - plen :] = 1

        generated_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=3 if repetition_penalty > 1.0 else 0,
            early_stopping=(num_beams > 1),
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        # Yalnızca prompt sonrasında üretilen yeni tokenları dilimle
        new_tokens = generated_ids[:, max_p_len:]
        decoded_batch = tokenizer.batch_decode(
            new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        for dec in decoded_batch:
            predictions.append(extract_answer_from_generated(dec))

        if (end % (batch_size * 25) == 0) or (end == total):
            print(f"  [Model C Üretim] {end}/{total} test örneği tamamlandı...", flush=True)

    return predictions


def compute_comparable_metrics(
    test_records: List[Dict[str, Any]],
    predictions: List[str],
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """
    Model A ve Model B (src/evaluate.py) ile %100 birebir kıyaslanabilirlik için
    referans ve tahmin metinlerini aynı Türkçe kelime normalizasyonundan (metin_temizle)
    geçirerek BLEU-1, BLEU-2, BLEU-4, ROUGE-1, ROUGE-2 ve ROUGE-L hesaplar.
    """
    bleu1_list, bleu2_list, bleu4_list = [], [], []
    rouge1_list, rouge2_list, rougel_list = [], [], []
    per_sample_scores: List[Dict[str, float]] = []

    for rec, pred in zip(test_records, predictions):
        ref_words = metin_temizle(rec.get("output", "")).split()
        pred_words = metin_temizle(pred).split()

        b1 = bleu_hesapla(ref_words, pred_words, max_n=1)
        b2 = bleu_hesapla(ref_words, pred_words, max_n=2)
        b4 = bleu_hesapla(ref_words, pred_words, max_n=4)

        r1 = rouge_n_hesapla(ref_words, pred_words, n=1)
        r2 = rouge_n_hesapla(ref_words, pred_words, n=2)
        rl = rouge_l_hesapla(ref_words, pred_words)

        bleu1_list.append(b1)
        bleu2_list.append(b2)
        bleu4_list.append(b4)
        rouge1_list.append(r1)
        rouge2_list.append(r2)
        rougel_list.append(rl)

        per_sample_scores.append(
            {
                "bleu1": round(b1 * 100.0, 2),
                "bleu2": round(b2 * 100.0, 2),
                "bleu4": round(b4 * 100.0, 2),
                "rouge1": round(r1 * 100.0, 2),
                "rouge2": round(r2 * 100.0, 2),
                "rougel": round(rl * 100.0, 2),
            }
        )

    n = max(1, len(test_records))
    summary = {
        "BLEU-1": (sum(bleu1_list) / n) * 100.0,
        "BLEU-2": (sum(bleu2_list) / n) * 100.0,
        "BLEU-4": (sum(bleu4_list) / n) * 100.0,
        "ROUGE-1": (sum(rouge1_list) / n) * 100.0,
        "ROUGE-2": (sum(rouge2_list) / n) * 100.0,
        "ROUGE-L": (sum(rougel_list) / n) * 100.0,
    }
    return summary, per_sample_scores


def load_or_compute_reference_models(
    test_records: List[Dict[str, Any]],
    cache_path: Path,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    Mevcut Model A (TF-IDF Baseline) ve Model B (Sıfırdan Seq2Seq Transformer) modellerinin
    ağırlıklarına dokunmadan test seti tahminlerini ve metriklerini yükler/hesaplar.
    """
    if use_cache and cache_path.exists():
        try:
            with cache_path.open("r", encoding="utf-8") as f:
                cached = json.load(f)
            if len(cached.get("model_a_predictions", [])) == len(test_records) and len(
                cached.get("model_b_predictions", [])
            ) == len(test_records):
                print(f"[Referans Modeller] Model A ve Model B tahminleri önbellekten yüklendi: {cache_path}")
                return cached
        except Exception:
            pass

    # 1. Model A: TF-IDF + Kosinüs Benzerliği Baseline
    baseline_pkl = MODELS_DIR / "tfidf_baseline.pkl"
    baseline_model = None
    if baseline_pkl.exists():
        try:
            baseline_model = TfidfRetrievalBaseline.yukle(str(baseline_pkl))
        except Exception as exc:
            print(f"[Bilgi] tfidf_baseline.pkl yeniden oluşturuluyor ({exc})...")
    if baseline_model is None:
        train_records, _ = load_train_val_splits(DATA_DIR)
        baseline_model = TfidfRetrievalBaseline(ngram_range=(1, 2), max_features=25000)
        baseline_model.fit(train_records)

    model_a_summary, base_details = baseline_veri_setini_degerlendir(
        baseline_model, test_records, veri_adi="Test"
    )
    model_a_preds = [d["tahmin_cevap"] for d in base_details]
    model_a_rougel = [round(d["rougel"] * 100.0, 2) for d in base_details]

    # 2. Model B: Sıfırdan Seq2Seq Transformer
    seq_pt = MODELS_DIR / "seq2seq_transformer.pt"
    tok_json = MODELS_DIR / "bpe_tokenizer.json"
    model_b_summary: Optional[Dict[str, float]] = None
    model_b_preds = ["" for _ in test_records]
    model_b_rougel = [0.0 for _ in test_records]

    if seq_pt.exists() and tok_json.exists():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bpe_tok = SubwordBPETokenizer.yukle(str(tok_json))
        seq_model, _ = Seq2SeqTransformer.yukle(str(seq_pt), device=device)
        model_b_summary, seq_details = seq2seq_veri_setini_degerlendir(
            seq_model, bpe_tok, test_records, veri_adi="Test", device=device
        )
        model_b_preds = [d["tahmin_cevap"] for d in seq_details]
        model_b_rougel = [round(d["rougel"] * 100.0, 2) for d in seq_details]
    else:
        print("[Uyarı] models/seq2seq_transformer.pt bulunamadı; Model B sütunu boş bırakılacak.")

    payload = {
        "model_a_metrics": model_a_summary,
        "model_a_predictions": model_a_preds,
        "model_a_rougel": model_a_rougel,
        "model_b_metrics": model_b_summary,
        "model_b_predictions": model_b_preds,
        "model_b_rougel": model_b_rougel,
    }
    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
    return payload


def save_three_way_comparison_plot(
    model_a_metrics: Dict[str, float],
    model_b_metrics: Optional[Dict[str, float]],
    model_c_metrics: Dict[str, float],
    output_path: Path,
) -> None:
    """
    Model A (TF-IDF Baseline), Model B (Sıfırdan Seq2Seq) ve Model C (Turkish-GPT2 LoRA)
    test seti BLEU/ROUGE metriklerini 300 DPI çözünürlükte tek grafikte görselleştirir.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metric_names = ["BLEU-1", "BLEU-2", "BLEU-4", "ROUGE-1", "ROUGE-2", "ROUGE-L"]
    vals_a = [model_a_metrics.get(m, 0.0) for m in metric_names]
    vals_c = [model_c_metrics.get(m, 0.0) for m in metric_names]

    x = np.arange(len(metric_names))
    fig, ax = plt.subplots(figsize=(11.8, 5.5))

    if model_b_metrics is not None:
        vals_b = [model_b_metrics.get(m, 0.0) for m in metric_names]
        width = 0.26
        bars1 = ax.bar(
            x - width,
            vals_a,
            width,
            label="Model A: TF-IDF + Kosinüs Benzerliği (Baseline)",
            color="#64748b",
            edgecolor="black",
            linewidth=0.8,
        )
        bars2 = ax.bar(
            x,
            vals_b,
            width,
            label="Model B: Sıfırdan Seq2Seq Transformer (2.2M)",
            color="#2563eb",
            edgecolor="black",
            linewidth=0.8,
        )
        bars3 = ax.bar(
            x + width,
            vals_c,
            width,
            label="Model C: Turkish-GPT2-Medium (LoRA Fine-Tuning)",
            color="#059669",
            edgecolor="black",
            linewidth=0.8,
        )
        all_bars = list(bars1) + list(bars2) + list(bars3)
        ppl_note = (
            f"Test Perplexity (PPL)  —  Model A (TF-IDF): Hesaplanamaz  |  "
            f"Model B (Seq2Seq): {model_b_metrics.get('Perplexity (PPL)', 0.0):.2f}  |  "
            f"Model C (Turkish-GPT2 LoRA): {model_c_metrics.get('Perplexity (PPL)', 0.0):.2f}"
        )
    else:
        width = 0.36
        bars1 = ax.bar(
            x - width / 2,
            vals_a,
            width,
            label="Model A: TF-IDF + Kosinüs Benzerliği (Baseline)",
            color="#64748b",
            edgecolor="black",
        )
        bars3 = ax.bar(
            x + width / 2,
            vals_c,
            width,
            label="Model C: Turkish-GPT2-Medium (LoRA Fine-Tuning)",
            color="#059669",
            edgecolor="black",
        )
        all_bars = list(bars1) + list(bars3)
        ppl_note = (
            f"Test Perplexity (PPL)  —  Model A: Hesaplanamaz  |  "
            f"Model C (Turkish-GPT2 LoRA): {model_c_metrics.get('Perplexity (PPL)', 0.0):.2f}"
        )

    max_y = max([b.get_height() for b in all_bars] + [15.0])
    ax.set_ylim(0, max_y * 1.18)
    ax.set_ylabel("Skor (%)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Test Seti Performans Karşılaştırması: Model A (Baseline) vs. Model B (Seq2Seq) vs. Model C (GPT-2 LoRA)",
        fontsize=11.0,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=10, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.65)
    ax.legend(frameon=True, fontsize=9.3, loc="upper right")

    for bar in all_bars:
        h = bar.get_height()
        ax.annotate(
            f"%{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )

    fig.text(
        0.5,
        0.01,
        ppl_note,
        ha="center",
        fontsize=9.3,
        style="italic",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f1f5f9", "edgecolor": "#cbd5e1"},
    )

    plt.tight_layout(rect=[0.0, 0.05, 1.0, 1.0])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_summary_tables(
    model_a_metrics: Dict[str, float],
    model_b_metrics: Optional[Dict[str, float]],
    model_c_metrics: Dict[str, float],
    output_dir: Path,
    num_samples: int,
) -> str:
    """Model A, Model B ve Model C özet karşılaştırma tablosunu (.txt, .md ve .csv) üretir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_cols = ["BLEU-1", "BLEU-2", "BLEU-4", "ROUGE-1", "ROUGE-2", "ROUGE-L"]

    rows = [
        {
            "Model Yaklaşımı": "Model A: TF-IDF + Kosinüs Benzerliği",
            "Mimari Türü": "İstatistiksel Bilgi Getirme (Baseline)",
            **{m: f"%{model_a_metrics[m]:.2f}" for m in metric_cols},
            "Test PPL": "Hesaplanamaz",
        }
    ]
    if model_b_metrics is not None:
        rows.append(
            {
                "Model Yaklaşımı": "Model B: Seq2Seq Transformer",
                "Mimari Türü": "Sıfırdan Derin Öğrenme (Encoder-Decoder, 2.2M)",
                **{m: f"%{model_b_metrics[m]:.2f}" for m in metric_cols},
                "Test PPL": f"{model_b_metrics['Perplexity (PPL)']:.2f}",
            }
        )
    rows.append(
        {
            "Model Yaklaşımı": "Model C: Turkish-GPT2-Medium (LoRA)",
            "Mimari Türü": "Transfer Öğrenme (Decoder-Only Causal LM, 355M)",
            **{m: f"%{model_c_metrics[m]:.2f}" for m in metric_cols},
            "Test PPL": f"{model_c_metrics['Perplexity (PPL)']:.2f}",
        }
    )

    csv_cols = ["Model Yaklaşımı", "Mimari Türü", *metric_cols, "Test PPL"]
    with (output_dir / "model_comparison_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols)
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        f"=== FİNAL RAPORU 3 MODELLİ KARŞILAŞTIRMA TABLOSU (TEST SETİ — {num_samples:,} ÖRNEK) ===",
        "",
        "| Model Yaklaşımı | Mimari Türü | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L | Test PPL |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| **{r['Model Yaklaşımı']}** | {r['Mimari Türü']} | {r['BLEU-1']} | {r['BLEU-2']} | "
            f"{r['BLEU-4']} | {r['ROUGE-1']} | {r['ROUGE-2']} | {r['ROUGE-L']} | `{r['Test PPL']}` |"
        )
    table_text = "\n".join(md_lines) + "\n"

    with (output_dir / "model_comparison_summary.txt").open("w", encoding="utf-8") as f:
        f.write(table_text)
    with (output_dir / "model_comparison_summary.md").open("w", encoding="utf-8") as f:
        f.write(table_text)

    return table_text


def diagnose_error_reason(reference: str, prediction: str) -> str:
    """Hatalı test örnekleri için Yönerge Madde 14 uyumlu otomatik hata nedeni teşhisi üretir."""
    ref_w = metin_temizle(reference).split()
    pred_w = metin_temizle(prediction).split()
    if not pred_w:
        return "Boş / Erken Sonlanan Üretim (Early EOS)"
    if any(ch.isdigit() for ch in reference) and not set(ref_w).intersection(pred_w):
        return "Sayısal / Tarihsel Olgusal Bilgi Halüsinasyonu (Insufficient Entity Memorization)"
    if len(ref_w) <= 3 and len(pred_w) >= 8:
        return "Kısa Varlık Referansı vs. Uzun Açıklayıcı Yanıt Uyuşmazlığı (Verbosity / Format Mismatch)"
    if len(ref_w) >= 25 and len(pred_w) <= 6:
        return "Eksik Kapsam / Kısa Özetleyici Yanıt (Under-generation)"
    return "Spesifik Ansiklopedik Varlık / Nadir Özel İsim Halüsinasyonu veya Farklı İfade (Ambiguity / Rare Fact)"


def save_error_analysis_outputs(
    test_records: List[Dict[str, Any]],
    model_a_preds: List[str],
    model_a_rougel: List[float],
    model_b_preds: List[str],
    model_b_rougel: List[float],
    model_c_preds: List[str],
    model_c_sample_scores: List[Dict[str, float]],
    csv_path: Path,
    json_path: Path,
    md_report_path: Path,
) -> None:
    """
    Zorunlu Hata Analizi (Yönerge Madde 14):
    1. Tüm test örnekleri için Model A, Model B ve Model C tahminlerini CSV olarak kaydeder.
    2. En başarılı 5 doğru ve en başarısız 5 hatalı örneği JSON ve açıklamalı Markdown raporu
       olarak üretir.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    all_rows: List[Dict[str, Any]] = []

    for idx, rec in enumerate(test_records):
        scores = model_c_sample_scores[idx]
        row = {
            "test_index": idx,
            "question": clean_gpt2_text(rec.get("input", "")),
            "reference_answer": clean_gpt2_text(rec.get("output", "")),
            "model_a_baseline_prediction": clean_gpt2_text(model_a_preds[idx]),
            "model_b_seq2seq_prediction": model_b_preds[idx],
            "model_c_gpt2_prediction": model_c_preds[idx],
            "model_a_rouge_l": model_a_rougel[idx],
            "model_b_rouge_l": model_b_rougel[idx],
            "model_c_rouge_l": scores["rougel"],
            "model_c_bleu_1": scores["bleu1"],
            "model_c_rouge_1": scores["rouge1"],
        }
        all_rows.append(row)

    fieldnames = [
        "test_index",
        "question",
        "reference_answer",
        "model_a_baseline_prediction",
        "model_b_seq2seq_prediction",
        "model_c_gpt2_prediction",
        "model_a_rouge_l",
        "model_b_rouge_l",
        "model_c_rouge_l",
        "model_c_bleu_1",
        "model_c_rouge_1",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    sorted_best = sorted(
        all_rows,
        key=lambda r: (
            r["model_c_rouge_l"],
            r["model_c_bleu_1"],
            min(len(r["reference_answer"].split()), 12),
        ),
        reverse=True,
    )
    top5_best = sorted_best[:5]

    non_empty = [r for r in all_rows if len(r["model_c_gpt2_prediction"].strip()) > 0]
    if len(non_empty) < 5:
        non_empty = all_rows
    sorted_worst = sorted(
        non_empty,
        key=lambda r: (
            r["model_c_rouge_l"],
            r["model_c_rouge_1"],
            -len(r["reference_answer"].split()),
        ),
    )
    top5_worst = []
    for item in sorted_worst[:5]:
        enriched = dict(item)
        enriched["error_diagnosis"] = diagnose_error_reason(
            item["reference_answer"], item["model_c_gpt2_prediction"]
        )
        top5_worst.append(enriched)

    report_payload = {
        "selection_metric": "model_c_rouge_l (ROUGE-L %)",
        "total_test_samples": len(all_rows),
        "top5_best": top5_best,
        "top5_worst": top5_worst,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report_payload, f, ensure_ascii=False, indent=2)

    # Okunaklı Markdown Hata Analizi Raporu
    md = [
        "# Zorunlu Hata Analizi Raporu (Yönerge Madde 14): Model A vs. Model B vs. Model C",
        "",
        "## 1. Doğru Yanıtlanan 5 Örnek (Top-5 Başarılı Üretim)",
        "",
    ]
    for rank, ex in enumerate(top5_best, start=1):
        md.extend(
            [
                f"### Doğru Örnek #{rank} (Test İndeksi: `{ex['test_index']}` | Model C ROUGE-L: `%{ex['model_c_rouge_l']:.2f}`)",
                f"- **Soru:** {ex['question']}",
                f"- **Referans Cevap:** {ex['reference_answer']}",
                f"- **Model A (TF-IDF Baseline — ROUGE-L `%{ex['model_a_rouge_l']:.2f}`):** {ex['model_a_baseline_prediction']}",
                f"- **Model B (Sıfırdan Seq2Seq — ROUGE-L `%{ex['model_b_rouge_l']:.2f}`):** {ex['model_b_seq2seq_prediction']}",
                f"- **Model C (Turkish-GPT2 LoRA — ROUGE-L `%{ex['model_c_rouge_l']:.2f}`):** {ex['model_c_gpt2_prediction']}",
                "",
            ]
        )

    md.extend(["## 2. Hatalı Yanıtlanan 5 Örnek ve Kök Neden Analizi (Top-5 Hatalı Üretim)", ""])
    for rank, ex in enumerate(top5_worst, start=1):
        md.extend(
            [
                f"### Hatalı Örnek #{rank} (Test İndeksi: `{ex['test_index']}` | Model C ROUGE-L: `%{ex['model_c_rouge_l']:.2f}`)",
                f"- **Soru:** {ex['question']}",
                f"- **Referans Cevap:** {ex['reference_answer']}",
                f"- **Model A (TF-IDF Baseline — ROUGE-L `%{ex['model_a_rouge_l']:.2f}`):** {ex['model_a_baseline_prediction']}",
                f"- **Model B (Sıfırdan Seq2Seq — ROUGE-L `%{ex['model_b_rouge_l']:.2f}`):** {ex['model_b_seq2seq_prediction']}",
                f"- **Model C (Turkish-GPT2 LoRA — ROUGE-L `%{ex['model_c_rouge_l']:.2f}`):** {ex['model_c_gpt2_prediction']}",
                f"- **Hata Kök Nedeni (Teşhis):** {ex['error_diagnosis']}",
                "",
            ]
        )

    with md_report_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Model C (Turkish-GPT2-Medium LoRA) Test Değerlendirme ve 3 Modelli Hata Analizi"
    )
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        "--adapter_path",
        type=str,
        default=str(MODEL_C_BEST_DIR),
        help="Eğitilmiş PEFT/LoRA klasörü yolu",
    )
    parser.add_argument(
        "--zero_shot",
        type=str2bool,
        default=False,
        help="True ise LoRA olmadan ince ayarsız temel GPT-2 modelini değerlendirir (Transfer Öğrenme Ablasyonu)",
    )
    parser.add_argument("--exp_name", type=str, default="")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--load_in_8bit", type=str2bool, default=False)

    # Uzunluk ve Çıkarım / Decoding Ablasyonu Parametreleri
    parser.add_argument("--max_source_len", type=int, default=DEFAULT_MAX_SOURCE_LEN)
    parser.add_argument("--max_target_len", type=int, default=DEFAULT_MAX_TARGET_LEN)
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_TARGET_LEN)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument(
        "--num_beams",
        type=int,
        default=4,
        help="Decoding ablasyonu: 1 (Greedy) vs. 4 (Beam Search)",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.2,
        help="Tekrar cezası: 1.0 vs. 1.2",
    )
    parser.add_argument("--use_reference_cache", type=str2bool, default=True)
    parser.add_argument("--save_main_artifacts", type=str2bool, default=True)
    parser.add_argument("--max_test_samples", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_reproducibility(args.seed)
    MODEL_C_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    adapter_dir = Path(args.adapter_path) if args.adapter_path else None
    if args.exp_name:
        exp_label = args.exp_name
    elif args.zero_shot:
        exp_label = f"eval_zeroshot_beams{args.num_beams}"
    else:
        exp_label = f"eval_lora_beams{args.num_beams}_rep{args.repetition_penalty}"

    eval_start = time.time()
    tokenizer_src = (
        str(adapter_dir)
        if (not args.zero_shot and adapter_dir and (adapter_dir / "tokenizer_config.json").exists())
        else args.model_name
    )
    tokenizer = load_gpt2_tokenizer(tokenizer_src, padding_side="right")

    model, device, amp_dtype, train_meta = load_gpt2_for_inference(
        base_model_name=args.model_name,
        adapter_path=adapter_dir,
        zero_shot=args.zero_shot,
        load_in_8bit=args.load_in_8bit,
    )

    test_records, _, test_loader = create_test_dataloader(
        tokenizer=tokenizer,
        data_dir=DATA_DIR,
        max_source_len=args.max_source_len,
        max_target_len=args.max_target_len,
        eval_batch_size=args.eval_batch_size,
        mask_prompt_loss=True,
        max_test_samples=args.max_test_samples,
    )

    print(f"\n[Model C Test] Test kümesi ({len(test_records):,} örnek) üzerinde Perplexity hesaplanıyor...")
    test_loss, test_ppl = evaluate_loss_and_ppl(
        model=model,
        dataloader=test_loader,
        device=device,
        amp_dtype=amp_dtype,
    )
    print(f"[Model C Test PPL] Cross-Entropy Loss: {test_loss:.4f} | Test Perplexity (PPL): {test_ppl:.2f}")

    print(
        f"\n[Model C Üretim] Cevap üretimi başlatılıyor "
        f"(zero_shot={args.zero_shot}, num_beams={args.num_beams}, repetition_penalty={args.repetition_penalty})..."
    )
    questions = [rec["input"] for rec in test_records]
    model_c_preds = generate_gpt2_predictions(
        model=model,
        tokenizer=tokenizer,
        questions=questions,
        device=device,
        max_source_len=args.max_source_len,
        max_new_tokens=args.max_new_tokens,
        num_beams=args.num_beams,
        repetition_penalty=args.repetition_penalty,
        batch_size=args.eval_batch_size,
    )

    model_c_metrics, model_c_sample_scores = compute_comparable_metrics(test_records, model_c_preds)
    model_c_metrics["Cross-Entropy Loss"] = test_loss
    model_c_metrics["Perplexity (PPL)"] = test_ppl
    elapsed_sec = time.time() - eval_start

    hp = train_meta.get("hyperparameters", {})
    experiments_csv = RESULTS_DIR / "experiments_model_c.csv"
    is_full_test = args.max_test_samples == 0
    if is_full_test or exp_label.startswith("smoke_"):
        append_experiment_row(
            experiments_csv,
            {
                "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                "stage": "eval" if is_full_test else "smoke_eval",
                "exp_name": exp_label,
                "model_name": args.model_name,
                "lr": hp.get("lr", ""),
                "lora_r": 0 if args.zero_shot else hp.get("lora_r", ""),
                "lora_alpha": 0 if args.zero_shot else hp.get("lora_alpha", ""),
                "lora_dropout": 0.0 if args.zero_shot else hp.get("lora_dropout", ""),
                "target_modules": "zero_shot" if args.zero_shot else hp.get("target_modules", ""),
                "freeze_lower_layers": hp.get("freeze_lower_layers", ""),
                "mask_prompt_loss": hp.get("mask_prompt_loss", True),
                "optim": hp.get("optim", ""),
                "scheduler": hp.get("scheduler", ""),
                "precision": hp.get("precision", ""),
                "batch_size": hp.get("batch_size", ""),
                "grad_accum": hp.get("gradient_accumulation_steps", ""),
                "effective_batch_size": hp.get("effective_batch_size", ""),
                "max_source_len": args.max_source_len,
                "max_target_len": args.max_target_len,
                "best_epoch": train_meta.get("best_epoch", ""),
                "trainable_params": 0 if args.zero_shot else train_meta.get("trainable_params", ""),
                "trainable_pct": 0.0 if args.zero_shot else train_meta.get("trainable_pct", ""),
                "best_train_loss": train_meta.get("best_train_loss", ""),
                "best_train_ppl": train_meta.get("best_train_ppl", ""),
                "best_val_loss": train_meta.get("best_val_loss", ""),
                "best_val_ppl": train_meta.get("best_val_ppl", ""),
                "num_beams": args.num_beams,
                "repetition_penalty": args.repetition_penalty,
                "test_loss": round(test_loss, 4),
                "test_ppl": round(test_ppl, 2),
                "bleu1": round(model_c_metrics["BLEU-1"], 2),
                "bleu2": round(model_c_metrics["BLEU-2"], 2),
                "bleu4": round(model_c_metrics["BLEU-4"], 2),
                "rouge1": round(model_c_metrics["ROUGE-1"], 2),
                "rouge2": round(model_c_metrics["ROUGE-2"], 2),
                "rougel": round(model_c_metrics["ROUGE-L"], 2),
                "elapsed_sec": round(elapsed_sec, 2),
                "adapter_path": "zero_shot" if args.zero_shot else str(adapter_dir),
            },
        )

    eval_json_out = MODEL_C_RESULTS_DIR / f"metrics_{exp_label}.json"
    with eval_json_out.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "exp_name": exp_label,
                "zero_shot": args.zero_shot,
                "num_beams": args.num_beams,
                "repetition_penalty": args.repetition_penalty,
                "num_test_samples": len(test_records),
                "metrics": {k: round(v, 4) for k, v in model_c_metrics.items()},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    if args.save_main_artifacts:
        cache_file = MODEL_C_RESULTS_DIR / "cached_model_a_b_test_predictions.json"
        use_cache = bool(args.use_reference_cache and is_full_test)
        ref_data = load_or_compute_reference_models(
            test_records=test_records,
            cache_path=cache_file,
            use_cache=use_cache,
        )

        comparison_plot_path = MODEL_C_RESULTS_DIR / "model_comparison_3way.png"
        save_three_way_comparison_plot(
            model_a_metrics=ref_data["model_a_metrics"],
            model_b_metrics=ref_data["model_b_metrics"],
            model_c_metrics=model_c_metrics,
            output_path=comparison_plot_path,
        )

        summary_table_str = save_summary_tables(
            model_a_metrics=ref_data["model_a_metrics"],
            model_b_metrics=ref_data["model_b_metrics"],
            model_c_metrics=model_c_metrics,
            output_dir=MODEL_C_RESULTS_DIR,
            num_samples=len(test_records),
        )

        error_csv_path = MODEL_C_RESULTS_DIR / "error_analysis_all.csv"
        top5_json_path = MODEL_C_RESULTS_DIR / "top5_best_worst.json"
        error_md_path = MODEL_C_RESULTS_DIR / "hata_analizi_raporu_model_c.md"
        save_error_analysis_outputs(
            test_records=test_records,
            model_a_preds=ref_data["model_a_predictions"],
            model_a_rougel=ref_data["model_a_rougel"],
            model_b_preds=ref_data["model_b_predictions"],
            model_b_rougel=ref_data["model_b_rougel"],
            model_c_preds=model_c_preds,
            model_c_sample_scores=model_c_sample_scores,
            csv_path=error_csv_path,
            json_path=top5_json_path,
            md_report_path=error_md_path,
        )

        print("\n" + summary_table_str)
        print(f"[Çıktı] 3 Modelli Karşılaştırma Grafiği : {comparison_plot_path}")
        print(f"[Çıktı] Tüm Test Hata Analizi CSV       : {error_csv_path}")
        print(f"[Çıktı] En İyi 5 / En Kötü 5 JSON       : {top5_json_path}")
        print(f"[Çıktı] Açıklamalı Hata Analizi Raporu  : {error_md_path}")
        print(f"[Çıktı] Kontrollü Deney Tablosu CSV     : {experiments_csv}")


if __name__ == "__main__":
    main()
