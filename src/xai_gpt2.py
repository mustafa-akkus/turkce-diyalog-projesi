"""
Model C (ytu-ce-cosmos/turkish-gpt2-medium) Açıklanabilir Yapay Zeka (Explainable AI — XAI) Modülü.

Yönerge Madde 13 ('What evidence in the input caused the model to make its prediction?'):
Decoder-Only Nedensel (Causal) Transformer mimarisinde her cevap alt-kelimesi y_t üretilirken,
bir önceki konumun (pos(y_t) - 1) üst katman öz-dikkat (Causal Self-Attention) dağılımının
girdi sorusundaki alt-kelimelere [q_start : q_end] ne kadar odaklandığını çıkarır.

Özellikler:
1. Şablon belirteçlerindeki ('Soru:', 'Cevap:') dikkat çukurlarını (attention sinks) ayıklayarak
   gerçek soru kök ve eklerine odaklanan normalize edilmiş soru-cevap hizalama matrisini üretir.
2. GPT-2 Byte-Level BPE tokenlarını bozuk karakter (Mojibake) olmadan okunaklı Türkçe UTF-8
   alt-kelime etiketlerine dönüştürür.
3. 300 DPI yayın kalitesinde ısı haritalarını (results/model_c/xai_causal_attention_*.png) ve
   sayısal hizalama raporunu (results/model_c/xai_causal_attention_report.json) kaydeder.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset_gpt2 import (  # noqa: E402
    DATA_DIR,
    DEFAULT_MAX_SOURCE_LEN,
    DEFAULT_MODEL_NAME,
    MODEL_C_BEST_DIR,
    MODEL_C_RESULTS_DIR,
    RANDOM_SEED,
    build_prompt_token_ids,
    clean_gpt2_text,
    decode_token_list_readable,
    extract_answer_from_generated,
    load_gpt2_tokenizer,
    load_test_split,
)
from evaluate_gpt2 import load_gpt2_for_inference  # noqa: E402
from train_gpt2 import set_reproducibility, str2bool  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def select_test_examples_for_xai(
    test_records: List[Dict[str, Any]],
    num_samples: int = 4,
    explicit_indices: Optional[List[int]] = None,
    top5_json_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Isı haritası okunabilirliği yüksek, hem başarılı hem hatalı üretim örneklerini içeren
    temsilci test sorularını seçer.
    """
    selected: List[Dict[str, Any]] = []

    if explicit_indices:
        for idx in explicit_indices:
            if 0 <= idx < len(test_records):
                rec = test_records[idx]
                selected.append(
                    {
                        "test_index": idx,
                        "tag": f"test_idx_{idx}",
                        "question": clean_gpt2_text(rec.get("input", "")),
                        "reference": clean_gpt2_text(rec.get("output", "")),
                    }
                )
        return selected

    if top5_json_path is not None and top5_json_path.exists():
        try:
            with top5_json_path.open("r", encoding="utf-8") as f:
                top_data = json.load(f)
            best_list = top_data.get("top5_best", [])
            worst_list = top_data.get("top5_worst", [])

            n_best = max(1, num_samples - 1)
            for item in best_list:
                if len(item["question"].split()) <= 20:
                    selected.append(
                        {
                            "test_index": item["test_index"],
                            "tag": "basarili_ornek",
                            "question": item["question"],
                            "reference": item["reference_answer"],
                        }
                    )
                if len(selected) >= n_best:
                    break

            for item in worst_list:
                if len(selected) >= num_samples:
                    break
                if len(item["question"].split()) <= 22:
                    selected.append(
                        {
                            "test_index": item["test_index"],
                            "tag": "hatali_ornek",
                            "question": item["question"],
                            "reference": item["reference_answer"],
                        }
                    )

            if selected:
                return selected[:num_samples]
        except Exception:
            pass

    for idx, rec in enumerate(test_records):
        q = clean_gpt2_text(rec.get("input", ""))
        r = clean_gpt2_text(rec.get("output", ""))
        if 4 <= len(q.split()) <= 15 and 1 <= len(r.split()) <= 20:
            selected.append(
                {
                    "test_index": idx,
                    "tag": f"test_idx_{idx}",
                    "question": q,
                    "reference": r,
                }
            )
            if len(selected) >= num_samples:
                break

    if not selected:
        for idx, rec in enumerate(test_records[:num_samples]):
            selected.append(
                {
                    "test_index": idx,
                    "tag": f"test_idx_{idx}",
                    "question": clean_gpt2_text(rec.get("input", "")),
                    "reference": clean_gpt2_text(rec.get("output", "")),
                }
            )
    return selected


@torch.no_grad()
def extract_prompt_to_answer_attention(
    model: torch.nn.Module,
    tokenizer: Any,
    question: str,
    device: torch.device,
    max_source_len: int = DEFAULT_MAX_SOURCE_LEN,
    max_new_tokens: int = 48,
    max_plot_target_tokens: int = 28,
    num_beams: int = 4,
    repetition_penalty: float = 1.2,
    top_k_layers: int = 4,
) -> Dict[str, Any]:
    """
    Tek bir soru için:
    1. Model C ile cevabı otoregresif olarak üretir.
    2. Tam dizi [Soru: <soru>\\nCevap: <cevap>] üzerinde output_attentions=True ileri beslemesi yapar.
    3. Üst 'top_k_layers' Decoder katmanı ve tüm dikkat kafaları üzerinden ortalama Nedensel
       Öz-Dikkat (Causal Self-Attention) tensörünü alır.
    4. Her cevap tokenı y_j'yi tahmin eden adımın (satır = pos(y_j) - 1) soru gövdesi tokenlarına
       (sütun = q_start .. q_end - 1) verdiği dikkat ağırlıklarını ayıklar ve satır bazlı normalize eder.
    """
    model.eval()
    clean_q = clean_gpt2_text(question)
    prompt_ids, q_start, q_end = build_prompt_token_ids(
        tokenizer=tokenizer,
        clean_question=clean_q,
        max_source_len=max_source_len,
    )
    prompt_len = len(prompt_ids)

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

    raw_new_ids = generated_ids[0, prompt_len:].tolist()
    # EOS veya yeni '\nSoru:' başlangıcında kes
    clean_answer_text = extract_answer_from_generated(
        tokenizer.decode(
            raw_new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
    )
    if clean_answer_text:
        ans_token_ids = tokenizer.encode(f" {clean_answer_text}", add_special_tokens=False)
    else:
        ans_token_ids = [tid for tid in raw_new_ids if tid != tokenizer.eos_token_id]
    if not ans_token_ids:
        ans_token_ids = [tokenizer.eos_token_id]

    truncated_for_plot = False
    if len(ans_token_ids) > max_plot_target_tokens:
        ans_token_ids = ans_token_ids[:max_plot_target_tokens]
        truncated_for_plot = True

    full_seq_ids = prompt_ids + ans_token_ids
    full_tensor = torch.tensor([full_seq_ids], dtype=torch.long, device=device)
    full_mask = torch.ones_like(full_tensor, device=device)

    outputs = model(
        input_ids=full_tensor,
        attention_mask=full_mask,
        output_attentions=True,
        use_cache=False,
        return_dict=True,
    )

    attentions = getattr(outputs, "attentions", None)
    if not attentions or attentions[-1] is None:
        raise RuntimeError(
            "Dikkat (attentions) tensörü alınamadı. Modelin attn_implementation='eager' ile yüklendiğinden emin olun."
        )

    num_total_layers = len(attentions)
    k = max(1, min(top_k_layers, num_total_layers))
    selected_layers = attentions[-k:]
    num_heads = int(selected_layers[-1].shape[1])

    # Seçilen üst katmanların ve tüm dikkat kafalarının ortalaması: (seq_len, seq_len)
    stacked = torch.stack([layer_attn[0].detach().float().mean(dim=0) for layer_attn in selected_layers], dim=0)
    mean_causal_attn = stacked.mean(dim=0).cpu().numpy()

    # Cevap tokenı y_j (konum = prompt_len + j), konum (prompt_len + j - 1)'deki gizli durumdan tahmin edilir
    predictor_rows = [prompt_len + j - 1 for j in range(len(ans_token_ids))]
    question_cols = list(range(q_start, q_end))

    sub_attn = mean_causal_attn[np.ix_(predictor_rows, question_cols)]
    raw_question_mass = sub_attn.sum(axis=1, keepdims=True)
    norm_sub_attn = sub_attn / np.maximum(raw_question_mass, 1e-8)

    src_tokens = decode_token_list_readable(tokenizer, prompt_ids[q_start:q_end])
    tgt_tokens = decode_token_list_readable(tokenizer, ans_token_ids)

    top_alignments = []
    for row_idx, tgt_tok in enumerate(tgt_tokens):
        best_src_idx = int(np.argmax(norm_sub_attn[row_idx]))
        top_alignments.append(
            {
                "generated_subword": tgt_tok,
                "most_attended_question_subword": src_tokens[best_src_idx],
                "normalized_question_attention": round(float(norm_sub_attn[row_idx, best_src_idx]), 4),
                "raw_question_attention_mass": round(float(raw_question_mass[row_idx, 0]), 4),
            }
        )

    return {
        "question": clean_q,
        "generated_answer": clean_answer_text,
        "src_tokens": src_tokens,
        "tgt_tokens": tgt_tokens,
        "attention_matrix": norm_sub_attn,
        "truncated_for_plot": truncated_for_plot,
        "num_total_layers": num_total_layers,
        "averaged_top_layers": f"{num_total_layers - k + 1}..{num_total_layers}",
        "num_heads": num_heads,
        "top_alignments": top_alignments,
    }


def plot_causal_attention_heatmap(
    xai_result: Dict[str, Any],
    output_path: Path,
    sample_idx: int,
    reference_answer: str = "",
) -> None:
    """
    X-ekseninde girdi sorusu alt-kelimeleri, Y-ekseninde üretilen cevap alt-kelimeleri
    yer alacak şekilde 300 DPI Nedensel Öz-Dikkat (Question -> Answer) ısı haritası çizer.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    attn = xai_result["attention_matrix"]
    src_tokens = xai_result["src_tokens"]
    tgt_tokens = xai_result["tgt_tokens"]

    n_tgt, n_src = attn.shape
    fig_w = max(9.6, min(18.0, 0.58 * n_src + 4.0))
    fig_h = max(6.2, min(16.0, 0.42 * n_tgt + 3.4))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    annotate_cells = (n_src <= 20) and (n_tgt <= 20)

    try:
        import seaborn as sns

        sns.heatmap(
            attn,
            xticklabels=src_tokens,
            yticklabels=tgt_tokens,
            cmap="YlGnBu",
            annot=annotate_cells,
            fmt=".2f" if annotate_cells else "",
            annot_kws={"size": 7.5},
            cbar_kws={"label": "Normalize Soru-Odaklı Nedensel Dikkat Ağırlığı"},
            linewidths=0.35,
            linecolor="#e2e8f0",
            ax=ax,
        )
    except ImportError:
        im = ax.imshow(attn, aspect="auto", cmap="YlGnBu")
        fig.colorbar(im, ax=ax, label="Normalize Soru-Odaklı Nedensel Dikkat Ağırlığı")
        ax.set_xticks(np.arange(n_src))
        ax.set_xticklabels(src_tokens)
        ax.set_yticks(np.arange(n_tgt))
        ax.set_yticklabels(tgt_tokens)

    ax.set_xlabel("Girdi Sorusu Alt-Kelimeleri (Question Subwords)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Üretilen Cevap Alt-Kelimeleri (Generated Answer Subwords)", fontsize=10.5, fontweight="bold", labelpad=8)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor", fontsize=9)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=9)

    q_short = xai_result["question"][:95] + ("..." if len(xai_result["question"]) > 95 else "")
    ans_short = xai_result["generated_answer"][:95] + ("..." if len(xai_result["generated_answer"]) > 95 else "")
    ref_line = ""
    if reference_answer:
        ref_short = reference_answer[:95] + ("..." if len(reference_answer) > 95 else "")
        ref_line = f"\nReferans: {ref_short}"

    ax.set_title(
        f"Model C (Turkish-GPT2 LoRA) XAI Nedensel Dikkat Isı Haritası #{sample_idx} "
        f"(Katmanlar {xai_result['averaged_top_layers']}, {xai_result['num_heads']} Kafa Ortalaması)\n"
        f"Soru: {q_short}\nÜretim: {ans_short}{ref_line}",
        fontsize=9.6,
        fontweight="bold",
        pad=12,
    )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Model C (Turkish-GPT2-Medium LoRA) Nedensel Dikkat Isı Haritası (XAI) Üreticisi"
    )
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        "--adapter_path",
        type=str,
        default=str(MODEL_C_BEST_DIR),
        help="Eğitilmiş PEFT/LoRA klasörü yolu",
    )
    parser.add_argument("--zero_shot", type=str2bool, default=False)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--load_in_8bit", type=str2bool, default=False)
    parser.add_argument("--num_samples", type=int, default=4)
    parser.add_argument("--test_indices", type=str, default="")
    parser.add_argument("--custom_questions", type=str, nargs="*", default=None)
    parser.add_argument("--max_source_len", type=int, default=DEFAULT_MAX_SOURCE_LEN)
    parser.add_argument("--max_new_tokens", type=int, default=48)
    parser.add_argument("--max_plot_target_tokens", type=int, default=28)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--repetition_penalty", type=float, default=1.2)
    parser.add_argument("--top_k_layers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_reproducibility(args.seed)
    MODEL_C_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    adapter_dir = Path(args.adapter_path) if args.adapter_path else None
    tokenizer_src = (
        str(adapter_dir)
        if (not args.zero_shot and adapter_dir and (adapter_dir / "tokenizer_config.json").exists())
        else args.model_name
    )
    tokenizer = load_gpt2_tokenizer(tokenizer_src, padding_side="right")

    # output_attentions=True için eager dikkat uygulaması etkinleştirilir
    try:
        model, device, _, _ = load_gpt2_for_inference(
            base_model_name=args.model_name,
            adapter_path=adapter_dir,
            zero_shot=args.zero_shot,
            load_in_8bit=args.load_in_8bit,
            attn_implementation="eager",
        )
    except TypeError:
        model, device, _, _ = load_gpt2_for_inference(
            base_model_name=args.model_name,
            adapter_path=adapter_dir,
            zero_shot=args.zero_shot,
            load_in_8bit=args.load_in_8bit,
            attn_implementation=None,
        )

    if args.custom_questions:
        samples = [
            {
                "test_index": -1,
                "tag": f"custom_{i + 1}",
                "question": clean_gpt2_text(q),
                "reference": "",
            }
            for i, q in enumerate(args.custom_questions)
        ]
    else:
        test_records = load_test_split(DATA_DIR)
        explicit_idx = (
            [int(x.strip()) for x in args.test_indices.split(",") if x.strip()]
            if args.test_indices
            else None
        )
        samples = select_test_examples_for_xai(
            test_records=test_records,
            num_samples=args.num_samples,
            explicit_indices=explicit_idx,
            top5_json_path=MODEL_C_RESULTS_DIR / "top5_best_worst.json",
        )

    xai_summary_records: List[Dict[str, Any]] = []
    print(f"\n[Model C XAI] {len(samples)} örnek için Nedensel Öz-Dikkat ısı haritası üretiliyor...")

    for idx, sample in enumerate(samples, start=1):
        xai_out = extract_prompt_to_answer_attention(
            model=model,
            tokenizer=tokenizer,
            question=sample["question"],
            device=device,
            max_source_len=args.max_source_len,
            max_new_tokens=args.max_new_tokens,
            max_plot_target_tokens=args.max_plot_target_tokens,
            num_beams=args.num_beams,
            repetition_penalty=args.repetition_penalty,
            top_k_layers=args.top_k_layers,
        )

        fig_path = MODEL_C_RESULTS_DIR / f"xai_causal_attention_{idx}.png"
        plot_causal_attention_heatmap(
            xai_result=xai_out,
            output_path=fig_path,
            sample_idx=idx,
            reference_answer=sample.get("reference", ""),
        )
        print(f"  [{idx}/{len(samples)}] Kaydedildi (300 DPI): {fig_path}")
        print(f"      Soru    : {xai_out['question']}")
        print(f"      Üretim  : {xai_out['generated_answer']}")

        xai_summary_records.append(
            {
                "sample_id": idx,
                "test_index": sample.get("test_index", -1),
                "tag": sample.get("tag", ""),
                "question": xai_out["question"],
                "reference_answer": sample.get("reference", ""),
                "generated_answer": xai_out["generated_answer"],
                "image_file": fig_path.name,
                "averaged_top_layers": xai_out["averaged_top_layers"],
                "question_subwords": xai_out["src_tokens"],
                "answer_subwords": xai_out["tgt_tokens"],
                "top_alignments": xai_out["top_alignments"],
            }
        )

    meta_path = MODEL_C_RESULTS_DIR / "xai_causal_attention_report.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(xai_summary_records, f, ensure_ascii=False, indent=2)
    print(f"[Model C XAI] Hizalama detay raporu kaydedildi: {meta_path}")


if __name__ == "__main__":
    main()
