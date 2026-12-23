"""
Model C (ytu-ce-cosmos/turkish-gpt2-medium) PEFT/LoRA Eğitim, Kontrollü Deney,
Ablasyon Çalışması ve Aşırı Öğrenme (Overfitting) Analizi Betiği.

Proje Model Hiyerarşisi:
- Model A (Baseline) : TF-IDF + Kosinüs Benzerliği Bilgi Getirme (Retrieval)
- Model B (Sıfırdan) : Sıfırdan Seq2Seq Encoder-Decoder Transformer (2.2M Parametre)
- Model C (Pretrained): ytu-ce-cosmos/turkish-gpt2-medium (355M Decoder-Only Causal LM + LoRA)

Donanım ve Sayısal Kararlılık Optimizasyonları (RTX 3050 4 GB VRAM & Colab T4 15 GB VRAM):
- Ampere+ GPU'larda (ör. RTX 3050 SM 8.6) doğal bfloat16, Turing GPU'larda (ör. Colab T4 SM 7.5)
  float16 + GradScaler karma hassasiyet (AMP) otomatik seçilir.
- Eğitilebilir LoRA adaptör ağırlıkları float32 hassasiyetinde tutularak gradyan taşması önlenir.
- Gradient Checkpointing + Uzunluk Kovalamalı Dinamik Dolgulama + Gradient Accumulation
  (varsayılan batch=4 x accum=8 -> efektif batch=32) ile 355M model ~1.5 GB VRAM altında eğitilir.
- Eğitim ve hiperparametre/ablasyon seçimi sırasında test.json kesinlikle okunmaz.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    MODEL_C_RUNS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    create_train_val_dataloaders,
    load_gpt2_tokenizer,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EXPERIMENT_CSV_COLUMNS = [
    "timestamp",
    "stage",
    "exp_name",
    "model_name",
    "lr",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "target_modules",
    "freeze_lower_layers",
    "mask_prompt_loss",
    "optim",
    "scheduler",
    "precision",
    "batch_size",
    "grad_accum",
    "effective_batch_size",
    "max_source_len",
    "max_target_len",
    "epochs_ran",
    "best_epoch",
    "trainable_params",
    "trainable_pct",
    "best_train_loss",
    "best_train_ppl",
    "best_val_loss",
    "best_val_ppl",
    "num_beams",
    "repetition_penalty",
    "test_loss",
    "test_ppl",
    "bleu1",
    "bleu2",
    "bleu4",
    "rouge1",
    "rouge2",
    "rougel",
    "peak_vram_gb",
    "elapsed_sec",
    "adapter_path",
]


def str2bool(value: Any) -> bool:
    """CLI argümanlarında True/False, 1/0, yes/no değerlerini güvenle ayrıştırır."""
    if isinstance(value, bool):
        return value
    val = str(value).strip().lower()
    if val in {"true", "1", "yes", "y", "evet"}:
        return True
    if val in {"false", "0", "no", "n", "hayir", "hayır"}:
        return False
    raise argparse.ArgumentTypeError(
        f"Geçersiz boolean değer: '{value}' (True veya False kullanın)."
    )


def set_reproducibility(seed: int = RANDOM_SEED) -> None:
    """Tüm rastgelelik kaynaklarını (Python, NumPy, PyTorch, CUDA) sabitler."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def detect_compute_precision(load_in_8bit: bool = False) -> Tuple[torch.dtype, str, bool]:
    """
    Aktif donanıma göre en kararlı ve hızlı kayan nokta hassasiyetini belirler:
    - Ampere+ CUDA (ör. RTX 3050 SM 8.6): bfloat16 (GradScaler gerekmez, taşma yapmaz)
    - Turing CUDA (ör. Colab T4 SM 7.5): float16 + GradScaler
    - CPU: float32
    """
    if not torch.cuda.is_available():
        return torch.float32, "fp32_cpu", False
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, "bf16_amp" if not load_in_8bit else "int8_bf16", False
    return torch.float16, "fp16_amp" if not load_in_8bit else "int8_fp16", True


def log_environment_info(seed: int) -> Dict[str, Any]:
    """Python, PyTorch, Transformers, PEFT sürümlerini ve GPU donanım bilgisini loglar."""
    import peft
    import transformers

    try:
        import accelerate

        accel_ver = accelerate.__version__
    except ImportError:
        accel_ver = "N/A"

    gpu_info: Dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info.update(
            {
                "device_name": torch.cuda.get_device_name(0),
                "vram_gb": round(props.total_memory / (1024**3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
                "cuda_version": torch.version.cuda,
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            }
        )

    env_summary = {
        "seed": seed,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "accelerate": accel_ver,
        "gpu": gpu_info,
    }

    print("=" * 80)
    print("  MODEL C (ytu-ce-cosmos/turkish-gpt2-medium) — ORTAM VE DONANIM BİLGİSİ")
    print("=" * 80)
    print(f"  Random Seed    : {seed}")
    print(f"  Python         : {env_summary['python']} ({platform.system()} {platform.release()})")
    print(f"  PyTorch        : {env_summary['torch']} | CUDA: {gpu_info.get('cuda_version', 'CPU')}")
    print(
        f"  Kütüphaneler   : transformers={env_summary['transformers']}, "
        f"peft={env_summary['peft']}, accelerate={accel_ver}"
    )
    if gpu_info["cuda_available"]:
        print(
            f"  Aktif GPU      : {gpu_info['device_name']} "
            f"({gpu_info['vram_gb']} GB VRAM, SM {gpu_info['compute_capability']}, "
            f"BF16={gpu_info['bf16_supported']})"
        )
    else:
        print("  Aktif Cihaz    : CPU (Uyarı: Hızlı eğitim için CUDA GPU önerilir)")
    print("=" * 80)
    return env_summary


def resolve_gpt2_lora_targets(
    model: torch.nn.Module,
    target_modules_arg: str,
    freeze_lower_layers: bool,
) -> List[str]:
    """
    GPT-2 mimarisindeki LoRA hedef katmanlarını çözümler:
    - Varsayılan target_modules='c_attn,c_proj' (QKV dikkat projeksiyonu + çıkış projeksiyonları)
    - freeze_lower_layers=True ise (Mimari Ablasyon): Alt katmanlar (0 .. N/2 - 1) tamamen
      dondurulur ve LoRA yalnızca üst semantik bloklara (N/2 .. N - 1) uygulanır.
    """
    short_targets = [m.strip() for m in target_modules_arg.split(",") if m.strip()]
    if not short_targets:
        raise ValueError("--target_modules boş olamaz (ör. 'c_attn,c_proj' veya 'c_attn').")

    if not freeze_lower_layers:
        return short_targets

    n_layer = int(getattr(model.config, "n_layer", 24))
    start_layer = n_layer // 2
    target_set = set(short_targets)
    matched_modules: List[str] = []

    for module_name, module in model.named_modules():
        if not module_name.startswith("transformer.h."):
            continue
        parts = module_name.split(".")
        if len(parts) < 4 or not parts[2].isdigit():
            continue
        layer_idx = int(parts[2])
        leaf_name = parts[-1]
        if layer_idx >= start_layer and leaf_name in target_set and hasattr(module, "weight"):
            matched_modules.append(module_name)

    if not matched_modules:
        raise RuntimeError(
            f"Üst GPT-2 katmanlarında (>= {start_layer}) eşleşen modül bulunamadı: {short_targets}"
        )
    return matched_modules


def load_gpt2_for_training(
    model_name: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    target_modules_arg: str,
    freeze_lower_layers: bool,
    load_in_8bit: bool = False,
    gradient_checkpointing: bool = True,
) -> Tuple[torch.nn.Module, torch.dtype, str, bool, int, int, float]:
    """
    Önceden eğitilmiş Türkçe GPT-2 modelini 4 GB RTX 3050 / 15 GB T4 VRAM sınırlarına uygun
    hassasiyetle yükler, Conv1D uyumlu LoRA adaptörlerini ekler ve parametre özetini döndürür.
    """
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM

    amp_dtype, precision_tag, use_grad_scaler = detect_compute_precision(load_in_8bit=load_in_8bit)
    use_8bit = bool(load_in_8bit and torch.cuda.is_available())

    bnb_config = None
    if use_8bit:
        try:
            from transformers import BitsAndBytesConfig

            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        except Exception as exc:
            print(f"[Uyarı] 8-bit BitsAndBytes başlatılamadı ({exc}); {precision_tag} moduna geçiliyor.")
            use_8bit = False
            amp_dtype, precision_tag, use_grad_scaler = detect_compute_precision(load_in_8bit=False)

    print(f"[Model C] '{model_name}' yükleniyor (Hassasiyet={precision_tag})...")
    import transformers as _tf

    _dtype_kw = "dtype" if int(_tf.__version__.split(".")[0]) >= 5 else "torch_dtype"
    def _from_pretrained_cached(cls, name: str, **kw: Any) -> Any:
        try:
            return cls.from_pretrained(name, local_files_only=True, **kw)
        except Exception:
            return cls.from_pretrained(name, local_files_only=False, **kw)

    if use_8bit and bnb_config is not None:
        base_model = _from_pretrained_cached(
            AutoModelForCausalLM,
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            **{_dtype_kw: amp_dtype},
        )
        base_model.config.use_cache = False
        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=gradient_checkpointing,
        )
    else:
        base_model = _from_pretrained_cached(
            AutoModelForCausalLM,
            model_name,
            **{_dtype_kw: amp_dtype},
        )
        base_model.config.use_cache = False
        if torch.cuda.is_available():
            base_model.to("cuda")
        if gradient_checkpointing:
            if hasattr(base_model, "activation_checkpointing_enable"):
                base_model.activation_checkpointing_enable(
                    activation_checkpointing_kwargs={"use_reentrant": False}
                )
            else:
                base_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()

    resolved_targets = resolve_gpt2_lora_targets(
        model=base_model,
        target_modules_arg=target_modules_arg,
        freeze_lower_layers=freeze_lower_layers,
    )

    # GPT-2 dikkat/FFN katmanları Conv1D kullandığından fan_in_fan_out=True ayarlanır
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=resolved_targets,
        fan_in_fan_out=True,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    peft_model = get_peft_model(base_model, lora_config)

    # Sayısal kararlılık ve GradScaler uyumluluğu için eğitilebilir LoRA ağırlıklarını float32 tut
    for _, param in peft_model.named_parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.to(torch.float32)

    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())
    trainable_pct = 100.0 * trainable_params / max(1, total_params)

    print(
        f"[PEFT/LoRA] Eğitilebilir Parametre: {trainable_params:,} / {total_params:,} "
        f"(%{trainable_pct:.4f}) | r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}, "
        f"targets={target_modules_arg}, freeze_lower={freeze_lower_layers}"
    )
    return (
        peft_model,
        amp_dtype,
        precision_tag,
        use_grad_scaler,
        trainable_params,
        total_params,
        trainable_pct,
    )


def build_optimizer(
    model: torch.nn.Module,
    optim_name: str,
    lr: float,
    weight_decay: float,
) -> Tuple[torch.optim.Optimizer, str]:
    """LoRA parametreleri için seçilen optimizasyon algoritmasını (AdamW / Adafactor / 8-bit AdamW) kurar."""
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("Modelde eğitilebilir (requires_grad=True) parametre bulunamadı!")

    chosen = optim_name.lower()
    if chosen == "paged_adamw_8bit":
        if torch.cuda.is_available():
            try:
                import bitsandbytes as bnb

                return (
                    bnb.optim.PagedAdamW8bit(trainable_params, lr=lr, weight_decay=weight_decay),
                    "paged_adamw_8bit",
                )
            except Exception as exc:
                print(f"[Bilgi] paged_adamw_8bit kullanılamadı ({exc}), adamw_torch seçildi.")
        chosen = "adamw_torch"

    if chosen == "adafactor":
        from transformers.optimization import Adafactor

        return (
            Adafactor(
                trainable_params,
                lr=lr,
                scale_parameter=False,
                relative_step=False,
                warmup_init=False,
                weight_decay=weight_decay,
            ),
            "adafactor",
        )

    return (
        torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay),
        "adamw_torch",
    )


@torch.no_grad()
def evaluate_loss_and_ppl(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype = torch.float32,
) -> Tuple[float, float]:
    """
    Verilen DataLoader üzerinde maskelenmemiş (-100 olmayan) gerçek hedef cevap tokenları
    üzerinden ağırlıklı Cross-Entropy Loss ve Perplexity (PPL = exp(Loss)) hesaplar.
    """
    model.eval()
    total_token_loss = 0.0
    total_valid_tokens = 0
    use_autocast = device.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)

    for batch in dataloader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        # Causal LM kaydırması (shift_labels = labels[:, 1:]) sonrası geçerli hedef token sayısı
        valid_tokens = int((batch["labels"][:, 1:] != -100).sum().item())
        if valid_tokens == 0:
            continue

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=amp_dtype)
            if use_autocast
            else nullcontext()
        )
        with amp_ctx:
            outputs = model(**batch)
            loss_val = float(outputs.loss.detach().float().cpu().item())

        if not math.isfinite(loss_val):
            continue

        total_token_loss += loss_val * valid_tokens
        total_valid_tokens += valid_tokens

    avg_loss = total_token_loss / max(1, total_valid_tokens)
    ppl = math.exp(min(avg_loss, 20.0))
    return avg_loss, ppl


def generate_overfitting_report(
    history: List[Dict[str, Any]],
    best_epoch: int,
    lora_r: int,
    lora_dropout: float,
    weight_decay: float,
) -> str:
    """
    Yönerge Madde 11 ('Is the model overfitting? How do you know?') sorusunu
    elde edilen deneysel kayıp eğrilerine göre bilimsel olarak yanıtlar.
    """
    if not history:
        return "Eğitim geçmişi bulunamadı."

    first = history[0]
    best_row = next((r for r in history if r["epoch"] == best_epoch), history[-1])
    last = history[-1]
    best_gap = best_row["val_loss"] - best_row["train_loss"]
    last_gap = last["val_loss"] - last["train_loss"]

    if last["val_loss"] > best_row["val_loss"] + 0.03:
        status = (
            f"Epoch {best_epoch} sonrasında doğrulama kaybı {best_row['val_loss']:.4f}'ten "
            f"{last['val_loss']:.4f}'e yükselirken eğitim kaybı düşmeye devam etmiştir "
            f"(Genelleme Farkı: {last_gap:+.4f}). Bu durum geç epochlarda hafif aşırı öğrenme "
            f"(mild overfitting) başlangıcını göstermekte olup Early Stopping ve Best Checkpoint "
            f"(Epoch {best_epoch}) seçimiyle tamamen kontrol altına alınmıştır."
        )
    elif last_gap > 0.25:
        status = (
            f"Eğitim kaybı ({best_row['train_loss']:.4f}) doğrulama kaybının ({best_row['val_loss']:.4f}) "
            f"altına inerek {best_gap:+.4f} büyüklüğünde kontrollü bir genelleme farkı oluşturmuştur; "
            f"ancak doğrulama kaybı artmadığından yıkıcı bir aşırı öğrenme (severe overfitting) yoktur."
        )
    else:
        status = (
            f"Eğitim kaybı ({first['train_loss']:.4f} -> {best_row['train_loss']:.4f}) ve doğrulama kaybı "
            f"({first['val_loss']:.4f} -> {best_row['val_loss']:.4f}) paralel biçimde azalmış, genelleme "
            f"farkı ({best_gap:+.4f}) çok düşük kalmıştır. Model aşırı öğrenme göstermeden kararlı yakınsamıştır."
        )

    lines = [
        "=== YÖNERGE MADDE 11: AŞIRI ÖĞRENME (OVERFITTING) ANALİZİ — MODEL C ===",
        "Soru: Model aşırı öğreniyor mu? Nasıl anlıyoruz? (Is the model overfitting? How do you know?)",
        "",
        f"1. Yakınsama Özeti : Epoch 1 (Train Loss={first['train_loss']:.4f}, Val Loss={first['val_loss']:.4f}, "
        f"Val PPL={first['val_ppl']:.2f}) -> En İyi Epoch {best_epoch} (Train Loss={best_row['train_loss']:.4f}, "
        f"Val Loss={best_row['val_loss']:.4f}, Val PPL={best_row['val_ppl']:.2f}).",
        f"2. Teşhis ve Kanıt : {status}",
        f"3. Düzenlileştirme : 355M parametrenin yalnızca düşük dereceli LoRA alt-uzayı (r={lora_r}) eğitilmiş, "
        f"temel ağırlıklar dondurulmuş, LoRA Dropout ({lora_dropout}), AdamW Weight Decay ({weight_decay}) ve "
        f"Early Stopping uygulanarak aşırı öğrenme engellenmiştir.",
    ]
    return "\n".join(lines) + "\n"


def save_training_plots(
    history: List[Dict[str, Any]],
    best_epoch: int,
    output_path: Path,
    exp_title_suffix: str = "",
) -> None:
    """
    300 DPI çözünürlükte Model C Train vs. Validation Loss ve Train vs. Validation Perplexity
    eğrilerini (en iyi checkpoint dikey çizgiyle işaretli) kaydeder.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_ppl = [row["train_ppl"] for row in history]
    val_ppl = [row["val_ppl"] for row in history]

    best_row = next((r for r in history if r["epoch"] == best_epoch), history[-1])
    best_vloss = best_row["val_loss"]
    best_vppl = best_row["val_ppl"]

    title_extra = f" ({exp_title_suffix})" if exp_title_suffix else ""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    axes[0].plot(
        epochs,
        train_loss,
        marker="o",
        linewidth=2.3,
        color="#2563eb",
        label="Eğitim Kaybı (Train Loss)",
    )
    axes[0].plot(
        epochs,
        val_loss,
        marker="s",
        linewidth=2.3,
        color="#dc2626",
        label="Doğrulama Kaybı (Val Loss)",
    )
    axes[0].axvline(
        best_epoch,
        color="#059669",
        linestyle="--",
        linewidth=1.9,
        alpha=0.9,
        label=f"En İyi Checkpoint (Epoch {best_epoch}: {best_vloss:.4f})",
    )
    axes[0].set_title(
        f"Model C (Turkish-GPT2 LoRA) Eğitim/Doğrulama Kaybı{title_extra}",
        fontsize=10.8,
        fontweight="bold",
    )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Hedef Cevap Cross-Entropy Loss")
    axes[0].set_xticks(epochs)
    axes[0].grid(True, linestyle=":", alpha=0.65)
    axes[0].legend(frameon=True, fontsize=9)

    axes[1].plot(
        epochs,
        train_ppl,
        marker="o",
        linewidth=2.3,
        color="#7c3aed",
        label="Eğitim Perplexity (Train PPL)",
    )
    axes[1].plot(
        epochs,
        val_ppl,
        marker="s",
        linewidth=2.3,
        color="#ea580c",
        label="Doğrulama Perplexity (Val PPL)",
    )
    axes[1].axvline(
        best_epoch,
        color="#059669",
        linestyle="--",
        linewidth=1.9,
        alpha=0.9,
        label=f"En İyi Val PPL (Epoch {best_epoch}: {best_vppl:.2f})",
    )
    axes[1].set_title(
        f"Model C (Turkish-GPT2 LoRA) Perplexity Değişimi{title_extra}",
        fontsize=10.8,
        fontweight="bold",
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Perplexity (exp(Loss))")
    axes[1].set_xticks(epochs)
    axes[1].grid(True, linestyle=":", alpha=0.65)
    axes[1].legend(frameon=True, fontsize=9)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def append_experiment_row(csv_path: Path, row_data: Dict[str, Any]) -> None:
    """Deney veya değerlendirme sonucunu results/experiments_model_c.csv dosyasına ekler."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0

    clean_row = {col: row_data.get(col, "") for col in EXPERIMENT_CSV_COLUMNS}
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EXPERIMENT_CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(clean_row)


def save_history_csv(csv_path: Path, history: List[Dict[str, Any]]) -> None:
    """Epoch bazlı eğitim geçmişini CSV formatında kaydeder."""
    if not history:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(history[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Model C (ytu-ce-cosmos/turkish-gpt2-medium) PEFT/LoRA Eğitim ve Ablasyon Betiği"
    )
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        "--exp_name",
        type=str,
        default="gpt2_main",
        help="Deney adı (CSV ve checkpoint klasör etiketi)",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)

    # Uzunluk ve Batch Parametreleri (RTX 3050 4GB VRAM için güvenli varsayılanlar: 4 x 8 = 32)
    parser.add_argument("--max_source_len", type=int, default=DEFAULT_MAX_SOURCE_LEN)
    parser.add_argument("--max_target_len", type=int, default=DEFAULT_MAX_TARGET_LEN)
    parser.add_argument(
        "--per_device_train_batch_size",
        "--batch_size",
        dest="batch_size",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        "--eval_batch_size",
        dest="eval_batch_size",
        type=int,
        default=8,
    )
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--use_length_bucketing", type=str2bool, default=True)

    # Eğitim ve Optimizasyon Parametreleri
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-4,
        help="Öğrenme oranı (ör. 5e-5, 2e-4, 5e-4)",
    )
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.08)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument(
        "--optim",
        type=str,
        choices=["adamw_torch", "paged_adamw_8bit", "adafactor"],
        default="adamw_torch",
    )
    parser.add_argument("--scheduler", type=str, choices=["cosine", "linear"], default="cosine")
    parser.add_argument("--load_in_8bit", type=str2bool, default=False)
    parser.add_argument("--gradient_checkpointing", type=str2bool, default=True)

    # Kontrollü Deney ve Mimari Ablasyon Parametreleri
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank (ör. 8, 16, 32)")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha katsayısı")
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.1,
        help="LoRA dropout (ör. 0.0, 0.1, 0.25)",
    )
    parser.add_argument(
        "--target_modules",
        type=str,
        default="c_attn,c_proj",
        help="LoRA hedef modülleri ('c_attn,c_proj' veya 'c_attn')",
    )
    parser.add_argument(
        "--freeze_lower_layers",
        type=str2bool,
        default=False,
        help="True: Alt 12 katmanı dondurup yalnızca üst 12 katmana LoRA uygular",
    )
    parser.add_argument(
        "--mask_prompt_loss",
        type=str2bool,
        default=True,
        help="True: Soru şablonunu -100 ile maskeler | False: Tüm dizi üzerinde kayıp hesaplar",
    )

    # Early Stopping ve Kayıt Ayarları
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min_delta", type=float, default=1e-4)
    parser.add_argument("--log_every_steps", type=int, default=200)
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--update_global_best", type=str2bool, default=True)

    # Hızlı duman testi (smoke test) için isteğe bağlı alt-küme sınırı (0 = tam veri seti)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_val_samples", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_reproducibility(args.seed)
    env_info = log_environment_info(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_C_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    run_dir = Path(args.output_dir) if args.output_dir else (MODEL_C_RUNS_DIR / args.exp_name)
    global_best_dir = MODEL_C_BEST_DIR

    tokenizer = load_gpt2_tokenizer(args.model_name, padding_side="right")
    (
        model,
        amp_dtype,
        precision_tag,
        use_grad_scaler,
        trainable_params,
        total_params,
        trainable_pct,
    ) = load_gpt2_for_training(
        model_name=args.model_name,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules_arg=args.target_modules,
        freeze_lower_layers=args.freeze_lower_layers,
        load_in_8bit=args.load_in_8bit,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    train_ds, val_ds, train_loader, val_loader = create_train_val_dataloaders(
        tokenizer=tokenizer,
        data_dir=DATA_DIR,
        max_source_len=args.max_source_len,
        max_target_len=args.max_target_len,
        train_batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        mask_prompt_loss=args.mask_prompt_loss,
        use_length_bucketing=args.use_length_bucketing,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )

    eff_batch_size = args.batch_size * args.gradient_accumulation_steps
    steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    total_opt_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(total_opt_steps * args.warmup_ratio)

    optimizer, resolved_optim = build_optimizer(
        model=model,
        optim_name=args.optim,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    from transformers import get_scheduler

    lr_scheduler = get_scheduler(
        name=args.scheduler,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_opt_steps,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler) if device.type == "cuda" else None
    use_autocast = device.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)

    print(
        f"[Veri & Eğitim] Train={len(train_ds):,} | Val={len(val_ds):,} "
        f"(test.json izole edildi / okunmadı)"
    )
    print(
        f"[Optimizasyon] Optimizer={resolved_optim} | Scheduler={args.scheduler} "
        f"(warmup={warmup_steps}/{total_opt_steps}) | Batch={args.batch_size} x "
        f"Accum={args.gradient_accumulation_steps} (Efektif={eff_batch_size}) | "
        f"LR={args.lr} | Hassasiyet={precision_tag}"
    )

    # Eğitim öncesi (Epoch 0 / Pretrained Başlangıç) doğrulama kaybını ölçmek yerine doğrudan eğitime başla
    history: List[Dict[str, Any]] = []
    best_val_loss = float("inf")
    best_val_ppl = float("inf")
    best_train_loss = float("inf")
    best_train_ppl = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    nan_skipped_batches = 0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    train_start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_token_loss = 0.0
        running_valid_tokens = 0
        micro_steps_in_window = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            valid_tokens = int((batch["labels"][:, 1:] != -100).sum().item())
            if valid_tokens == 0:
                continue

            amp_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if use_autocast
                else nullcontext()
            )
            with amp_ctx:
                outputs = model(**batch)
                raw_loss = outputs.loss

            if not torch.isfinite(raw_loss):
                nan_skipped_batches += 1
                optimizer.zero_grad(set_to_none=True)
                micro_steps_in_window = 0
                print(f"  [Uyarı] Epoch {epoch} Step {step_idx}: NaN/Inf kayıp atlandı.")
                continue

            scaled_loss = raw_loss / args.gradient_accumulation_steps
            if scaler is not None and use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            loss_scalar = float(raw_loss.detach().float().cpu().item())
            running_token_loss += loss_scalar * valid_tokens
            running_valid_tokens += valid_tokens
            micro_steps_in_window += 1

            is_last_step = step_idx == len(train_loader)
            if micro_steps_in_window == args.gradient_accumulation_steps or is_last_step:
                trainable_p = [p for p in model.parameters() if p.requires_grad]
                if scaler is not None and use_grad_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_p, max_norm=args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_p, max_norm=args.max_grad_norm)
                    optimizer.step()

                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                micro_steps_in_window = 0

            if args.log_every_steps > 0 and (step_idx % args.log_every_steps == 0):
                cur_loss = running_token_loss / max(1, running_valid_tokens)
                cur_ppl = math.exp(min(cur_loss, 20.0))
                cur_lr = optimizer.param_groups[0]["lr"]
                vram_str = (
                    f" | PeakVRAM={torch.cuda.max_memory_allocated() / (1024**3):.2f}GB"
                    if torch.cuda.is_available()
                    else ""
                )
                print(
                    f"  [Epoch {epoch:02d}/{args.epochs:02d} | Adım {step_idx:04d}/{len(train_loader):04d}] "
                    f"Train Loss: {cur_loss:.4f} (PPL: {cur_ppl:.2f}) | LR: {cur_lr:.2e}{vram_str}",
                    flush=True,
                )

        train_loss = running_token_loss / max(1, running_valid_tokens)
        train_ppl = math.exp(min(train_loss, 20.0))

        val_loss, val_ppl = evaluate_loss_and_ppl(
            model=model,
            dataloader=val_loader,
            device=device,
            amp_dtype=amp_dtype,
        )
        epoch_sec = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]
        peak_vram = (
            round(torch.cuda.max_memory_allocated() / (1024**3), 3)
            if torch.cuda.is_available()
            else 0.0
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "generalization_gap": round(val_loss - train_loss, 4),
            "train_ppl": round(train_ppl, 2),
            "val_ppl": round(val_ppl, 2),
            "lr": float(f"{current_lr:.8f}"),
            "peak_vram_gb": peak_vram,
            "epoch_time_sec": round(epoch_sec, 2),
        }
        history.append(epoch_record)

        improved_tag = ""
        if val_loss < (best_val_loss - args.min_delta):
            best_val_loss = val_loss
            best_val_ppl = val_ppl
            best_train_loss = train_loss
            best_train_ppl = train_ppl
            best_epoch = epoch
            epochs_without_improvement = 0
            improved_tag = " [*En İyi Checkpoint*]"

            run_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(run_dir)
            tokenizer.save_pretrained(run_dir)

            checkpoint_meta = {
                "exp_name": args.exp_name,
                "base_model_name": args.model_name,
                "best_epoch": best_epoch,
                "best_val_loss": round(best_val_loss, 4),
                "best_val_ppl": round(best_val_ppl, 2),
                "best_train_loss": round(best_train_loss, 4),
                "best_train_ppl": round(best_train_ppl, 2),
                "hyperparameters": {
                    "lr": args.lr,
                    "lora_r": args.lora_r,
                    "lora_alpha": args.lora_alpha,
                    "lora_dropout": args.lora_dropout,
                    "target_modules": args.target_modules,
                    "freeze_lower_layers": args.freeze_lower_layers,
                    "mask_prompt_loss": args.mask_prompt_loss,
                    "optim": resolved_optim,
                    "scheduler": args.scheduler,
                    "precision": precision_tag,
                    "batch_size": args.batch_size,
                    "gradient_accumulation_steps": args.gradient_accumulation_steps,
                    "effective_batch_size": eff_batch_size,
                    "max_source_len": args.max_source_len,
                    "max_target_len": args.max_target_len,
                    "seed": args.seed,
                },
                "trainable_params": trainable_params,
                "total_params": total_params,
                "trainable_pct": round(trainable_pct, 4),
            }
            with (run_dir / "training_metadata.json").open("w", encoding="utf-8") as f:
                json.dump(checkpoint_meta, f, ensure_ascii=False, indent=2)
        else:
            epochs_without_improvement += 1

        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] "
            f"Train Loss: {train_loss:.4f} (PPL: {train_ppl:.2f}) | "
            f"Val Loss: {val_loss:.4f} (PPL: {val_ppl:.2f}) | "
            f"VRAM: {peak_vram:.2f}GB | Süre: {epoch_sec:.1f}s{improved_tag}",
            flush=True,
        )

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(
                f"[Early Stopping] Doğrulama kaybı {args.patience} epoch boyunca iyileşmedi. "
                f"Eğitim Epoch {epoch}'de durduruldu (En İyi Epoch: {best_epoch})."
            )
            break

    total_elapsed = time.time() - train_start_time
    final_peak_vram = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )

    # Küresel en iyi model klasörünü (models/gpt2_lora_best) güncelleme kontrolü
    is_full_dataset = args.max_train_samples == 0 and args.max_val_samples == 0
    if args.update_global_best and best_epoch > 0 and is_full_dataset:
        existing_best_loss = float("inf")
        existing_meta_path = global_best_dir / "training_metadata.json"
        if existing_meta_path.exists():
            try:
                with existing_meta_path.open("r", encoding="utf-8") as f:
                    existing_best_loss = float(json.load(f).get("best_val_loss", float("inf")))
            except Exception:
                existing_best_loss = float("inf")

        if best_val_loss < existing_best_loss or not existing_meta_path.exists():
            if global_best_dir.exists() and global_best_dir.resolve() != run_dir.resolve():
                shutil.rmtree(global_best_dir)
            if global_best_dir.resolve() != run_dir.resolve():
                shutil.copytree(run_dir, global_best_dir)
            print(f"[Best Model] Küresel en iyi Model C (GPT-2 LoRA) güncellendi: {global_best_dir}")

    overfitting_report = generate_overfitting_report(
        history=history,
        best_epoch=best_epoch,
        lora_r=args.lora_r,
        lora_dropout=args.lora_dropout,
        weight_decay=args.weight_decay,
    )

    runs_results_dir = MODEL_C_RESULTS_DIR / "runs"
    runs_results_dir.mkdir(parents=True, exist_ok=True)

    full_log = {
        "exp_name": args.exp_name,
        "environment": env_info,
        "precision": precision_tag,
        "peak_vram_gb": final_peak_vram,
        "total_time_sec": round(total_elapsed, 2),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_ppl": round(best_val_ppl, 2),
        "nan_skipped_batches": nan_skipped_batches,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(trainable_pct, 4),
        "overfitting_analysis": overfitting_report.strip(),
        "epochs": history,
    }

    exp_json_path = runs_results_dir / f"history_{args.exp_name}.json"
    exp_csv_path = runs_results_dir / f"history_{args.exp_name}.csv"
    exp_plot_path = runs_results_dir / f"training_curves_{args.exp_name}.png"

    with exp_json_path.open("w", encoding="utf-8") as f:
        json.dump(full_log, f, ensure_ascii=False, indent=2)
    save_history_csv(exp_csv_path, history)

    if history and best_epoch > 0:
        save_training_plots(
            history=history,
            best_epoch=best_epoch,
            output_path=exp_plot_path,
            exp_title_suffix=args.exp_name,
        )
        main_plot_path = MODEL_C_RESULTS_DIR / "gpt2_training_curves.png"
        if (args.exp_name == "gpt2_main" and is_full_dataset) or not main_plot_path.exists():
            save_training_plots(
                history=history,
                best_epoch=best_epoch,
                output_path=main_plot_path,
                exp_title_suffix="",
            )
            with (MODEL_C_RESULTS_DIR / "gpt2_training_history.json").open("w", encoding="utf-8") as f:
                json.dump(full_log, f, ensure_ascii=False, indent=2)
            save_history_csv(MODEL_C_RESULTS_DIR / "gpt2_training_history.csv", history)
            with (MODEL_C_RESULTS_DIR / "overfitting_analysis_model_c.txt").open("w", encoding="utf-8") as f:
                f.write(overfitting_report)

    # Kontrollü deney ve ablasyon tablosuna (results/experiments_model_c.csv) ekle (yalnızca tam koşular veya etiketli deneyler)
    experiments_csv = RESULTS_DIR / "experiments_model_c.csv"
    if is_full_dataset or args.exp_name.startswith("smoke_"):
        append_experiment_row(
            experiments_csv,
            {
                "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                "stage": "train" if is_full_dataset else "smoke_train",
                "exp_name": args.exp_name,
                "model_name": args.model_name,
                "lr": args.lr,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "lora_dropout": args.lora_dropout,
                "target_modules": args.target_modules,
                "freeze_lower_layers": args.freeze_lower_layers,
                "mask_prompt_loss": args.mask_prompt_loss,
                "optim": resolved_optim,
                "scheduler": args.scheduler,
                "precision": precision_tag,
                "batch_size": args.batch_size,
                "grad_accum": args.gradient_accumulation_steps,
                "effective_batch_size": eff_batch_size,
                "max_source_len": args.max_source_len,
                "max_target_len": args.max_target_len,
                "epochs_ran": len(history),
                "best_epoch": best_epoch,
                "trainable_params": trainable_params,
                "trainable_pct": round(trainable_pct, 4),
                "best_train_loss": round(best_train_loss, 4) if math.isfinite(best_train_loss) else "",
                "best_train_ppl": round(best_train_ppl, 2) if math.isfinite(best_train_ppl) else "",
                "best_val_loss": round(best_val_loss, 4) if math.isfinite(best_val_loss) else "",
                "best_val_ppl": round(best_val_ppl, 2) if math.isfinite(best_val_ppl) else "",
                "peak_vram_gb": final_peak_vram,
                "elapsed_sec": round(total_elapsed, 2),
                "adapter_path": str(run_dir.relative_to(MODELS_DIR.parent))
                if run_dir.is_relative_to(MODELS_DIR.parent)
                else str(run_dir),
            },
        )

    print("=" * 80)
    print(f"  MODEL C EĞİTİMİ TAMAMLANDI ({total_elapsed:.1f}s) — Deney: {args.exp_name}")
    print(
        f"  En İyi Epoch : {best_epoch} | Best Val Loss: {best_val_loss:.4f} | "
        f"Best Val PPL: {best_val_ppl:.2f} | Peak VRAM: {final_peak_vram:.2f} GB"
    )
    print(f"  Checkpoint   : {run_dir}")
    print(f"  Deney Tablosu: {experiments_csv}")
    print("=" * 80)


if __name__ == "__main__":
    main()
