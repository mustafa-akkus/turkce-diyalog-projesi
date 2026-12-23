"""
Model C (ytu-ce-cosmos/turkish-gpt2-medium) Veri Seti, Ön İşleme, Prompt Şablonu ve
Uzunluk Kovalamalı Dinamik Dolgulama (Length-Bucketed Dynamic Padding) Modülü.

Proje Model Hiyerarşisi:
- Model A (Baseline) : TF-IDF + Kosinüs Benzerliği Bilgi Getirme (Retrieval)
- Model B (Sıfırdan) : Sıfırdan Eğitilen Seq2Seq Encoder-Decoder Transformer (2.2M)
- Model C (Pretrained): Önceden Eğitilmiş Türkçe GPT-2 (ytu-ce-cosmos/turkish-gpt2-medium,
                        355M Decoder-Only Causal LM) + PEFT/LoRA İnce Ayarı

Temel İlkeler:
1. Mevcut RANDOM_SEED=42 ile tekilleştirilmiş train.json (15.542), val.json (1.943)
   ve test.json (1.943) bölünmesi birebir kullanılır; yeni veri bölünmesi yapılmaz.
2. Veri Sızıntısı (Data Leakage) Koruması: Eğitim ve doğrulama yükleyicileri yalnızca
   train.json ve val.json dosyalarını okur; test.json yalnızca nihai değerlendirme
   (evaluate_gpt2.py / xai_gpt2.py) aşamasında salt-okunur biçimde çağrılır.
3. Önceden eğitilmiş Türkçe GPT-2'nin 50.257 alt-kelimelik Byte-Level BPE sözlüğü ile
   uyumu korumak için Türkçe büyük/küçük harfler (İ, I, Ş, Ğ, Ü, Ö, Ç) ve noktalama
   işaretleri korunur; yalnızca görünmez karakterler ve markdown kalıntıları temizlenir.
4. Nedensel Kayıp Maskeleme (Prompt Loss Masking): Eğitim sırasında soru şablonu
   ("Soru: ...\nCevap:") konumları -100 ile maskelenerek Cross-Entropy Loss ve
   Perplexity (PPL = exp(Loss)) yalnızca hedef cevap tokenları üzerinden hesaplanır.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple

# Transformers 5.x hub_kernels HTTP sorgularını (429 rate-limit ve yavaşlamayı) devre dışı bırak
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Tüm dosya yolları proje köküne göreli (Windows yerel ve Linux/Colab uyumlu)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_C_RUNS_DIR = MODELS_DIR / "gpt2_runs"
MODEL_C_BEST_DIR = MODELS_DIR / "gpt2_lora_best"
MODEL_C_RESULTS_DIR = RESULTS_DIR / "model_c"

DEFAULT_MODEL_NAME = "ytu-ce-cosmos/turkish-gpt2-medium"
RANDOM_SEED = 42
DEFAULT_MAX_SOURCE_LEN = 80
DEFAULT_MAX_TARGET_LEN = 96

PROMPT_PREFIX = "Soru: "
PROMPT_SUFFIX = "\nCevap:"

# Markdown kalıntılarını temizlerken Türkçe büyük/küçük harfleri ve noktalamayı koruyan desenler
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_MD_FENCE_RE = re.compile(r"```[\s\S]*?```")
_MD_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_MD_HEADING_RE = re.compile(r"(?m)^\s*#{1,6}\s+")
_MD_EMPH_RE = re.compile(r"(\*\*|__|\*|~~)")
_INVISIBLE_WS_RE = re.compile(r"[\u00a0\u200b\u200c\u200d\ufeff\r\t]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_gpt2_text(text: str) -> str:
    """
    Orijinal Türkçe büyük/küçük harf (İ, I, Ş, Ğ, Ü, Ö, Ç) ve noktalama yapısını korur;
    yalnızca görünmez karakterleri, markdown artıklarını ve fazla boşlukları temizler.
    """
    if not isinstance(text, str):
        return ""

    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _INVISIBLE_WS_RE.sub(" ", cleaned)

    cleaned = _MD_FENCE_RE.sub(" ", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _MD_INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MD_EMPH_RE.sub("", cleaned)

    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def format_qa_prompt(question: str) -> str:
    """Kullanıcı sorusunu Model C çıkarım şablonuna ('Soru: <soru>\\nCevap:') dönüştürür."""
    clean_q = clean_gpt2_text(question)
    return f"{PROMPT_PREFIX}{clean_q}{PROMPT_SUFFIX}"


def extract_answer_from_generated(full_text: str, prompt_text: Optional[str] = None) -> str:
    """
    Decoder-Only GPT-2 çıktısından yalnızca üretilen cevabı ayıklar;
    olası ikinci tur ('Soru:') taşmalarını keser.
    """
    text = full_text
    if prompt_text and text.startswith(prompt_text):
        text = text[len(prompt_text) :]
    elif "Cevap:" in text:
        text = text.split("Cevap:", 1)[1]

    # Model yeni bir 'Soru:' üretmeye başlarsa oradan kes
    for stop_marker in ("\nSoru:", "Soru:", "<|endoftext|>"):
        if stop_marker in text:
            text = text.split(stop_marker, 1)[0]

    return clean_gpt2_text(text)


def load_gpt2_tokenizer(
    model_name_or_path: str = DEFAULT_MODEL_NAME,
    padding_side: str = "right",
) -> PreTrainedTokenizerBase:
    """
    ytu-ce-cosmos/turkish-gpt2-medium için Byte-Level BPE AutoTokenizer yükler.
    GPT-2 varsayılan olarak pad_token tanımlamadığından eos_token (<|endoftext|>) atanır.
    - Eğitim/Loss hesaplamasında padding_side='right'
    - Toplu otoregresif üretimde (batch generate) padding_side='left' kullanılır.
    """
    from transformers import AutoTokenizer

    tokenizer = None
    for local_only in (True, False):
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name_or_path, use_fast=True, local_files_only=local_only
            )
            break
        except Exception:
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    model_name_or_path, use_fast=False, local_files_only=local_only
                )
                break
            except Exception:
                if not local_only:
                    raise

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tokenizer.padding_side = padding_side
    return tokenizer


def _read_json_records(json_path: Path) -> List[Dict[str, Any]]:
    if not json_path.exists():
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {json_path}")
    with json_path.open("r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError(f"Beklenen JSON formatı liste olmalıydı: {json_path}")
    return records


def load_train_val_splits(
    data_dir: Path = DATA_DIR,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Yalnızca eğitim (train.json) ve doğrulama (val.json) kümelerini okur.
    Veri sızıntısını önlemek için bu fonksiyonda test.json kesinlikle okunmaz.
    """
    train_path = Path(data_dir) / "train.json"
    val_path = Path(data_dir) / "val.json"
    return _read_json_records(train_path), _read_json_records(val_path)


def load_test_split(data_dir: Path = DATA_DIR) -> List[Dict[str, Any]]:
    """
    Yalnızca final değerlendirme (evaluate_gpt2.py / xai_gpt2.py) aşamasında
    salt-okunur olarak test.json kümesini yükler.
    """
    test_path = Path(data_dir) / "test.json"
    return _read_json_records(test_path)


def build_prompt_token_ids(
    tokenizer: PreTrainedTokenizerBase,
    clean_question: str,
    max_source_len: int = DEFAULT_MAX_SOURCE_LEN,
) -> Tuple[List[int], int, int]:
    """
    Soru metnini 'Soru: <soru>\\nCevap:' yapısında tokenize eder.
    Çok uzun sorularda '\\nCevap:' sonekinin asla kırpılmaması için yalnızca
    iç soru gövdesini kırpar.

    Döndürür:
        (prompt_ids, question_start_idx, question_end_idx)
    """
    prefix_ids = tokenizer.encode(PROMPT_PREFIX, add_special_tokens=False)
    suffix_ids = tokenizer.encode(PROMPT_SUFFIX, add_special_tokens=False)
    budget = max(8, max_source_len - len(prefix_ids) - len(suffix_ids))

    q_ids = tokenizer.encode(clean_question, add_special_tokens=False)
    if len(q_ids) > budget:
        # Çok turlu veya uzun bağlamlı sorularda hem başlangıç bağlamını hem son soru cümlesini koru
        head_len = budget // 2
        tail_len = budget - head_len
        q_ids = q_ids[:head_len] + q_ids[-tail_len:]

    prompt_ids = prefix_ids + q_ids + suffix_ids
    q_start = len(prefix_ids)
    q_end = q_start + len(q_ids)
    return prompt_ids, q_start, q_end


class TurkishGPT2QADataset(Dataset):
    """
    Decoder-Only Türkçe GPT-2 (Model C) için Nedensel Diyalog / Soru-Cevap Veri Seti.

    Her örnek şu dizilimle kodlanır:
        input_ids : [Soru: <soru>\\nCevap:] + [ <cevap><|endoftext|>]
        labels    : [-100, ..., -100]       + [ <cevap><|endoftext|>]  (mask_prompt_loss=True)

    Not: Cevap max_target_len sınırını aştığı için kırpılmışsa, modelin cümlenin
    ortasında erken durmayı (<|endoftext|>) öğrenmemesi için kırpılan dizinin sonuna
    yapay EOS eklenmez; yalnızca tam biten cevapların sonuna EOS eklenir.
    """

    def __init__(
        self,
        records: List[Dict[str, Any]],
        tokenizer: PreTrainedTokenizerBase,
        max_source_len: int = DEFAULT_MAX_SOURCE_LEN,
        max_target_len: int = DEFAULT_MAX_TARGET_LEN,
        mask_prompt_loss: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len
        self.mask_prompt_loss = mask_prompt_loss

        eos_id = tokenizer.eos_token_id
        if eos_id is None:
            raise ValueError("Tokenizer eos_token_id tanımlı olmalıdır.")

        self.raw_inputs: List[str] = []
        self.raw_outputs: List[str] = []
        self.input_ids: List[List[int]] = []
        self.labels: List[List[int]] = []
        self.prompt_lengths: List[int] = []
        self.answer_lengths: List[int] = []

        for rec in records:
            src = clean_gpt2_text(rec.get("input", ""))
            tgt = clean_gpt2_text(rec.get("output", ""))
            if not src or not tgt:
                continue

            prompt_ids, _, _ = build_prompt_token_ids(
                tokenizer=tokenizer,
                clean_question=src,
                max_source_len=max_source_len,
            )

            # GPT-2 Byte-Level BPE'de iki nokta (:) sonrasındaki doğal kelime başlangıcı boşlukludur
            raw_ans_ids = tokenizer.encode(f" {tgt}", add_special_tokens=False)
            if not raw_ans_ids:
                continue

            if len(raw_ans_ids) <= max_target_len - 1:
                ans_ids = raw_ans_ids + [eos_id]
            else:
                ans_ids = raw_ans_ids[:max_target_len]

            full_ids = prompt_ids + ans_ids
            if mask_prompt_loss:
                label_ids = ([-100] * len(prompt_ids)) + ans_ids
            else:
                label_ids = list(full_ids)

            self.raw_inputs.append(src)
            self.raw_outputs.append(tgt)
            self.input_ids.append(full_ids)
            self.labels.append(label_ids)
            self.prompt_lengths.append(len(prompt_ids))
            self.answer_lengths.append(len(ans_ids))

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        seq = self.input_ids[idx]
        return {
            "input_ids": seq,
            "attention_mask": [1] * len(seq),
            "labels": self.labels[idx],
        }

    def token_length_summary(self) -> Dict[str, float]:
        """Kaynak (prompt), hedef (cevap) ve toplam dizi alt-kelime istatistiklerini döndürür."""
        p_lens = np.array(self.prompt_lengths, dtype=np.int32)
        a_lens = np.array(self.answer_lengths, dtype=np.int32)
        t_lens = p_lens + a_lens
        if len(t_lens) == 0:
            return {"num_examples": 0}
        return {
            "num_examples": int(len(t_lens)),
            "prompt_mean": round(float(p_lens.mean()), 2),
            "prompt_p95": round(float(np.percentile(p_lens, 95)), 2),
            "answer_mean": round(float(a_lens.mean()), 2),
            "answer_p95": round(float(np.percentile(a_lens, 95)), 2),
            "total_mean": round(float(t_lens.mean()), 2),
            "total_p95": round(float(np.percentile(t_lens, 95)), 2),
            "total_max": int(t_lens.max()),
        }


class CausalQADataCollator:
    """
    Mini-batch içindeki en uzun diziye göre dinamik sağdan dolgulama (Dynamic Right-Padding)
    uygular; Tensor Core verimliliği için uzunluğu pad_to_multiple_of katına yuvarlar ve
    dolgu konumlarını labels içinde -100 ile maskeler.
    """

    def __init__(
        self,
        pad_token_id: int,
        pad_to_multiple_of: Optional[int] = 8,
    ) -> None:
        self.pad_token_id = int(pad_token_id)
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of and max_len % self.pad_to_multiple_of != 0:
            max_len = ((max_len // self.pad_to_multiple_of) + 1) * self.pad_to_multiple_of

        batch_size = len(features)
        input_ids = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)

        for i, feat in enumerate(features):
            seq_len = len(feat["input_ids"])
            input_ids[i, :seq_len] = torch.tensor(feat["input_ids"], dtype=torch.long)
            attention_mask[i, :seq_len] = 1
            labels[i, :seq_len] = torch.tensor(feat["labels"], dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class LengthBucketBatchSampler(Sampler[List[int]]):
    """
    Uzunluk Kovalamalı Mini-Batch Örnekleyici (Length-Bucketed Batch Sampler):
    Benzer uzunluktaki soru-cevap çiftlerini havuzlar (pool) içinde gruplayarak <pad>
    hesaplamasını ve GPU VRAM kullanımını önemli ölçüde düşürür; her epoch başında
    hem havuzları hem mini-batch sırasını rastgele karıştırarak SGD stokastikliğini korur.
    """

    def __init__(
        self,
        lengths: List[int],
        batch_size: int,
        shuffle: bool = True,
        seed: int = RANDOM_SEED,
        pool_multiplier: int = 32,
    ) -> None:
        self.lengths = lengths
        self.batch_size = max(1, batch_size)
        self.shuffle = shuffle
        self.seed = seed
        self.pool_size = self.batch_size * max(4, pool_multiplier)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self._epoch)
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(indices)

        ordered: List[int] = []
        for i in range(0, len(indices), self.pool_size):
            pool = indices[i : i + self.pool_size]
            pool.sort(key=lambda idx: self.lengths[idx], reverse=True)
            ordered.extend(pool)

        batches = [
            ordered[i : i + self.batch_size]
            for i in range(0, len(ordered), self.batch_size)
        ]
        if self.shuffle:
            rng.shuffle(batches)
        self._epoch += 1
        return iter(batches)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def create_train_val_dataloaders(
    tokenizer: PreTrainedTokenizerBase,
    data_dir: Path = DATA_DIR,
    max_source_len: int = DEFAULT_MAX_SOURCE_LEN,
    max_target_len: int = DEFAULT_MAX_TARGET_LEN,
    train_batch_size: int = 4,
    eval_batch_size: int = 8,
    mask_prompt_loss: bool = True,
    use_length_bucketing: bool = True,
    seed: int = RANDOM_SEED,
    num_workers: int = 0,
    max_train_samples: int = 0,
    max_val_samples: int = 0,
) -> Tuple[TurkishGPT2QADataset, TurkishGPT2QADataset, DataLoader, DataLoader]:
    """
    Eğitim ve doğrulama kümeleri için TurkishGPT2QADataset ve dinamik dolgulamalı
    DataLoader nesnelerini oluşturur. (test.json kesinlikle okunmaz!)
    """
    train_records, val_records = load_train_val_splits(data_dir=data_dir)
    if max_train_samples > 0:
        train_records = train_records[:max_train_samples]
    if max_val_samples > 0:
        val_records = val_records[:max_val_samples]

    train_dataset = TurkishGPT2QADataset(
        records=train_records,
        tokenizer=tokenizer,
        max_source_len=max_source_len,
        max_target_len=max_target_len,
        mask_prompt_loss=mask_prompt_loss,
    )
    val_dataset = TurkishGPT2QADataset(
        records=val_records,
        tokenizer=tokenizer,
        max_source_len=max_source_len,
        max_target_len=max_target_len,
        mask_prompt_loss=mask_prompt_loss,
    )

    collator = CausalQADataCollator(pad_token_id=tokenizer.pad_token_id)
    pin_memory = torch.cuda.is_available()

    if use_length_bucketing and len(train_dataset) > train_batch_size:
        train_lengths = [len(seq) for seq in train_dataset.input_ids]
        batch_sampler = LengthBucketBatchSampler(
            lengths=train_lengths,
            batch_size=train_batch_size,
            shuffle=True,
            seed=seed,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=collator,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
    else:
        gen = torch.Generator()
        gen.manual_seed(seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=train_batch_size,
            shuffle=True,
            collate_fn=collator,
            generator=gen,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_dataset, val_dataset, train_loader, val_loader


def create_test_dataloader(
    tokenizer: PreTrainedTokenizerBase,
    data_dir: Path = DATA_DIR,
    max_source_len: int = DEFAULT_MAX_SOURCE_LEN,
    max_target_len: int = DEFAULT_MAX_TARGET_LEN,
    eval_batch_size: int = 8,
    mask_prompt_loss: bool = True,
    num_workers: int = 0,
    max_test_samples: int = 0,
) -> Tuple[List[Dict[str, Any]], TurkishGPT2QADataset, DataLoader]:
    """
    Yalnızca nihai değerlendirme aşamasında test.json kümesi için Dataset ve DataLoader üretir.
    """
    test_records = load_test_split(data_dir=data_dir)
    if max_test_samples > 0:
        test_records = test_records[:max_test_samples]

    test_dataset = TurkishGPT2QADataset(
        records=test_records,
        tokenizer=tokenizer,
        max_source_len=max_source_len,
        max_target_len=max_target_len,
        mask_prompt_loss=mask_prompt_loss,
    )
    collator = CausalQADataCollator(pad_token_id=tokenizer.pad_token_id)
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return test_records, test_dataset, test_loader


def decode_single_token_readable(tokenizer: PreTrainedTokenizerBase, token_id: int) -> str:
    """
    GPT-2 Byte-Level BPE tekil token ID'lerini XAI ısı haritası eksenlerinde bozuk
    Mojibake ('Ä±', 'ÅŸ') olmadan okunaklı UTF-8 Türkçe alt-kelime etiketine çevirir.
    """
    if token_id == tokenizer.eos_token_id:
        return "<eos>"
    text = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
    text = text.replace("\n", "\\n")
    if text.startswith(" "):
        text = "·" + text[1:]
    return text if text.strip("·") else (text or f"[{token_id}]")


def decode_token_list_readable(
    tokenizer: PreTrainedTokenizerBase,
    token_ids: List[int],
) -> List[str]:
    """
    Byte-Level BPE'de 2-baytlık Türkçe karakterlerin (ör. ğ, ş, ı, İ) nadir durumlarda
    iki ardışık byte-token'a bölünmesi halinde UTF-8 baytlarını güvenle etiketler.
    """
    labels: List[str] = []
    for tid in token_ids:
        lbl = decode_single_token_readable(tokenizer, tid)
        if "\ufffd" in lbl:
            raw_tok = tokenizer.convert_ids_to_tokens(tid)
            lbl = f"<{raw_tok}>"
        labels.append(lbl)
    return labels


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Model C (Turkish-GPT2-Medium) veri seti ve prompt/maskeleme doğrulama aracı"
    )
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--max_source_len", type=int, default=DEFAULT_MAX_SOURCE_LEN)
    parser.add_argument("--max_target_len", type=int, default=DEFAULT_MAX_TARGET_LEN)
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    print(f"[dataset_gpt2] Proje Kök Dizini : {PROJECT_ROOT}")
    train_recs, val_recs = load_train_val_splits()
    print(
        f"[dataset_gpt2] Bölünme Kontrolü : Train={len(train_recs):,} | "
        f"Val={len(val_recs):,} (test.json izole edildi / okunmadı)"
    )

    sample = train_recs[0]
    print(f"[dataset_gpt2] Örnek Prompt     :\n{format_qa_prompt(sample['input'])} {clean_gpt2_text(sample['output'])}")

    tok = load_gpt2_tokenizer(args.model_name)
    tr_ds, va_ds, tr_loader, _ = create_train_val_dataloaders(
        tokenizer=tok,
        max_source_len=args.max_source_len,
        max_target_len=args.max_target_len,
        train_batch_size=args.batch_size,
    )
    print(f"[dataset_gpt2] Train Token Özeti: {tr_ds.token_length_summary()}")
    print(f"[dataset_gpt2] Val Token Özeti  : {va_ds.token_length_summary()}")

    first_batch = next(iter(tr_loader))
    valid_lbls = int((first_batch["labels"][:, 1:] != -100).sum().item())
    print(
        f"[dataset_gpt2] İlk Dinamik Batch -> input_ids: {tuple(first_batch['input_ids'].shape)}, "
        f"labels: {tuple(first_batch['labels'].shape)}, geçerli hedef token: {valid_lbls}"
    )
