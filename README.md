# Türkçe Transformer Tabanlı Diyalog Ajanı (Deliverable 3 — Model A vs. Model B vs. Model C)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_%26_AMP-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Turkish--GPT2--Medium_%2B_LoRA-FFD21E?logo=huggingface&logoColor=black)
![Dataset](https://img.shields.io/badge/Dataset-19%2C428_Unique_Pairs-blue)

> **🇬🇧 English Summary:** An end-to-end comparative **Turkish Question-Answering & Multi-Turn Dialogue System** developed for the *Introduction to Deep Learning* course at **Atatürk University (Department of AI & Data Engineering)**. Built on the `sixfingerdev/turkish-qa-multi-dialog-dataset` (`19,428` deduplicated QA pairs, `RANDOM_SEED = 42`, strict `80% / 10% / 10%` train/val/test isolation), this project compares three distinct paradigms:
> - **Model A (Statistical Retrieval Baseline):** `TfidfRetrievalBaseline` — unigram/bigram sublinear TF-IDF + Cosine Similarity.
> - **Model B (From-Scratch Deep Learning):** `Seq2SeqTransformer` — `2.2M`-parameter Encoder-Decoder Transformer trained from scratch with a custom `6,000`-token Turkish Subword BPE tokenizer (`<unk>` rate `0.0007%`).
> - **Model C (Transfer Learning / Fine-Tuning):** `ytu-ce-cosmos/turkish-gpt2-medium` (`355M`-parameter pure Turkish Decoder-Only Causal LM, `50,257` Byte-Level BPE vocabulary) fine-tuned with **PEFT / LoRA**, prompt-masked Causal Cross-Entropy (`-100` on question prompt tokens), and Length-Bucketed Dynamic Padding.

**Öğrenci:** Mustafa Can Akkuş (`240711004`)  
**Bölüm:** Atatürk Üniversitesi — Yapay Zeka ve Veri Mühendisliği  
**Ders:** Derin Öğrenmeye Giriş  
**Öğretim Üyesi:** Prof. Dr. Afshin Ebrahimi  
**GitHub Deposu:** [https://github.com/mustafa-akkus/turkce-diyalog-projesi](https://github.com/mustafa-akkus/turkce-diyalog-projesi)  

---

## 🏗️ 3 Modelli Deneysel Karşılaştırma Mimarisi

| Kod | Model Yaklaşımı | Mimari Ailesi | Parametre / Sözlük | Eğitim Yöntemi |
| :---: | :--- | :--- | :--- | :--- |
| **Model A** | **TF-IDF + Kosinüs Benzerliği** | İstatistiksel Bilgi Getirme (Baseline) | `25,000` unigram+bigram özellik | Eğitim sorularından en yakın komşu geri çağırma |
| **Model B** | **Seq2Seq Transformer** | Sıfırdan Encoder-Decoder Transformer | `2,204,528` eğitilebilir / `6,000` BPE | Sıfırdan Teacher Forcing (`8` epoch, AdamW + Cosine LR) |
| **Model C** | **`ytu-ce-cosmos/turkish-gpt2-medium` (LoRA)** | Önceden Eğitilmiş Decoder-Only Causal LM | `~359M` toplam (`4,325,376` LoRA — `%1.20`) / `50,257` BPE | PEFT/LoRA + Nedensel Cevap Maskeleme (`-100`) + AMP (`bf16`/`fp16`) |

---

## 📊 Test Seti (`1.943` Örnek) Deneysel Sonuçları

<p align="center">
  <img src="results/model_c/gpt2_training_curves.png" width="49%" alt="Model C Eğitim ve Doğrulama Eğrileri" />
  <img src="results/model_c/model_comparison_3way.png" width="49%" alt="3 Modelli Performans Karşılaştırması" />
</p>

| Model Yaklaşımı | Mimari Türü | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L | Test PPL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A: TF-IDF + Kosinüs Benzerliği** | İstatistiksel Bilgi Getirme (Baseline) | `%11.96` | `%7.81` | `%3.28` | `%14.15` | `%6.59` | `%13.37` | `Hesaplanamaz` |
| **Model B: Seq2Seq Transformer** | Sıfırdan Derin Öğrenme (Encoder-Decoder, 2.2M) | `%4.26` | `%2.48` | `%0.23` | `%5.80` | `%1.49` | `%5.89` | `181.23` |
| **Model C: Turkish-GPT2-Medium (LoRA)** | Transfer Öğrenme (Decoder-Only Causal LM, 355M) | **`%10.37`** | **`%5.64`** | **`%1.15`** | **`%13.82`** | **`%4.13`** | **`%13.17`** | **`11.81`** |

---

## 📁 Klasör Yapısı

```text
turkce-diyalog-projesi/
├── README.md
├── requirements.txt
├── calistir.bat                  # Tek tıkla eğitim, değerlendirme, XAI ve 3 modelli sohbet menüsü
├── data/                         # Ham veri (data.json) ve RANDOM_SEED=42 bölünmesi (train/val/test.json)
├── notebooks/
│   ├── Seq2Seq_Transformer_Colab_Egitim.ipynb       # Model A & Model B Colab eğitim defteri
│   └── Model_C_Turkish_GPT2_Colab_Egitim.ipynb      # Model C (Turkish-GPT2 LoRA) eğitim, ablasyon & XAI defteri
├── src/
│   ├── preprocessing.py          # Türkçe I/ı-İ/i dönüşümü, tekilleştirme, BPE Tokenizer ve EDA
│   ├── model.py                  # Model A (TfidfRetrievalBaseline) ve Model B (Seq2SeqTransformer)
│   ├── train.py                  # Model A ve Model B eğitim ve Loss/PPL grafik betiği
│   ├── evaluate.py               # Model A ve Model B BLEU/ROUGE/PPL değerlendirme betiği
│   ├── dataset_gpt2.py           # Model C veri sızıntısı korumalı prompt, -100 maskeleme ve dinamik batch modülü
│   ├── train_gpt2.py             # Model C PEFT/LoRA eğitim, kontrollü deney, ablasyon ve overfitting analizi
│   ├── evaluate_gpt2.py          # 3 modelli (A vs B vs C) test değerlendirme, decoding ablasyonu ve hata analizi
│   ├── xai_gpt2.py               # Model C Explainable AI (XAI) soru->cevap nedensel öz-dikkat ısı haritaları
│   └── inference.py              # 3 modelle yan yana canlı sohbet ve hızlı karşılaştırmalı demo betiği
├── models/                       # Eğitilmiş ağırlıklar (tfidf_baseline.pkl, seq2seq_transformer.pt, gpt2_lora_best/)
├── results/                      # EDA grafikleri, Loss/PPL eğrileri, experiments_model_c.csv ve results/model_c/
└── report/                       # Teslim raporları (Deliverable 2, Deliverable 3 Final Raporu ve Deliverable 4 Sunumu PPTX/PDF)
```

---

## ⚙️ Tekrarlanabilirlik (Reproducibility — Yönerge Madde 15)

* **Sabit Tohum (Random Seed):** `RANDOM_SEED = 42` (Python `random`, `NumPy`, `PyTorch CPU/CUDA`, deterministik `cuDNN` ve veri bölünmesi).
* **Veri Sızıntısı Koruması:** `data/test.json` (`1.943` örnek) hiçbir eğitim veya hiperparametre/ablasyon seçiminde okunmaz; yalnızca `evaluate_gpt2.py` ve `xai_gpt2.py` içinde salt-okunur olarak açılır.
* **Test Edilen Ortam:**
  * **Python:** `3.10+` (Yerel test ortamı: `Python 3.14.6`, sanal ortam `.venv/`)
  * **PyTorch & Kütüphaneler:** `torch 2.11.0+cu128`, `transformers`, `peft`, `accelerate`, `scikit-learn`
  * **Donanım:** Yerel **NVIDIA GeForce RTX 3050 Laptop GPU (`4 GB VRAM`, Ampere `bfloat16`)** ve **Google Colab NVIDIA T4 (`15 GB VRAM`, `float16`)**.

---

## 🚀 Projeyi Çalıştırma Adımları

### 1. Ortam Kurulumu
```bash
pip install -r requirements.txt
```
*(Yerel Windows ortamında CUDA destekli `.venv` otomatik olarak `calistir.bat` tarafından kullanılır.)*

### 2. Model A (TF-IDF Baseline) ve Model B (Sıfırdan Seq2Seq) Eğitimi
```bash
python src/preprocessing.py
python src/train.py --model all --epochs 8
python src/evaluate.py --model all
```

### 3. Model C (`ytu-ce-cosmos/turkish-gpt2-medium` LoRA) Eğitimi
```bash
python src/train_gpt2.py --exp_name gpt2_main --epochs 4 --lr 2e-4 --lora_r 16 --lora_alpha 32 --lora_dropout 0.1
```

### 4. Kontrollü Deneyler ve Mimari Ablasyon Çalışması (Yönerge Madde 9 & 12)
```bash
# Öğrenme Oranı (LR) Deneyleri
python src/train_gpt2.py --exp_name ablation_lr_5e-5 --epochs 3 --lr 5e-5
python src/train_gpt2.py --exp_name ablation_lr_5e-4 --epochs 3 --lr 5e-4

# LoRA Rank & Dropout Ablasyonu
python src/train_gpt2.py --exp_name ablation_lora_r8 --epochs 3 --lora_r 8 --lora_alpha 16
python src/train_gpt2.py --exp_name ablation_no_dropout --epochs 3 --lora_dropout 0.0

# Mimari Katman Dondurma & Hedef Modül Ablasyonu
python src/train_gpt2.py --exp_name ablation_freeze_lower12 --epochs 3 --freeze_lower_layers True
python src/train_gpt2.py --exp_name ablation_attn_only --epochs 3 --target_modules c_attn
```

### 5. 3 Modelli Nihai Test Değerlendirmesi, Decoding Ablasyonu ve Zorunlu Hata Analizi
```bash
# Zero-Shot (İnce Ayarsız) Pretrained GPT-2 Baz Ölçümü
python src/evaluate_gpt2.py --exp_name eval_zeroshot --zero_shot True --save_main_artifacts False

# Fine-Tuned Model C Nihai Test + 3 Modelli Tablo/Grafik + 5 Doğru / 5 Yanlış Hata Analizi
python src/evaluate_gpt2.py --exp_name eval_lora_beam4_rep1.2 --num_beams 4 --repetition_penalty 1.2 --save_main_artifacts True
```

### 6. Explainable AI (XAI) Nedensel Öz-Dikkat Isı Haritaları (Yönerge Madde 13)
```bash
python src/xai_gpt2.py --num_samples 4 --num_beams 4 --repetition_penalty 1.2
```

### 7. 3 Modelli Karşılaştırmalı Demo ve Canlı Sohbet
```bash
# 5 örnek soruyla Model A, Model B ve Model C yan yana demo
python src/inference.py --demo

# Terminalden 3 modelle canlı sohbet
python src/inference.py --model compare
```
