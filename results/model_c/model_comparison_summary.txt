=== FİNAL RAPORU 3 MODELLİ KARŞILAŞTIRMA TABLOSU (TEST SETİ — 1,943 ÖRNEK) ===

| Model Yaklaşımı | Mimari Türü | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L | Test PPL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A: TF-IDF + Kosinüs Benzerliği** | İstatistiksel Bilgi Getirme (Baseline) | %11.96 | %7.81 | %3.28 | %14.15 | %6.59 | %13.37 | `Hesaplanamaz` |
| **Model B: Seq2Seq Transformer** | Sıfırdan Derin Öğrenme (Encoder-Decoder, 2.2M) | %4.26 | %2.48 | %0.23 | %5.80 | %1.49 | %5.89 | `181.23` |
| **Model C: Turkish-GPT2-Medium (LoRA)** | Transfer Öğrenme (Decoder-Only Causal LM, 355M) | %10.37 | %5.64 | %1.15 | %13.82 | %4.13 | %13.17 | `11.81` |
