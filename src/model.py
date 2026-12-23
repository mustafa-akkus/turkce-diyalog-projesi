import math
import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocessing import metin_temizle, SubwordBPETokenizer


class TfidfRetrievalBaseline:
    """
    TF-IDF + Kosinüs Benzerliği Tabanlı Bilgi Getirme (Retrieval) Referans Modeli.

    Çalışma Mantığı:
    1. Eğitim setindeki tüm sorular TF-IDF vektörlerine dönüştürülür.
    2. Kullanıcıdan yeni bir soru geldiğinde, aynı TF-IDF uzayına çevrilir.
    3. Gelen soru ile eğitimdeki tüm sorular arasında Kosinüs Benzerliği hesaplanır.
    4. En yüksek benzerliğe sahip eğitim sorusunun cevabı çıktı olarak döndürülür.
    """

    def __init__(self, ngram_range=(1, 2), max_features=25000):
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            sublinear_tf=True
        )
        self.egitim_tfidf_matrisi = None
        self.egitim_sorulari = []
        self.egitim_cevaplari = []
        self.egitim_temiz_cevaplari = []

    def fit(self, egitim_verisi):
        """
        Modeli eğitim verisi (train.json) üzerindeki sorularla eğitir (TF-IDF matrisini kurar).
        """
        temiz_sorular = [kayit["clean_input"] for kayit in egitim_verisi]
        self.egitim_sorulari = [kayit["input"] for kayit in egitim_verisi]
        self.egitim_cevaplari = [kayit["output"] for kayit in egitim_verisi]
        self.egitim_temiz_cevaplari = [kayit["clean_output"] for kayit in egitim_verisi]

        self.egitim_tfidf_matrisi = self.vectorizer.fit_transform(temiz_sorular)
        print(f"      TF-IDF Matrisi Boyutu: {self.egitim_tfidf_matrisi.shape}")

    def cevap_bul(self, kullanici_sorusu):
        """
        Tek bir kullanıcı sorusu için en yakın eğitim sorusunu ve cevabını döndürür.
        """
        temiz_sorgu = metin_temizle(kullanici_sorusu)
        sorgu_vektoru = self.vectorizer.transform([temiz_sorgu])

        benzerlikler = cosine_similarity(sorgu_vektoru, self.egitim_tfidf_matrisi).flatten()

        en_iyi_indeks = int(np.argmax(benzerlikler))
        en_yuksek_skor = float(benzerlikler[en_iyi_indeks])

        return {
            "sorgu": kullanici_sorusu,
            "eslesen_egitim_sorusu": self.egitim_sorulari[en_iyi_indeks],
            "tahmin_cevap": self.egitim_cevaplari[en_iyi_indeks],
            "tahmin_temiz_cevap": self.egitim_temiz_cevaplari[en_iyi_indeks],
            "benzerlik_skoru": en_yuksek_skor
        }

    def toplu_tahmin(self, temiz_sorular_listesi, batch_boyutu=500):
        """
        Değerlendirme (evaluate) aşamasında yüzlerce soruyu hızlıca tahmin etmek için
        mini-batch halinde kosinüs benzerliği hesaplar.
        """
        sorgu_matrisi = self.vectorizer.transform(temiz_sorular_listesi)
        en_iyi_indeksler = []
        en_yuksek_skorlar = []

        toplam = sorgu_matrisi.shape[0]
        for baslangic in range(0, toplam, batch_boyutu):
            bitis = min(baslangic + batch_boyutu, toplam)
            alt_matris = sorgu_matrisi[baslangic:bitis]

            benzerlik_matrisi = cosine_similarity(alt_matris, self.egitim_tfidf_matrisi)
            indeksler = np.argmax(benzerlik_matrisi, axis=1)
            skorlar = benzerlik_matrisi[np.arange(len(indeksler)), indeksler]

            en_iyi_indeksler.extend(indeksler.tolist())
            en_yuksek_skorlar.extend(skorlar.tolist())

        return en_iyi_indeksler, en_yuksek_skorlar

    def kaydet(self, dosya_yolu):
        joblib.dump(self, dosya_yolu)

    @staticmethod
    def yukle(dosya_yolu):
        return joblib.load(dosya_yolu)


class PositionalEncoding(nn.Module):
    """
    Sinüzoidal Konumsal Kodlama (Sinusoidal Positional Encoding - Vaswani et al., 2017).

    Neden kullanıyoruz?
    Transformer mimarisi RNN/LSTM gibi ardışık (recurrent) katmanlar içermediğinden
    kelimelerin cümle içindeki sırasını kendiliğinden bilemez. Farklı frekanslardaki
    sinüs ve kosinüs dalgalarıyla her konuma (pos) özgün bir vektör eklenir:
      PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
      PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
    """

    def __init__(self, d_model, dropout=0.1, max_len=512):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x boyutu: (batch_size, seq_len, d_model)
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class Seq2SeqTransformer(nn.Module):
    """
    Model A: Sıfırdan Dizi-Diziye (Seq2Seq) Encoder-Decoder Transformer Mimarisi.

    Mimari Bileşenler:
    1. Ortak Alt-Kelime Gömme Katmanı (Shared Subword Embedding) + sqrt(d_model) ölçekleme
    2. Sinüzoidal Konumsal Kodlama (Positional Encoding)
    3. Transformer Encoder (Çoklu Kafa Öz-Dikkat / Multi-Head Self-Attention + FFN)
    4. Transformer Decoder (Maskeli Öz-Dikkat + Encoder-Decoder Çapraz Dikkat + FFN)
    5. Ağırlık Paylaşımlı (Weight-Tied) Kelime Dağarcığı Çıkış Projeksiyonu (Linear)
    """

    def __init__(
        self,
        vocab_size,
        d_model=256,
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=512,
        dropout=0.15,
        pad_id=0,
        max_len=256,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        self.dim_feedforward = dim_feedforward
        self.dropout_rate = dropout
        self.pad_id = pad_id

        # Soru ve Cevap aynı Türkçe BPE alt-kelime uzayını paylaştığı için ortak Embedding
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout, max_len=max_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        self.fc_out = nn.Linear(d_model, vocab_size)
        self._agirliklari_baslat()

    def _agirliklari_baslat(self):
        # Vaswani et al. (2017) uyumlu başlatma: embedding * sqrt(d_model) birim varyansa (std=1.0) sahip olur
        nn.init.normal_(self.embedding.weight, mean=0.0, std=self.d_model ** -0.5)
        with torch.no_grad():
            self.embedding.weight[self.pad_id].fill_(0.0)
        nn.init.xavier_uniform_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)

    @staticmethod
    def nedensel_maske_olustur(seq_len, device):
        """
        Decoder'ın eğitim sırasında gelecekteki (sağdaki) kelimeleri görmesini
        engelleyen üst-üçgen nedensel maske (Causal / Look-Ahead Boolean Mask).
        """
        return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)

    def encode_source(self, src_ids):
        src_pad_mask = src_ids == self.pad_id
        src_emb = self.pos_encoder(self.embedding(src_ids) * math.sqrt(self.d_model))
        memory = self.encoder(src_emb, src_key_padding_mask=src_pad_mask)
        return memory, src_pad_mask

    def decode_features(self, tgt_ids, memory, src_pad_mask):
        tgt_len = tgt_ids.size(1)
        tgt_pad_mask = tgt_ids == self.pad_id
        tgt_causal_mask = self.nedensel_maske_olustur(tgt_len, tgt_ids.device)

        tgt_emb = self.pos_encoder(self.embedding(tgt_ids) * math.sqrt(self.d_model))
        out = self.decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_causal_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_pad_mask,
        )
        return out

    def decode_target(self, tgt_ids, memory, src_pad_mask):
        out = self.decode_features(tgt_ids, memory, src_pad_mask)
        return self.fc_out(out)

    def forward(self, src_ids, tgt_input_ids):
        """
        Teacher Forcing ile ileri besleme (Forward Pass):
        src_ids       : (batch_size, src_len)
        tgt_input_ids : (batch_size, tgt_len) -> <sos> ile başlayan hedef dizi
        Döndürür      : (batch_size, tgt_len, vocab_size) boyutunda ham olasılık (logit) tensörü
        """
        memory, src_pad_mask = self.encode_source(src_ids)
        logits = self.decode_target(tgt_input_ids, memory, src_pad_mask)
        return logits

    def forward_loss(self, src_ids, tgt_input_ids, tgt_target_ids):
        """
        Eğitim hızını artırmak için çıkış projeksiyonunu (fc_out: d_model -> vocab_size)
        yalnızca <pad> olmayan gerçek hedef tokenlar üzerinde hesaplar.
        """
        memory, src_pad_mask = self.encode_source(src_ids)
        features = self.decode_features(tgt_input_ids, memory, src_pad_mask)
        gecerli_maske = tgt_target_ids != self.pad_id
        gecerli_features = features[gecerli_maske]
        gecerli_hedefler = tgt_target_ids[gecerli_maske]
        logits = self.fc_out(gecerli_features)
        loss = nn.functional.cross_entropy(logits, gecerli_hedefler)
        return loss, int(gecerli_hedefler.numel())

    @torch.no_grad()
    def cevap_uret(self, soru_metni, tokenizer, max_input_len=40, max_output_len=56, repetition_penalty=1.25, device="cpu"):
        """
        Tek bir kullanıcı sorusu için Otoregresif (Autoregressive) yanıt üretimi.
        Tekrar Cezası (Repetition Penalty) ile erken dönem dil modellerinde sık görülen
        kelime tekrarı döngülerini engeller.
        """
        self.eval()
        src_ids = tokenizer.encode(soru_metni, max_len=max_input_len, add_special_tokens=True)
        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)

        memory, src_pad_mask = self.encode_source(src_tensor)
        uretilen_ids = [tokenizer.SOS_ID]

        for _ in range(max_output_len):
            tgt_tensor = torch.tensor([uretilen_ids], dtype=torch.long, device=device)
            logits = self.decode_target(tgt_tensor, memory, src_pad_mask)
            son_token_logits = logits[0, -1, :].clone()

            # Özel <pad> ve <unk> tokenlarının üretilmesini engelle
            son_token_logits[tokenizer.PAD_ID] = -1e9
            son_token_logits[tokenizer.UNK_ID] = -1e9
            if len(uretilen_ids) < 3:
                son_token_logits[tokenizer.EOS_ID] = -1e9

            # Tekrar Cezası (Repetition Penalty - Keskar et al., 2019) ve ardışık kelime tekrarı engelleme
            if len(uretilen_ids) > 1:
                son_token_logits[uretilen_ids[-1]] = -1e9
            if repetition_penalty > 1.0:
                for gecmis_id in uretilen_ids[1:]:
                    if son_token_logits[gecmis_id] > 0:
                        son_token_logits[gecmis_id] /= repetition_penalty
                    else:
                        son_token_logits[gecmis_id] *= repetition_penalty

            secilen_id = int(torch.argmax(son_token_logits).item())
            if secilen_id == tokenizer.EOS_ID:
                break
            uretilen_ids.append(secilen_id)

        cevap_metni = tokenizer.decode(uretilen_ids[1:], skip_special_tokens=True)
        return {
            "sorgu": soru_metni,
            "tahmin_cevap": cevap_metni,
            "tahmin_temiz_cevap": cevap_metni,
            "uretilen_token_sayisi": len(uretilen_ids) - 1,
        }

    @torch.no_grad()
    def toplu_uret(self, soru_listesi, tokenizer, batch_boyutu=64, max_input_len=40, max_output_len=42, repetition_penalty=1.25, device="cpu"):
        """
        Değerlendirme (evaluate) aşamasında yüzlerce soruyu mini-batch halinde
        hızlıca otoregresif olarak çözümler (Batch Greedy Decoding + Repetition Penalty).
        """
        self.eval()
        tum_cevaplar = []
        toplam = len(soru_listesi)

        for baslangic in range(0, toplam, batch_boyutu):
            bitis = min(baslangic + batch_boyutu, toplam)
            batch_sorular = soru_listesi[baslangic:bitis]
            bsz = len(batch_sorular)

            kodlanmis = [tokenizer.encode(s, max_len=max_input_len, add_special_tokens=True) for s in batch_sorular]
            max_s = max(len(x) for x in kodlanmis)
            src_padded = [x + [tokenizer.PAD_ID] * (max_s - len(x)) for x in kodlanmis]
            src_tensor = torch.tensor(src_padded, dtype=torch.long, device=device)

            memory, src_pad_mask = self.encode_source(src_tensor)

            tgt_ids = torch.full((bsz, 1), tokenizer.SOS_ID, dtype=torch.long, device=device)
            bitti_mi = torch.zeros(bsz, dtype=torch.bool, device=device)

            for adim in range(max_output_len):
                logits = self.decode_target(tgt_ids, memory, src_pad_mask)
                son_logits = logits[:, -1, :].clone()

                son_logits[:, tokenizer.PAD_ID] = -1e9
                son_logits[:, tokenizer.UNK_ID] = -1e9
                if adim < 2:
                    son_logits[:, tokenizer.EOS_ID] = -1e9

                if repetition_penalty > 1.0 and adim > 0:
                    for b in range(bsz):
                        if not bitti_mi[b]:
                            gecmis = torch.unique(tgt_ids[b, 1:])
                            pozitif = son_logits[b, gecmis] > 0
                            son_logits[b, gecmis] = torch.where(
                                pozitif,
                                son_logits[b, gecmis] / repetition_penalty,
                                son_logits[b, gecmis] * repetition_penalty,
                            )

                secilen = torch.argmax(son_logits, dim=-1, keepdim=True)
                tgt_ids = torch.cat([tgt_ids, secilen], dim=1)
                bitti_mi = bitti_mi | (secilen.squeeze(1) == tokenizer.EOS_ID)
                if torch.all(bitti_mi):
                    break

            for b in range(bsz):
                tum_cevaplar.append(tokenizer.decode(tgt_ids[b, 1:].tolist(), skip_special_tokens=True))

        return tum_cevaplar

    def parametre_sayisi(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def kaydet(self, dosya_yolu, ekstra_bilgi=None):
        paket = {
            "config": {
                "vocab_size": self.vocab_size,
                "d_model": self.d_model,
                "nhead": self.nhead,
                "num_encoder_layers": self.num_encoder_layers,
                "num_decoder_layers": self.num_decoder_layers,
                "dim_feedforward": self.dim_feedforward,
                "dropout": self.dropout_rate,
                "pad_id": self.pad_id,
            },
            "state_dict": self.state_dict(),
            "ekstra": ekstra_bilgi or {},
        }
        torch.save(paket, dosya_yolu)

    @classmethod
    def yukle(cls, dosya_yolu, device="cpu"):
        paket = torch.load(dosya_yolu, map_location=device, weights_only=False)
        model = cls(**paket["config"])
        model.load_state_dict(paket["state_dict"], strict=False)
        model.to(device)
        model.eval()
        return model, paket.get("ekstra", {})
