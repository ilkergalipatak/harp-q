# G35 · Çıkış projeksiyonu (`down_proj`) yönü ve büyüklüğü tanı protokolü

7 Aralık 2026. Yalnız G34'ün eski kalibrasyon girdileri (`block-fit-inputs.i64`,
ilk 16 × 64 = 1.008 hedef) ve G34'ün mühürlü 73 tek-katman takası (katman 1'de 40,
katman 13'te 33). G33 veya başka hiçbir yeni/dış belge açılmaz.

## Soru

G34'te ham `SiLU(gate) × up` yerel hatası (`ΔSSE_raw`), yerel olarak iyileşen
25.699 gözlemin %44,53'ünde (11.443) gerçek sonraki-token NLL'sini artırdı.
Aynı 73.584 gözlemde, `down_proj` çarpımından sonraki şu sinyaller gerçek
`ΔNLL` işaretini ham yerel SSE'den daha iyi ayırıyor mu?

1. **Çıkış uzayı büyüklüğü (`down_sse`):** `‖W_down,d δ_d‖² − ‖W_down,r δ_r‖²`
2. **Ölçek-normalize çıkış büyüklüğü (`down_rel_sse`):** `down_sse / ‖h_out‖²`
3. **Artık akış norm değişimi (`resid_delta_norm2`):** `‖h_out + Δy_swap‖² − ‖h_out‖²`
4. **Çıkış yön iz düşümleri (`mlp_proj`, `skip_proj`):** `⟨y_mlp, Δy_swap⟩` ve `⟨h_skip, Δy_swap⟩`
5. **Üst kuramsal doğrusal tavan (`grad_dot`, yalnızca tanı referansı):** `⟨∂NLL/∂h_out, Δy_swap⟩`
   (çalışma anında erişilemeyen gelecek etiketi kullandığı için asla seçici kuralı yapılmaz;
   yalnızca birinci dereceden doğrusal yaklaşımın `ΔNLL`'nin ne kadarını açıkladığını gösterir).

## Doğrulama ve kabul şartları

- Bütün girdi dosyaları G34 SHA-256 kimlikleriyle doğrulanır (`model.gguf`, `libggml-base.so`,
  `census.json`, `catalog.bin`, `fit.json`, `block-fit-inputs.i64`, G34 `all_nll.npy`/`sse.npy`).
- Çapraz aygıt sayısal tanığı: hesaplanan sabit yolun `full_nll` ve ham `ΔSSE_raw` dizileri,
  G34'ün RTX 4090 GPU 0'da mühürlenen `full_nll.npy` ve `sse.npy` dosyalarıyla karşılaştırılır.
  Maksimum mutlak `full_nll` farkı `< 1e-3` nat ve ham `ΔSSE_raw` göreli farkı `< 1e-3`
  sağlanmazsa sonuç yorumlanmaz.
- Her sinyal için aynı eşikler (`SSE_EPS = 1e-8`, `NLL_EPS = 1e-4`) ile:
  ters-işaret oranı, kararlı hedeflerde işaret doğruluğu, AUROC, token-düzeyi ve çift-ortalaması
  Pearson korelasyonu hem toplamda hem katman 1 / katman 13 ayrı ve konum 0 hariç raporlanır.
- Bu bir genelleme, dil kalitesi veya gecikme iddiası değildir; bir sonraki iyileştirme
  adayının mekanizmasını seçmek için eski kalibrasyon tanısıdır.
