# G35 · `down_proj` çıkış yönü ve büyüklüğü, token düzeyinde ΔNLL işaretini ayırmıyor

**7 Aralık 2026 — yalnız eski kalibrasyon (G34'ün 73 takası × 1.008 hedef = 73.584 gözlem); G33 veya yeni belge açılmadı.**

[Ön kayıtlı G35 protokolünde](MISTRAL_DOWN_SWAP_PROTOCOL.md) sorulan ana soru:
paket değişiminin `down_proj` çarpımından sonraki çıkış büyüklüğü veya artık-akış yönü,
sonraki-token NLL işaretini ham yerel `SiLU(gate) × up` SSE'sinden daha iyi ayırıyor mu?

**Yanıt: Hayır.** Çıkış projeksiyonu sonrası büyüklük (`down_sse`), ölçek-normalize
çıkış büyüklüğü (`down_rel_sse`) ve artık-akış / MLP yön iz düşümleri
(`resid_delta_norm2`, `mlp_proj`, `skip_proj`) tek-token düzeyinde rastgele sınırdan
(AUROC ≈ 0,50, ters-işaret ≈ %44,7–%45,5) kurtulamadı. Buna karşılık yalnızca kuramsal
tavan olarak hesaplanan birinci dereceden gradyan iç çarpımı (`grad_dot = ⟨∂NLL/∂h_out, Δy⟩`),
katman 13'te AUROC'u **0,503 → 0,783**'e, işaret doğruluğunu **%50,5 → %73,7**'ye çıkardı.

## Tüm 73.584 gözlemde sinyal karşılaştırması

| Sinyal | İyileşme tahmini (`s < −1e−8`) | Ters işaret (`ΔNLL > 1e−4`) | Kararlı işaret doğruluğu | Kararlı AUROC | Token Pearson $r$ | Çift-ort. Pearson $r$ |
|---|---:|---:|---:|---:|---:|---:|
| `raw_sse` (G34 kontrolü) | 25.699 | %44,53 | %50,41 | 0,5058 | +0,4184 | +0,9300 |
| `down_sse` (`‖W_down,d δ_d‖² − ‖W_down,r δ_r‖²`) | 24.936 | %44,68 | %50,37 | 0,5057 | +0,4188 | +0,9317 |
| `down_rel_sse` (`down_sse / ‖h_out‖²`) | 24.726 | %44,68 | %50,36 | 0,5035 | +0,3039 | +0,9707 |
| `resid_delta_norm2` (`‖h_out+Δy‖² − ‖h_out‖²`) | 40.585 | %45,48 | %49,44 | 0,4911 | −0,4156 | −0,9360 |
| `mlp_proj` (`⟨y_mlp, Δy⟩`) | 62.822 | %45,24 | %49,42 | 0,4941 | −0,4161 | −0,9357 |
| `skip_proj` (`⟨h_skip, Δy⟩`) | 38.834 | %45,33 | %49,61 | 0,4950 | +0,4997 | +0,9343 |
| `grad_dot` (ayrıcalıklı doğrusal tavan) | 36.572 | **%27,73** | **%69,09** | **0,7221** | +0,6032 | −0,3729 |

### Katman 13 ayrıntısı (33.264 gözlem; konum-0 aşırılıkları olmadan)

Katman 1'deki devasa konum-0 aktivasyon sıçramaları olmadan bakıldığında ayrım tamamen netleşir:
- Çalışma anında hesaplanabilir tüm ileri-geçiş sinyalleri (`raw_sse`, `down_sse`, `down_rel_sse`, `resid_delta_norm2`, `mlp_proj`, `skip_proj`): AUROC **0,4896–0,5034**, token korelasyonu **$r \in [-0,014; +0,012]$** (sıfır ayrım gücü).
- `grad_dot` (gerçek `∂NLL/∂h_out` ile iç çarpım): ters-işaret oranı **%24,64**, kararlı işaret doğruluğu **%73,67**, AUROC **0,7826**, token $r = +0,6819$, çift-ortalaması $r = +0,7610$ (konum ≥1 için $r_{\text{case}} = +0,8305$).

**Mekanizma açıklaması:** Tek bir tokendaki `ΔNLL` işareti, yönsüz hata karesinden (`‖Δy‖²`) değil,
hatanın bilinmeyen gelecek hedefin kayıp gradyanı üzerindeki **birinci dereceden işaretli iz düşümünden**
(`⟨g_i, Δy⟩`) doğuyor. Dolayısıyla tek katmandaki çalışma-anı ileri-geçiş sinyalleriyle token bazında
grup takası yapmak yapısal olarak ~%50 işaret sınırına takılıyor.

## Yan bulgu: G03 sabit maskesinin katmanlar arası ölçek hatası (32 katman dökümü)

Aynı tam 32-katman ileri+geri geçişte tüm 448 grubun (`32 × 14`) kayıp duyarlılığı ölçüldü ve
**çok büyük bir katman-içi/katmanlar-arası ölçek bozulması** ortaya çıktı:

- Kayıp gradyanı kare normu `‖∂NLL/∂h_out‖²` erken katmanlarda (`L00 = 17.004`, `L01 = 9.970`,
  `L02 = 5.892`, `L03 = 3.021`, `L05 = 745`) geç katmanlara göre (`L28 = 7,1`, `L30 = 2,5`,
  `L31 = 2,7`) **1.000×–6.800× daha büyük**.
- Ham `raw_sse` bu ölçek farkını yok saydığı için G03'ün sabit maskesi (`84E + 133O = 229.462.016 B`):
  - **Erken tek katmanları (`L03, L05, L07, L09, L11`) tamamen 2-bit'te (`0/14`)** bıraktı;
  - Bütçenin **84 paketini (82,9 MiB/token)** zaten `3,06-bit` olan geç çift katmanları (`L20..L30`,
    Fisher `grad_2nd = 0,00008–0,00011`) `4-bit`'e çıkarmaya harcadı; oysa erken tek katmanların
    `2-bit → 3,06-bit` Fisher duyarlılığı (`0,00066–0,084`) ve göreli artık-akış hatası (`down_rel`)
    **6×–15× daha yüksek**.

## Doğrulama, çapraz aygıt tanığı ve kanıtlar

- Çalışma ortamı: WSL2 Linux, AMD Threadripper PRO 9955WX (16 iş parçacığı), PyTorch 2.7.1+cu126,
  deterministik FP32. (4× RTX 4090 kartında harici Windows `llama-server.exe` çalıştığı için GPU'lara
  dokunulmadı; CPU süresi GPU hızı olarak raporlanmaz.)
- **G34 GPU-0 çapraz aygıt sayısal tanığı:** Aynı sabit yolun 1.008 hedef `full_nll` farkı
  ortalamada **2,80 × 10⁻⁶ nat** (maks. **4,08 × 10⁻⁴ nat** < 1e−3 eşiği); 73.584 ham `SSE`
  göreli farkı maks. **2,77 × 10⁻⁵**; 32 katmanın tamamında adjoint gradyan özdeşliği
  `⟨g_out, W_down Δz⟩ == ⟨W_down^T g_out, Δz⟩` maks. **1,55 × 10⁻⁷**; log-normalizasyon vs
  `cross_entropy` maks. **8,88 × 10⁻¹⁵**.
- WSL çıktısı (`protected-rate.ssFVOD/down-probe.G35`) Mac'e (`build/g35-down-probe/`) alınıp
  `scripts/report_down_swap_probe.py` ile bağımsız yeniden üretildi: `summary.json` bayt düzeyinde aynı.
- Tablo ve özet listesi: [42 satırlık sinyal CSV'si](evidence/mistral-down-signals.csv),
  [15 dosyalık SHA-256 listesi](evidence/mistral-down-swaps.sha256).

**Karar:** Token düzeyinde `down_proj` yön/büyüklük seçicisini kapat. Bir sonraki adım (**G36**):
yalnız eski kalibrasyonda, aynı **229.462.016 B/token** tavanında ölçek-normalize (`down_rel_sse`)
ve Fisher/gradyan-duyarlı (`grad_second`, `grad_norm_down`) tahsislerin G03 sabit maskesine karşı
tam 32-katman NLL/PPL kazancını ölçmek.
