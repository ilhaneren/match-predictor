# match-predictor

Futbol maçları için **İY (ilk yarı)** ve **MS (maç sonu)** skor tahmini + 1X2 + Over/Under + Korner + Kart.

## Sistem özeti (final)

```
Veri:        38.746 mac | 16 lig | 7 sezon | 433 takim
Feature:     ~180 (Bet365 + Pinnacle + Max + Avg + BFE + Elo + Pi + Berrar + form + lig)
Bookmaker:   5 farkli kaynak (Bet365, Pinnacle, Max, Avg, Betfair Exchange)
Modeller:    4-target XGBoost Poisson (h1_h, h1_a, h2_h, h2_a)
             + LR meta-classifier (1X2 direct)
             + Korner + Kart regressorlari
```

### Performans (walking-forward aggregate, 21.928 mac)

| Metrik | Sonuc | Literatür referansi |
|---|---|---|
| MS skor exact (Expected rounded) | **12.18%** | Berrar 2023 Challenge: ~12-14% |
| 1X2 dogru (Meta LR) | **49.58%** | CatBoost+pi: 55.82% |
| IY+MS exact (Joint argmax) | **7.88%** | nadir raporlanir, baseline 6.76% |
| O/U 2.5 ROI (edge>%10) | **+2.95%** | bookmaker margin ~5% |

**Sezonlar arasi varyans: 0.14pp** — cok kararli.

## Calistirma

```powershell
# venv aktifle (ilk seferde)
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# Tum pipeline'i tek komutla calistir (indir + DB + features + train + meta)
.\venv\Scripts\python.exe -m src.refresh

# Streamlit UI — TARAYICIDAN ERISIM
.\venv\Scripts\streamlit.exe run src\ui.py
# Tarayicidan: http://localhost:8501

# CLI tahmin
.\venv\Scripts\python.exe -m src.predict

# Backtest ve degerlendirmeler
.\venv\Scripts\python.exe -m src.models.xgb_backtest         # Klasik backtest
.\venv\Scripts\python.exe -m src.evaluation.walk_forward     # 4-fold walking-forward
.\venv\Scripts\python.exe -m src.evaluation.roi              # ROI / value bet
.\venv\Scripts\python.exe -m src.evaluation.calibration      # Brier + reliability
```

## Mimari

### Veri pipeline
1. `src/ingest/download.py` — football-data.co.uk CSV'leri indir
2. `src/ingest/load.py` — SQLite'a yukle (INSERT OR IGNORE, sadece yeni satirlar)
3. `src/ingest/fixtures.py` — yaklasan maclari football-data.co.uk/fixtures.csv'den cek

### Feature engineering (`src/features/build.py`)
- Form: gs, gc, h1_gs, h1_gc, h2_gs, h2_gc, points (3/5/10 mac penceresi)
- Venue-spesifik form (ev/dep ayri, 5 mac)
- 4 dinamik rating sistemi:
  - **Elo** (gol farki carpani + sezon basinda regresyon)
  - **Pi-ratings** (Constantinou & Fenton 2013, ev/dep ayri)
  - **Berrar ratings** (logistic xG, gradient update — Optuna tuned)
- Sut, korner, kart formu (xG proxy)
- 5 farkli bookmaker (Bet365, Pinnacle, Max, Avg, BFE) — 1X2 + O/U + AH
- Konsensus + disagreement signals

### Modeller (`src/models/`)
- `xgb_train.py` — 4-target Poisson + Meta 1X2 LR + Korner + Kart
- `xgb_backtest.py` — Joint argmax / Expected rounded / Top-K tahmin
- `xgb_tune.py` — Optuna hyperparameter arama
- `meta_stacking.py` — LR meta-classifier (1X2 direct)
- `lgb_train.py` — LightGBM (denendi, ensemble nötr)
- `meta_bayesian.py`, `meta_xgb.py`, `meta_score.py` — denendi, LR mevcut yaklasim optimal

### Degerlendirme (`src/evaluation/`)
- `roi.py` — Value bet + Kelly stratejileri (1X2, O/U)
- `calibration.py` — Brier, log loss, reliability diagram
- `walk_forward.py` — 4-fold walking-forward (production beklentisi)

### Arayuz (`src/ui.py`)
Streamlit 4-sekme:
- Yaklasan Maclar (gunlere gore gruplandirilmis, Meta 1X2 dahil)
- Son Oynanan (Demo) — tahmin vs gercek
- Model Bilgisi — backtest, walking-forward, feature importance
- ROI / Bahis Analizi — stratejiler + kalibrasyon + reliability

## Otomatik yenileme (Windows Task Scheduler)

1. `Win + S` → "Task Scheduler"
2. Sag panelde **"Create Basic Task..."**
3. Ad: `match-predictor refresh`
4. Trigger: Daily, baslangic 04:00
5. Action: "Start a program"
6. Program: `D:\Claude\match-predictor\refresh.bat`
7. Start in: `D:\Claude\match-predictor`
8. Log: `refresh.log`

## Test edilen ve atlanan yaklasimlar

Bu sistem **lokal optimum**a ulasti. Denenip negatif sonuc verenler:

| Yaklasim | Sonuc | Sebep |
|---|---|---|
| LightGBM ensemble | nötr (-0.03pp) | Ayni feature + ayni veri = benzer ögrenme |
| Bayesian (Naive Bayes) | -2.82pp 1X2 | Odds yuksek korelasyonlu, independence varsayim bozuk |
| Calibrated LR (isotonic) | nötr | LR zaten kalibre |
| Meta-classifier ensemble | -1.82pp 1X2 | NB cektigi icin |
| XGBoost meta-classifier | -0.39pp 1X2 | Meta-features lineer, XGB overfit |
| Multi-target stacking | -1.23pp MS skor | "other" kategorisi %7 mac kapsamiyor |
| xG real data (FBref/understat) | atlandi | Bot-block + Berrar proxy zaten devrede |
| Player-level data | atlandi | Paid API gerek, marjinal kazanc |

## Final dosya yapisi

```
match-predictor/
├── data/
│   ├── raw/                        # 80+ CSV (16 lig × 5+ sezon)
│   └── processed/
│       ├── matches.db              # SQLite — 38.746 mac
│       ├── features.csv            # ~180 feature
│       ├── xgb_models.pkl          # 4 Poisson + Meta LR + extras
│       ├── lgb_models.pkl          # LightGBM (lab)
│       ├── best_hp.json            # Optuna tuned params
│       └── best_berrar.json        # Berrar Optuna params
├── src/
│   ├── ingest/                     # download, load, fixtures
│   ├── features/                   # build, berrar_tune
│   ├── models/                     # xgb_train, xgb_backtest, xgb_tune,
│   │                               # meta_stacking, lgb_train, meta_*
│   ├── evaluation/                 # walk_forward, roi, calibration,
│   │                               # ensemble_walk_forward
│   ├── predict.py                  # CLI tahmin
│   ├── refresh.py                  # Tek komut pipeline
│   └── ui.py                       # Streamlit UI
├── refresh.bat                     # Task Scheduler icin
└── README.md
```

## Pratik kullanim — Haftalik is akisi

Sistem **production-ready**. Asagidaki adimlari haftalik takip et:

### Pazartesi/Sali sabahi — Veri tazeleme
```powershell
.\venv\Scripts\python.exe -m src.refresh
# Veya: refresh.bat (Task Scheduler ile otomatik gece)
```
Bu adimda:
- Yeni oynanan maclar football-data.co.uk'den DB'ye yuklenir
- Feature matrix yeniden uretilir
- XGBoost + NN modelleri yeniden egitilir
- Sure: ~2 dakika

### Cuma/Cumartesi — Hafta sonu tahminleri
1. **Tarayicidan UI**: http://localhost:8501
2. **Sol kenarda**:
   - Lig filtresi (ornek: sadece Super Lig + 5 buyuk)
   - Tahmin yontemi: "Expected Optimized" (varsayilan)
   - Lig siralamasi: "Onemli once"
3. **Yaklasan Maclar sekmesi**: gunlere gore gruplanmis maclar
   - Her kart: tahmin IY, tahmin MS, NN Meta 1X2 olasiliklari
   - **Bu adimda tahminler otomatik log'a kaydedilir**

### Pazar gecesi — Performans takibi
1. **Canli Tracking sekmesi**:
   - Hafta sonu oynanmis maclarda tahmin vs gercek
   - Hangi tahminler tuttu, hangileri kacirdi
   - IY/MS/1X2 dogruluk yuzdeleri
2. **Tahmin Gecmisi sekmesi** (alternatif):
   - Spesifik tarih sec, o gunun maclarini gor
   - Genel performans takibi
3. **Geri bildirim**: kacirdigimiz maclarin pattern'i var mi?
   - Belirli takimlar? Belirli ligler? Belirli sira farklari?

### Aylik degerlendirme
- ROI sekmesinde toplam stratejiler nasil performans gosteriyor
- En basarili: **O/U 2.5 + edge>10%** stratejisi (walking-forward +%2.95 ROI)
- 1X2 argmax: ~-0.75% (bookmaker margin'ine yakin — model "piyasa kadar iyi")

### Veri kayitlari
- `data/processed/predictions_log.jsonl`: tum yaklasan mac tahminleri
- Maç oynaninca otomatik DB'ye yuklenir → tracking sayfasinda dogruluk gorulur
- Bu log **model degisse bile** korunur (gecmis tahminler tarihce)

## Sinir notu

**Bu sistem egitim/arastirma amaclidir.** Gercek bahis riski tasir.
Walking-forward sonuclari gecmis veriye dayanir, gelecek garanti edilemez.
Kumar bagimliligi risklerini gozardi etmeyin.
