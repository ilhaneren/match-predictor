"""Tum veri ve model pipeline'ini tek komutla yeniler.

Adimlar:
  1. football-data.co.uk CSV'lerini yeniden indir (yeni oynanan maclar dahil)
  2. SQLite DB'ye yukle (INSERT OR IGNORE — sadece yeni satirlar eklenir)
  3. Feature matrix'i yeniden uret
  4. XGBoost modellerini yeniden egit
  5. PyTorch NN modellerini yeniden egit

Onemli: Streamlit subprocess pipe'ina line-buffered yazmak icin stdout
reconfigure edilir — boylece UI canli log gosterebilir.
"""
from __future__ import annotations

import sys
import time

# Streamlit subprocess pipe'i icin line-buffered stdout (her satir aninda gozukur)
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except (AttributeError, OSError):
    pass

from src.features.build import main as features_main
from src.ingest.download import main as download_main
from src.ingest.load import main as load_main
from src.models.nn_torch import main as nn_train_main
from src.models.xgb_train import main as train_main


def main() -> int:
    steps = [
        ("1/5  CSV indir (16 lig × 7 sezon)",         download_main),
        ("2/5  DB'ye yukle (yeni maclar)",            load_main),
        ("3/5  Feature matrix uret",                  features_main),
        ("4/5  XGBoost'u yeniden egit + meta LR",     train_main),
        ("5/5  PyTorch NN + NN meta LR egit",         nn_train_main),
    ]
    t0 = time.time()
    for label, fn in steps:
        print(f"\n{'=' * 62}\n{label}\n{'=' * 62}")
        rc = fn()
        if rc != 0:
            print(f"\n[HATA] {label}  basarisiz (kod {rc})")
            return rc
    dt = time.time() - t0
    print(f"\n[Hazir]  Toplam sure: {dt:.1f} sn")
    print("Tahmin icin: python -m src.predict")
    return 0


if __name__ == "__main__":
    sys.exit(main())
