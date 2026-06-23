@echo off
REM Tum veri pipeline'ini yeniler: indir + DB + features + train
REM Task Scheduler ile her gun otomatik calistirilabilir.

cd /d D:\Claude\match-predictor
venv\Scripts\python.exe -m src.refresh >> refresh.log 2>&1
echo. >> refresh.log
echo --- Yenileme zamani: %date% %time% --- >> refresh.log
echo. >> refresh.log
