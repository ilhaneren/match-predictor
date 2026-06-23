"""Lig ve sezon yapılandırması."""
from __future__ import annotations

# football-data.co.uk lig kodları (16 lig — birincil + ikincil + diger Avrupa)
LEAGUES: dict[str, str] = {
    # Avrupa 5 büyük + Süper Lig
    "E0":  "Premier League",
    "SP1": "La Liga",
    "D1":  "Bundesliga",
    "I1":  "Serie A",
    "F1":  "Ligue 1",
    "T1":  "Super Lig",
    # Avrupa ikincil ligler
    "N1":  "Eredivisie",
    "B1":  "Belgium Pro League",
    "P1":  "Portugal Primeira",
    "SC0": "Scotland Premier",
    "G1":  "Greece Super League",
    # Alt seviye (yuksek hacim)
    "E1":  "Championship",
    "SP2": "Spain Segunda",
    "I2":  "Serie B",
    "D2":  "2. Bundesliga",
    "F2":  "Ligue 2",
}

# 7 sezon (2019-20 covid yarisi + 2020-21 tamamen seyircisiz hariç tutuldu —
# ev avantaji bozuk olur). 2017-18 ve 2018-19'da O/U ve AH yok ama 1X2 var,
# dinamik rating'leri (Elo, pi, Berrar) kalibre etmek icin degerli.
SEASONS: dict[str, str] = {
    "2017-18": "1718",
    "2018-19": "1819",
    "2021-22": "2122",
    "2022-23": "2223",
    "2023-24": "2324",
    "2024-25": "2425",
    "2025-26": "2526",
}

BASE_URL = "https://www.football-data.co.uk/mmz4281"
