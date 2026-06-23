-- match-predictor SQLite schema
-- Source: football-data.co.uk CSV columns

CREATE TABLE IF NOT EXISTS matches (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    league          TEXT    NOT NULL,   -- E0, SP1, D1, I1, F1
    season          TEXT    NOT NULL,   -- "2023-24"
    match_date      DATE    NOT NULL,
    home_team       TEXT    NOT NULL,
    away_team       TEXT    NOT NULL,

    -- Full time
    fthg            INTEGER,            -- home goals
    ftag            INTEGER,            -- away goals
    ftr             TEXT,               -- H / D / A

    -- Half time
    hthg            INTEGER,
    htag            INTEGER,
    htr             TEXT,

    -- Opening odds (Bet365 1X2)
    b365h           REAL,
    b365d           REAL,
    b365a           REAL,

    -- Closing 1X2 (sharper signal)
    b365ch          REAL,
    b365cd          REAL,
    b365ca          REAL,

    -- Pinnacle 1X2 (acilis ve kapanis — bookmaker'lar arasinda en sharp)
    psh             REAL,
    psd             REAL,
    psa             REAL,
    psch            REAL,
    pscd            REAL,
    psca            REAL,

    -- Maximum bookmaker odds (en yuksek oran — value bet icin altin)
    maxh            REAL,
    maxd            REAL,
    maxa            REAL,
    -- Average bookmaker odds (tum bookmaker'larin ortalamasi — konsensus)
    avgh            REAL,
    avgd            REAL,
    avga            REAL,
    -- Betfair Exchange (sharp money, true probability'ye en yakin)
    bfeh            REAL,
    bfed            REAL,
    bfea            REAL,

    -- Over/Under 2.5 goals (acilis ve kapanis)
    b365_o25        REAL,
    b365_u25        REAL,
    b365_co25       REAL,
    b365_cu25       REAL,

    -- Asian Handicap (acilis)
    ahh             REAL,   -- handicap cizgisi (ev sahibi icin, negatif = ev favori)
    b365_ahh        REAL,   -- AH ev sahibi orani
    b365_aha        REAL,   -- AH deplasman orani

    -- Asian Handicap (kapanis)
    ahch            REAL,
    b365_cahh       REAL,
    b365_caha       REAL,

    -- Mac istatistikleri (xG proxy + ek market kapsamlari)
    hs              INTEGER,   -- ev sahibi toplam sut
    as_             INTEGER,   -- deplasman toplam sut (as Python keyword olduğundan as_)
    hst             INTEGER,   -- ev sahibi isabetli sut
    ast             INTEGER,   -- deplasman isabetli sut
    hc              INTEGER,   -- ev sahibi korner
    ac              INTEGER,   -- deplasman korner
    hf              INTEGER,   -- ev sahibi faul
    af              INTEGER,   -- deplasman faul
    hy              INTEGER,   -- ev sahibi sari kart
    ay              INTEGER,   -- deplasman sari kart
    hr              INTEGER,   -- ev sahibi kirmizi kart
    ar              INTEGER,   -- deplasman kirmizi kart

    UNIQUE(league, season, match_date, home_team, away_team)
);

CREATE INDEX IF NOT EXISTS idx_matches_teams       ON matches(home_team, away_team);
CREATE INDEX IF NOT EXISTS idx_matches_date        ON matches(match_date);
CREATE INDEX IF NOT EXISTS idx_matches_league_season ON matches(league, season);
