"""Load the match files and build pre-match features (no information from the match itself or the future)."""
import glob
import os

import numpy as np
import pandas as pd

N_LAST = 5
ELO_K, ELO_HOME, ELO_START = 20.0, 60.0, 1500.0


def load_matches(data_dir: str) -> pd.DataFrame:
    """Read data/<country>/<league>/<season>.csv, keeping only the columns we need."""
    frames = []
    for f in sorted(glob.glob(os.path.join(data_dir, "*", "*", "*.csv"))):
        country, league_no, season_file = os.path.relpath(f, data_dir).split(os.sep)
        df = pd.read_csv(f, encoding="utf-8-sig", low_memory=False)
        df = df[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]].copy()
        df["country"], df["league"], df["season"] = country, f"{country}_{league_no}", season_file[:-4]
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no CSV files found under {data_dir}/<country>/<league>/<season>.csv")
    d = pd.concat(frames, ignore_index=True)
    d["date"] = pd.to_datetime(d["Date"], dayfirst=True, format="mixed")
    d["over25"] = ((d.FTHG + d.FTAG) > 2.5).astype(int)
    return d.sort_values(["date", "league", "HomeTeam"]).reset_index(drop=True)


def add_elo(m: pd.DataFrame) -> pd.DataFrame:
    """Elo ratings before each match; a rating is updated only after its own match."""
    rating, home_pre, away_pre = {}, np.empty(len(m)), np.empty(len(m))
    keys_h = (m.country + "|" + m.HomeTeam).values
    keys_a = (m.country + "|" + m.AwayTeam).values
    for i, (h, a, hg, ag) in enumerate(zip(keys_h, keys_a, m.FTHG.values, m.FTAG.values)):
        rh, ra = rating.get(h, ELO_START), rating.get(a, ELO_START)
        home_pre[i], away_pre[i] = rh, ra
        expected = 1.0 / (1.0 + 10 ** ((ra - (rh + ELO_HOME)) / 400.0))
        result = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        rating[h], rating[a] = rh + ELO_K * (result - expected), ra - ELO_K * (result - expected)
    m["elo_home"], m["elo_away"] = home_pre, away_pre
    m["elo_diff"] = m.elo_home + ELO_HOME - m.elo_away
    m["elo_absdiff"] = m.elo_diff.abs()
    return m


def add_form(m: pd.DataFrame) -> pd.DataFrame:
    """Each team's goals for/against and over-rate in its previous N_LAST matches (shift(1) excludes the match itself)."""
    m = m.copy()
    m["match_id"] = np.arange(len(m))
    parts = []
    for side, team, gf, ga in [("h", "HomeTeam", "FTHG", "FTAG"), ("a", "AwayTeam", "FTAG", "FTHG")]:
        parts.append(pd.DataFrame({"match_id": m.match_id, "side": side, "team": m.country + "|" + m[team],
                                   "gf": m[gf], "ga": m[ga], "over": m.over25}))
    t = pd.concat(parts).sort_values(["team", "match_id"]).reset_index(drop=True)
    past = t.groupby("team")[["gf", "ga", "over"]].shift(1)
    roll = past.groupby(t.team).rolling(N_LAST, min_periods=1).mean().reset_index(level=0, drop=True)
    t[["gf_r5", "ga_r5", "over_r5"]] = roll.values
    for side in ["h", "a"]:
        s = t[t.side == side].set_index("match_id")[["gf_r5", "ga_r5", "over_r5"]].add_prefix(f"{side}_")
        m = m.join(s, on="match_id")
    return m


FEATURES = ["elo_home", "elo_away", "elo_diff", "elo_absdiff",
            "h_gf_r5", "h_ga_r5", "h_over_r5", "a_gf_r5", "a_ga_r5", "a_over_r5", "month", "league"]


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    m = add_form(add_elo(d.copy()))
    m["month"] = m.date.dt.month
    m["league"] = pd.Categorical(m.league)
    return m
