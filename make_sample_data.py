"""Create a small synthetic dataset in the expected folder layout, so the pipeline can be tried without the real data."""
import os

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
start_year = {"1920": 2019, "2021": 2020, "2122": 2021, "2223": 2022, "2324": 2023, "2425": 2024}
for country, league in [("england", "1"), ("germany", "1")]:
    teams = [f"{country[:3].title()} Team {i}" for i in range(12)]
    attack = dict(zip(teams, rng.normal(1.35, 0.3, len(teams))))
    for season, year in start_year.items():
        rows, day = [], pd.Timestamp(f"{year}-08-10")
        for h in teams:
            for a in teams:
                if h != a:
                    rows.append({"Date": day.strftime("%d/%m/%Y"), "HomeTeam": h, "AwayTeam": a,
                                 "FTHG": rng.poisson(attack[h] * 1.1), "FTAG": rng.poisson(attack[a] * 0.9)})
                    day += pd.Timedelta(days=1)
        out = os.path.join("data", country, league)
        os.makedirs(out, exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, f"{season}.csv"), index=False)
print("sample data written to data/")
