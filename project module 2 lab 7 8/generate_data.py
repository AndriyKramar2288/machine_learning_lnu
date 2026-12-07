"""Generate the synthetic dataset: ``python generate_data.py --rows 20000``."""
import argparse

from api import config, data_gen

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=config.DEFAULT_ROWS)
    ap.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    a = ap.parse_args()
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = config.DATA_DIR / "books.csv"
    df = data_gen.generate(a.rows, a.seed)
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows x {df.shape[1]} columns -> {out}")
