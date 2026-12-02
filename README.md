# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-02T06:50:13.775221Z**
- Expanding time-series validation accuracy: **49.1%**
- Persistence baseline: **49.5%**
- Live 90-day direction accuracy: **49.1%** (583 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-02 | DOWN | -0.24% | 61.9% | 54.0% | 52.0% | SELL |
| 6861.T | 2026-12-02 | UP | +0.87% | 70.9% | 54.0% | 49.5% | BUY |
| 7203.T | 2026-12-02 | DOWN | -0.30% | 57.3% | 48.0% | 51.5% | HOLD |
| 8035.T | 2026-12-02 | DOWN | -0.13% | 53.0% | 46.0% | 46.5% | HOLD |
| 9984.T | 2026-12-02 | UP | +0.72% | 58.0% | 47.0% | 49.0% | HOLD |
| AAPL | 2026-12-01 | UP | +0.39% | 69.1% | 52.5% | 44.0% | BUY |
| GOOGL | 2026-12-01 | DOWN | -1.32% | 82.2% | 46.5% | 47.5% | HOLD |
| MSFT | 2026-12-01 | UP | +0.14% | 52.4% | 45.0% | 48.0% | HOLD |
| NVDA | 2026-12-01 | UP | +0.47% | 51.9% | 48.0% | 54.5% | HOLD |
| TSLA | 2026-12-01 | DOWN | -0.67% | 58.3% | 50.5% | 52.0% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
