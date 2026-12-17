# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-17T15:46:20.562717Z**
- Expanding time-series validation accuracy: **50.2%**
- Persistence baseline: **49.8%**
- Live 90-day direction accuracy: **48.0%** (586 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-17 | UP | +0.17% | 62.4% | 56.5% | 51.5% | BUY |
| 6861.T | 2026-12-17 | UP | +0.24% | 57.3% | 53.5% | 48.0% | HOLD |
| 7203.T | 2026-12-17 | UP | +0.34% | 61.8% | 47.0% | 52.0% | HOLD |
| 8035.T | 2026-12-17 | DOWN | -1.47% | 71.6% | 53.0% | 47.5% | SELL |
| 9984.T | 2026-12-17 | UP | +1.14% | 58.8% | 49.0% | 47.5% | HOLD |
| AAPL | 2026-12-16 | DOWN | -0.08% | 51.8% | 49.5% | 46.0% | HOLD |
| GOOGL | 2026-12-16 | DOWN | -0.08% | 55.5% | 49.0% | 48.5% | HOLD |
| MSFT | 2026-12-16 | UP | +0.08% | 51.5% | 47.5% | 48.0% | HOLD |
| NVDA | 2026-12-16 | DOWN | -0.96% | 58.4% | 46.5% | 54.5% | HOLD |
| TSLA | 2026-12-16 | UP | +0.59% | 64.8% | 51.0% | 54.0% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
