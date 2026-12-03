# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-03T11:26:04.425546Z**
- Expanding time-series validation accuracy: **49.5%**
- Persistence baseline: **49.4%**
- Live 90-day direction accuracy: **49.0%** (588 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-03 | UP | +0.05% | 50.1% | 52.0% | 52.0% | HOLD |
| 6861.T | 2026-12-03 | DOWN | -0.41% | 50.2% | 50.5% | 49.5% | HOLD |
| 7203.T | 2026-12-03 | DOWN | -0.27% | 53.9% | 49.5% | 51.5% | HOLD |
| 8035.T | 2026-12-03 | UP | +0.05% | 51.3% | 50.5% | 46.5% | HOLD |
| 9984.T | 2026-12-03 | DOWN | -0.25% | 56.5% | 46.0% | 48.5% | HOLD |
| AAPL | 2026-12-02 | UP | +0.11% | 56.1% | 51.0% | 44.5% | HOLD |
| GOOGL | 2026-12-02 | DOWN | -1.02% | 75.8% | 50.0% | 47.0% | SELL |
| MSFT | 2026-12-02 | DOWN | -0.21% | 55.5% | 49.0% | 47.5% | HOLD |
| NVDA | 2026-12-02 | UP | +1.15% | 60.6% | 46.5% | 54.5% | HOLD |
| TSLA | 2026-12-02 | DOWN | -1.48% | 71.7% | 50.0% | 52.5% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
