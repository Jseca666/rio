# --- add: make project root importable ---
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# --- end add ---

import glob, pandas as pd
from pathlib import Path
def main():
    rows = [pd.read_csv(fn) for fn in glob.glob('results/metrics_*.csv')]
    if not rows:
        print('No metrics files found.'); return
    df = pd.concat(rows, ignore_index=True)
    print(df.groupby(['algo'])[['t_total','t_risk_eval','n_bisect_calls','avg_bisect_iters']].mean())
    out = Path('results/merged_metrics.csv'); df.to_csv(out, index=False)
    print(f'Merged metrics written to {out}')
if __name__ == '__main__': main()
