# vrp-sri-repro (Windows + PyCharm + HiGHS)

A minimal but extensible scaffold to reproduce the VRP-with-risk column generation baseline,
**with your SRI RIO bounds + closed-form+bisection exact**, and now wired to the **Solomon reader** + **arc-level time sampler**.

## Quick start (toy)
```bash
pip install highspy numpy pandas pyyaml
python scripts\run_baseline.py --config configs\baseline.yaml --instance src\data\instances\sample_instance.json
python scripts\run_rio.py       --config configs\rio.yaml       --instance src\data\instances\sample_instance.json
python scripts\analyze.py
```

## Quick start (Solomon + samples)
Edit `configs\solomon_rio.yaml` → set `data.solomon_txt` to your local path (e.g., `D:/data/solomon/R101.txt`), then:
```bash
python scripts\run_rio.py --config configs\solomon_rio.yaml --instance src\data\instances\sample_instance.json
```

Outputs go to `results/`.
