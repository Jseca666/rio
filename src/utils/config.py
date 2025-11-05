import yaml, argparse
def load_config(cli_args=None):
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, required=True)
    p.add_argument('--instance', type=str, required=True)
    ns = p.parse_args(cli_args)
    with open(ns.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg['instance'] = ns.instance
    return cfg
