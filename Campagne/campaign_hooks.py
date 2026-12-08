"""Fonctions utilisées par le contrôleur : lecture de la config du run, bruit, écriture du CSV."""
import csv, json, os, random
from campaign_config import RUN_JSON, CSV_FIELDS


def load_cfg():
    """None si lancé à la main (le contrôleur garde alors ses réglages par défaut)."""
    try:
        with open(RUN_JSON, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def noisy(cfg, kind, step, i, value, lo, hi):
    """Bruit multiplicatif x*(1+U(-a,a)), kind = 'conf' ou 'dist'.
    Dépend de (graine, kind, step, i), PAS de la méthode."""
    if not cfg:
        return value
    a = cfg.get(f"{kind}_noise", 0.0)
    if a == 0:
        return value
    r = random.Random(f"{cfg['seed']}|{kind}|{step}|{i}").uniform(-a, a)
    return min(hi, max(lo, value * (1 + r)))


def log_row(cfg, status="ok", **vals):
    row = {k: "" for k in CSV_FIELDS}
    row.update(scenario=cfg["scenario"], method=cfg["method"], seed=cfg["seed"], status=status)
    row.update(vals)
    new = not os.path.exists(cfg["out_csv"])
    with open(cfg["out_csv"], "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
