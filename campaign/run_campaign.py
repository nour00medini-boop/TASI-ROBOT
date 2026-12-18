"""Lanceur de campagne : scénarios x méthodes x graines, un Webots par run.

Ordre : pour chaque graine -> chaque scénario -> chaque méthode.
Donc à tout moment, on a le même nombre de graines pour tous les scénarios et méthodes
(on peut arrêter quand on veut). Reprise automatique : les runs déjà dans le CSV sont sautés.

Exemples :
  python run_campaign.py --split pilot
  python run_campaign.py --split val  --n-seeds 5
  python run_campaign.py --split test --n-seeds 15
"""
import argparse, csv, json, os, subprocess, time
from campaign_config import *

# IMPORTANT : ne PAS utiliser --no-rendering, la caméra (donc YOLO) en a besoin.
WEBOTS_FLAGS = ["--mode=fast", "--batch", "--stdout", "--stderr"]   # sans --minimize : plus stable avec la caméra


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["scenario"], r["method"], str(r["seed"])) for r in csv.DictReader(f)}


def append_fallback(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def kill_webots():
    if os.name == "nt":
        for exe in ("webots-bin.exe", "webots.exe"):
            subprocess.run(["taskkill", "/F", "/IM", exe], capture_output=True)
    else:
        subprocess.run(["pkill", "-f", "webots"], capture_output=True)


def run_one(sc, me, seed, out_csv, retry=False):
    cfg = dict(SCENARIOS[sc], scenario=sc, method=me, seed=seed, out_csv=out_csv, max_sim_time=MAX_SIM_TIME)
    with open(RUN_JSON, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    os.makedirs(LOG_DIR, exist_ok=True)
    log = os.path.join(LOG_DIR, f"{sc}_{me}_{seed}{'_retry' if retry else ''}.log")
    t0 = time.time()
    status = "ok"
    with open(log, "w", encoding="utf-8") as lf:
        try:
            subprocess.run([WEBOTS_EXE, *WEBOTS_FLAGS, WORLD], stdout=lf, stderr=subprocess.STDOUT, timeout=WALL_TIMEOUT)
        except subprocess.TimeoutExpired:
            kill_webots()
            status = "timeout"
    wall = time.time() - t0
    # Webots a planté sans écrire de résultat : on retente UNE fois (le crash est consigné dans logs/)
    if status != "timeout" and (sc, me, str(seed)) not in done_keys(out_csv) and not retry:
        kill_webots()
        time.sleep(3)
        return wall + run_one(sc, me, seed, out_csv, retry=True)
    # Le contrôleur doit avoir écrit sa ligne ; sinon on consigne l'échec (à rapporter, pas à cacher).
    if (sc, me, str(seed)) not in done_keys(out_csv):
        append_fallback(out_csv, dict(scenario=sc, method=me, seed=seed,
                                      status=status if status == "timeout" else "crash"))
    return wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["pilot", "val", "test"], required=True)
    ap.add_argument("--n-seeds", type=int, default=None)
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--no-fast", action="store_true", help="sans --mode=fast (test : la caméra voit-elle en mode fast ?)")
    a = ap.parse_args()
    global WEBOTS_FLAGS
    if a.no_fast:
        WEBOTS_FLAGS = [f for f in WEBOTS_FLAGS if f != "--mode=fast"]

    seeds = {"pilot": SEEDS_PILOT, "val": SEEDS_VAL, "test": SEEDS_TEST}[a.split]
    if a.n_seeds:
        seeds = seeds[:a.n_seeds]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_csv = os.path.join(RESULTS_DIR, f"results_{a.split}.csv")

    todo = [(sc, me, s) for s in seeds for sc in a.scenarios for me in a.methods
            if (sc, me, str(s)) not in done_keys(out_csv)]
    print(f"{len(todo)} runs à faire -> {out_csv}")
    t_all = time.time()
    for i, (sc, me, s) in enumerate(todo, 1):
        wall = run_one(sc, me, s, out_csv)
        moy = (time.time() - t_all) / i
        print(f"[{i}/{len(todo)}] {sc:12s} {me:5s} seed={s:<5d} {wall:6.1f}s | moy {moy:5.1f}s/run | "
              f"reste ~{moy * (len(todo) - i) / 60:5.1f} min", flush=True)


if __name__ == "__main__":
    main()
