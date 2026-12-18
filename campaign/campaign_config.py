"""Configuration partagée : lanceur (run_campaign.py) et contrôleur Webots.
Le chemin de Webots se règle avec la variable d'environnement WEBOTS_EXE
(sinon une valeur par défaut est choisie selon le système)."""
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BASE)


def _default_webots():
    if sys.platform.startswith("win"):
        return r"C:\Program Files\Webots\msys64\mingw64\bin\webots.exe"
    if sys.platform == "darwin":
        return "/Applications/Webots.app/Contents/MacOS/webots"
    return "webots"      # Linux : webots dans le PATH


WEBOTS_EXE = os.environ.get("WEBOTS_EXE", _default_webots())
WORLD = os.path.join(REPO, "webots", "worlds", "Campagne.wbt")     # monde avec le contrôleur de mission
RUN_JSON = os.path.join(BASE, "current_run.json")
RESULTS_DIR = os.path.join(BASE, "results")
LOG_DIR = os.path.join(RESULTS_DIR, "logs")

METHODS = ["seuil", "flou"]
SEEDS_TEST = list(range(1, 31))
SEEDS_VAL = list(range(1001, 1011))
SEEDS_PILOT = [9001]                   # 1 graine x 5 scénarios x 2 méthodes = 10 runs

MAX_SIM_TIME = 300      # s simulées avant arrêt de la mission (à ajuster après le pilote)
WALL_TIMEOUT = 900      # s réelles avant de tuer Webots

# n_par_type : nb d'objets de CHAQUE type (5 types) générés par scene.generer_objets
# extra_leurres : objets "autre_objet" ajoutés en plus (ajoutés par le contrôleur)
# bruit multiplicatif : x' = x * (1 + U(-a, a))
SCENARIOS = {
    "nominal":     dict(n_par_type=2, extra_leurres=0, conf_noise=0.0,  dist_noise=0.0,  batt_init=100, bac_init=0),
    "bruit":       dict(n_par_type=2, extra_leurres=0, conf_noise=0.20, dist_noise=0.10, batt_init=100, bac_init=0),
    "ambigus":     dict(n_par_type=2, extra_leurres=8, conf_noise=0.0,  dist_noise=0.0,  batt_init=100, bac_init=0),
    "contraintes": dict(n_par_type=3, extra_leurres=0, conf_noise=0.0,  dist_noise=0.0,  batt_init=45,  bac_init=40),
    "dense":       dict(n_par_type=5, extra_leurres=0, conf_noise=0.0,  dist_noise=0.0,  batt_init=100, bac_init=0),
}

CSV_FIELDS = ["scenario", "method", "seed", "status", "n_valides", "collected_ok", "false_collect",
              "false_trigger", "missed", "complete", "sim_time", "distance", "batt_depleted",
              "base_ok", "base_fail", "vidages"]
