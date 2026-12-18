import math
import random
import sys
from pathlib import Path
import numpy as np
from ultralytics import YOLO
from controller import Supervisor
# from ultralytics import YOLO
import os
import faulthandler

# Le dépôt contient les modules partagés hors du dossier du contrôleur : on les ajoute au chemin.
REPO = Path(__file__).resolve().parents[3]          # webots/controllers/Campagne/ -> racine du dépôt
for _d in ("webots/shared", "fuzzy_logic", "campaign"):
    sys.path.insert(0, str(REPO / _d))

from scene import generer_objets, Z_UP              # webots/shared/scene.py
from fuzzy_decision import fis_a_decide             # fuzzy_logic/fuzzy_decision.py
from campaign_hooks import load_cfg, noisy, log_row  # campaign/campaign_hooks.py

cfg = load_cfg()      # None si lancé à la main : le contrôleur marche alors comme avant

_JOURNAL = open(Path(__file__).resolve().parent / "journal.log", "w",
                buffering=1, encoding="utf-8")
faulthandler.enable(file=_JOURNAL)


def log(*a):
    print(*a, flush=True)
    _JOURNAL.write(" ".join(str(x) for x in a) + "\n")
    _JOURNAL.flush()
    if cfg is None:                      # fsync seulement en mode manuel (plus rapide en campagne)
        os.fsync(_JOURNAL.fileno())


# ---------------- Réglages ----------------
METHODE = cfg["method"] if cfg else "flou"      # "flou" ou "seuil"
DEVICE = "cpu"                    # mettre "cpu" si Webots plante (plus lent)
NOMS = {0: "canette", 1: "bouteille", 2: "paper_cup", 3: "tissues", 4: "autre_objet"}
CIBLES = {"canette", "bouteille", "paper_cup", "tissues"}
TOUS = CIBLES | {"autre_objet"}
VALIDES = {"canette", "bouteille", "paper_cup", "tissues"}      # objets qu'il FAUT collecter
CORPS, SEUIL = 0.30, 0.80     # lidar : corps du robot ignoré, distance d'évitement
INVERSER_CAM = False          # True si le robot tourne à l'opposé de l'objet
D_COLLECTE = 0.45             # distance à laquelle on ramasse (m)
GRAINE = cfg["seed"] if cfg else 42
N_PAR_TYPE = cfg["n_par_type"] if cfg else 6
HORS_ARENE = 60.0             # où partent les objets ramassés

BAC_PAR_OBJET = 100.0 / 3     # le bac est plein après 3 objets
BAC_PLEIN = 90.0              # seuil de retour à la base (%)
BATT_PAR_S = 0.1              # perte de batterie (% par seconde de simulation)
BATT_MIN = 20.0               # retour à la base sous ce niveau (%)
R_BASE = 0.5                  # distance à laquelle on est "arrivé" à la base (m)
T_VIDAGE = 2.0                # durée du vidage + recharge (s)
T_MAX_RETOUR = 90.0           # sécurité : abandon du trajet de retour (s)

# ---------------- Robot et capteurs ----------------
robot = Supervisor()
dt = int(robot.getBasicTimeStep())
DT_S = dt / 1000.0

gauche = robot.getDevice("left wheel")
droite = robot.getDevice("right wheel")
gauche.setPosition(float("inf"))
droite.setPosition(float("inf"))
lidar = robot.getDevice("lidar");   lidar.enable(dt)
camera = robot.getDevice("camera"); camera.enable(64)
W, H = camera.getWidth(), camera.getHeight()
FOV = camera.getFov()
log("DBG: capteurs ok")

# Poids YOLO : models/best_B.pt (voir models/README.md), ou à défaut dans le dossier du contrôleur
_POIDS = [REPO / "models" / "best_B.pt", Path(__file__).resolve().parent / "best_B.pt"]
_POIDS = next((p for p in _POIDS if p.exists()), _POIDS[0])
if not _POIDS.exists():
    raise SystemExit(f"Poids YOLO introuvables : {_POIDS}. Voir models/README.md")
model = YOLO(str(_POIDS))
log("DBG: YOLO charge | methode =", METHODE, "| campagne =", cfg is not None)

# ---------------- Création des objets (une seule fois) ----------------
log("DBG: avant 1er step")
robot.step(dt)
log("DBG: apres 1er step")
generer_objets(robot, graine=GRAINE, n_par_type=N_PAR_TYPE)
log("DBG: apres generer_objets")
robot.step(dt)
log("DBG: apres 2e step")

OBJETS = []          # liste fixe : {"node", "nom", "tr", "pris"}
_enfants = robot.getRoot().getField("children")
_total = _enfants.getCount()
log(f"DBG: {_total} noeuds dans le monde")
for _i in range(_total):
    _n = _enfants.getMFNode(_i)
    _f = _n.getField("model")
    if _f is not None and _f.getSFString() in TOUS:
        OBJETS.append({"node": _n, "nom": _f.getSFString(),
                       "tr": _n.getField("translation"), "pris": False})
log(f"DBG: {len(OBJETS)} objets dans la liste")

ME = robot.getSelf()


def plan(p):
    return (p[0], p[1]) if Z_UP else (p[0], p[2])


BASE = plan(ME.getPosition())          # la base = position de départ du robot
log(f"DBG: base en ({BASE[0]:.2f}, {BASE[1]:.2f})")


# ---------------- CAMPAGNE : leurres supplémentaires (scénario "ambigus") ----------------
def ajouter_leurres(n, graine):
    """Ajoute n objets autre_objet, positions tirées depuis la graine (même scène pour les 2 méthodes),
    dans le rectangle occupé par les objets déjà générés."""
    pts = [plan(o["node"].getPosition()) for o in OBJETS]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    p0 = OBJETS[0]["node"].getPosition()
    h = p0[2] if Z_UP else p0[1]                       # même hauteur que les autres objets
    rng = random.Random(f"leurres|{graine}")
    for k in range(n):
        for _ in range(500):
            x, y = rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys))
            if (all(math.hypot(x - px, y - py) >= 0.6 for px, py in pts)
                    and math.hypot(x - BASE[0], y - BASE[1]) >= 1.0):
                break
        else:
            raise RuntimeError("pas de place pour les leurres")
        pts.append((x, y))
        pos = f"{x:.3f} {y:.3f} {h:.3f}" if Z_UP else f"{x:.3f} {h:.3f} {y:.3f}"
        _enfants.importMFNodeFromString(-1, f"AutreObjet {{ translation {pos} }}")
        nd = _enfants.getMFNode(_enfants.getCount() - 1)
        OBJETS.append({"node": nd, "nom": nd.getField("model").getSFString(),
                       "tr": nd.getField("translation"), "pris": False})


if cfg and cfg.get("extra_leurres", 0) > 0:
    ajouter_leurres(cfg["extra_leurres"], GRAINE)
    robot.step(dt)
    log(f"DBG: {cfg['extra_leurres']} leurres ajoutes, total objets = {len(OBJETS)}")

N_VALIDES = sum(1 for o in OBJETS if o["nom"] in VALIDES)

# ---------------- État du robot ----------------
batt = float(cfg["batt_init"]) if cfg else 100.0
bac = float(cfg["bac_init"]) if cfg else 0.0
etat, t_etat = "EXPLORER", 0.0
cible, vu_a, cible_id = None, -100.0, None
pas_avant = 0.0
sens = 0
vus = []
n_ok, n_faux, n_vidages = 0, 0, 0
# compteurs de campagne
n_decl_faux, base_ok, base_fail, batt_epuisee = 0, 0, 0, 0
distance, _prev = 0.0, None


def vitesse(g, d):
    gauche.setVelocity(g)
    droite.setVelocity(d)


def changer(e):
    global etat, t_etat
    etat, t_etat = e, robot.getTime()
    log("ETAT ->", e)


def oublier_cible():
    global cible, cible_id, vu_a, vus
    cible, cible_id, vu_a, vus = None, None, -100.0, []


def vers_base(raison):
    global sens
    log(f"RETOUR BASE : {raison} (bac={bac:.0f} %, batt={batt:.0f} %)")
    oublier_cible()
    sens = 0
    changer("RETOUR_BASE")


def terminer():
    """Écrit la ligne de résultat du run puis ferme Webots (campagne uniquement)."""
    restants = sum(1 for o in OBJETS if o["nom"] in VALIDES and not o["pris"])
    log_row(cfg, status="ok", n_valides=N_VALIDES, collected_ok=n_ok, false_collect=n_faux,
            false_trigger=n_decl_faux, missed=restants, complete=int(restants == 0),
            sim_time=round(robot.getTime(), 1), distance=round(distance, 2),
            batt_depleted=batt_epuisee, base_ok=base_ok, base_fail=base_fail, vidages=n_vidages)
    log(f"FIN DE RUN : ok={n_ok}/{N_VALIDES} faux={n_faux} restants={restants}")
    robot.simulationQuit(0)


# ---------------- Lidar : évitement ----------------
def secteurs():
    r = lidar.getRangeImage()
    r = [x if (x == x and x != float("inf") and x > CORPS) else 99.0 for x in r]
    p = len(r) // 8
    return [min(r[k * p:(k + 1) * p]) for k in range(8)]


# ---------------- Capteur de distance simulé ----------------
def repere_robot():
    p = plan(ME.getPosition())
    R = ME.getOrientation()
    f = (R[0], R[3]) if Z_UP else (R[0], R[6])
    n = math.hypot(*f) or 1.0
    f = (f[0] / n, f[1] / n)
    g = (-f[1], f[0]) if Z_UP else (f[1], -f[0])
    return p, f, g


def viser(x_img):
    """(distance, index) de l'objet le plus proche dans la direction visée."""
    ang_cam = -math.atan((x_img - 0.5) * 2 * math.tan(FOV / 2))
    p, f, g = repere_robot()
    bd, bi = 99.0, None
    for i, o in enumerate(OBJETS):
        if o["pris"]:
            continue
        q = plan(o["node"].getPosition())
        dx, dy = q[0] - p[0], q[1] - p[1]
        a = dx * f[0] + dy * f[1]
        l = dx * g[0] + dy * g[1]
        if a <= 0:
            continue
        if abs(math.atan2(l, a) - ang_cam) < 0.15:
            d = math.hypot(dx, dy)
            if d < bd:
                bd, bi = d, i
    return bd, bi


def mesure_pt(q):
    """Distance et angle (positif = point à gauche) vers un point (x, y)."""
    p, f, g = repere_robot()
    dx, dy = q[0] - p[0], q[1] - p[1]
    a = dx * f[0] + dy * f[1]
    l = dx * g[0] + dy * g[1]
    ang = math.atan2(l, a)
    return math.hypot(dx, dy), (-ang if INVERSER_CAM else ang)


def mesure(i):
    return mesure_pt(plan(OBJETS[i]["node"].getPosition()))


# ---------------- Perception : YOLO ----------------
def detecter():
    img = np.frombuffer(camera.getImage(), np.uint8).reshape((H, W, 4))[:, :, :3]
    res = model.predict(img, conf=0.25, imgsz=640, device=DEVICE, verbose=False)[0]
    out = []
    for b in res.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        nom = NOMS[int(b.cls)]
        if nom in CIBLES:
            xc = ((x1 + x2) / 2) / W
            d, i = viser(xc)
            out.append((nom, float(b.conf), xc, (y2 - y1) / H, d, i))
    return sorted(out, key=lambda o: o[4])      # le plus proche d'abord

# ---------------- Décision ----------------
def seuil_decide(c, d, b, k):
    return c > 0.5 and d < 2.0 and b > 20 and k < 90


def decider(c, d, b, k):
    """Retourne (decision, score). Le score n'existe que pour le flou."""
    if METHODE == "flou":
        return fis_a_decide(c, min(d, 5.0), b, k)
    return seuil_decide(c, d, b, k), None


# ---------------- Boucle principale ----------------
dernier, premiere = 0.0, True
log("DBG: boucle demarre")
while robot.step(dt) != -1:
    t = robot.getTime()
    if etat != "VIDER":
        batt = max(0.0, batt - BATT_PAR_S * DT_S)

    # ----- CAMPAGNE : distance parcourue et conditions de fin de run -----
    _p = plan(ME.getPosition())
    if _prev is not None:
        distance += math.hypot(_p[0] - _prev[0], _p[1] - _prev[1])
    _prev = _p
    if cfg:
        restants = sum(1 for o in OBJETS if o["nom"] in VALIDES and not o["pris"])
        if batt <= 0.0:
            batt_epuisee = 1
            terminer()
            break
        if restants == 0 or t >= cfg["max_sim_time"]:
            terminer()
            break

    s = secteurs()
    devant = min(s[3], s[4])
    ca, cb = min(s[1], s[2]), min(s[5], s[6])

    if t - dernier > 0.15:
        vus, dernier = detecter(), t
        if premiere:
            log("DBG: 1ere detection ok")
            premiere = False
    if vus:
        cible, vu_a = vus[0], t
    visible = (cible is not None) and ((t - vu_a) < 0.4)

    # ----- déclencheur du retour à la base -----
    if etat not in ("RETOUR_BASE", "VIDER"):
        if bac >= BAC_PLEIN:
            vers_base("bac plein")
        elif batt < BATT_MIN:
            vers_base("batterie faible")

    # ----- EXPLORER -----
    if etat == "EXPLORER":
        if sens == 0 and devant < SEUIL:
            sens = 1 if ca > cb else -1
        elif sens != 0 and devant > SEUIL + 0.3:
            sens = 0
        if sens == 0:
            vitesse(3.0, 3.0)
        else:
            vitesse(-2.0 * sens, 2.0 * sens)
        if visible and t > pas_avant:
            changer("ALIGNER")

    # ----- ALIGNER + EVALUER -----
    elif etat == "ALIGNER":
        if not visible and t - t_etat > 1.5:
            changer("EXPLORER")
        elif visible:
            err = cible[2] - 0.5
            if INVERSER_CAM:
                err = -err
            if abs(err) < 0.06:
                nom, conf, dist, idx = cible[0], cible[1], cible[4], cible[5]
                # CAMPAGNE : bruit identique pour les deux méthodes (mêmes graines)
                _pas = int(t / DT_S)
                conf = noisy(cfg, "conf", _pas, 0, conf, 0.0, 1.0)
                dist = noisy(cfg, "dist", _pas, 0, dist, 0.0, 99.0)
                ok, score = decider(conf, dist, batt, bac)
                ok = ok and idx is not None
                reel = OBJETS[idx]["nom"] if idx is not None else "?"
                sc = f" score={score:.1f}" if score is not None else ""
                log(f"EVALUER [{METHODE}] : YOLO={nom} (reel={reel}) conf={conf:.2f} "
                    f"dist={dist:.2f} bac={bac:.0f}{sc} -> {'COLLECTER' if ok else 'IGNORER'}")
                if ok:
                    if reel not in VALIDES:
                        n_decl_faux += 1          # faux déclenchement : on part vers un mauvais objet
                    cible_id = idx
                    changer("APPROCHER")
                elif conf > 0.5 and dist > 2.0:
                    log("   objet sur mais loin : on avance puis on reevalue")
                    pas_avant = t + 1.5
                    sens = 0
                    changer("EXPLORER")
                else:
                    changer("IGNORER")
            else:
                k = max(-2.0, min(2.0, -err * 8))
                vitesse(-k, k)
        else:
            vitesse(0, 0)

    # ----- APPROCHER (cible verrouillée, indépendante de la caméra) -----
    elif etat == "APPROCHER":
        if cible_id is None or OBJETS[cible_id]["pris"]:
            oublier_cible()
            changer("EXPLORER")
            continue
        d, ang = mesure(cible_id)
        if d < D_COLLECTE:
            changer("COLLECTER")
        elif t - t_etat > 25:
            log("   approche trop longue : abandon")
            oublier_cible()
            changer("EXPLORER")
        elif abs(ang) > 0.5:
            k = max(-2.0, min(2.0, ang * 4))
            vitesse(-k, k)
        else:
            k = ang * 3
            vitesse(2.5 - k, 2.5 + k)

    # ----- COLLECTER (l'objet est déplacé hors de l'arène) -----
    elif etat == "COLLECTER":
        vitesse(0, 0)
        ok, reel = False, "?"
        if cible_id is not None and not OBJETS[cible_id]["pris"]:
            d, _a = mesure(cible_id)
            if d < 0.9:
                o = OBJETS[cible_id]
                o["pris"] = True
                reel = o["nom"]
                n_pris = sum(1 for x in OBJETS if x["pris"])
                o["tr"].setSFVec3f([HORS_ARENE + n_pris, HORS_ARENE, 0.5] if Z_UP
                                   else [HORS_ARENE + n_pris, 0.5, HORS_ARENE])
                try:
                    o["node"].resetPhysics()
                except Exception:
                    pass
                ok = True
        if ok:
            bac += BAC_PAR_OBJET
            if reel in VALIDES:
                n_ok += 1
            else:
                n_faux += 1
            log(f"COLLECTE ! reel={reel} bac={bac:.0f} %  batt={batt:.0f} %  "
                f"| bons={n_ok} faux={n_faux} vidages={n_vidages}")
        else:
            log("echec de collecte")
        oublier_cible()
        dernier = t
        pas_avant = t + 1.0
        changer("EXPLORER")

    # ----- IGNORER -----
    elif etat == "IGNORER":
        vitesse(-2.0, 2.0)
        if t - t_etat > 0.8:
            pas_avant = t + 2.0
            changer("EXPLORER")

    # ----- RETOUR_BASE : on rentre en évitant les obstacles -----
    elif etat == "RETOUR_BASE":
        d, ang = mesure_pt(BASE)
        if d < R_BASE:
            base_ok += 1
            changer("VIDER")
        elif t - t_etat > T_MAX_RETOUR:
            log("   retour trop long : on vide quand meme")
            base_fail += 1
            changer("VIDER")
        else:
            if sens == 0 and devant < SEUIL:
                sens = 1 if ca > cb else -1
            elif sens != 0 and devant > SEUIL + 0.3:
                sens = 0
            if sens != 0:
                vitesse(-2.0 * sens, 2.0 * sens)
            elif abs(ang) > 0.5:
                k = max(-2.0, min(2.0, ang * 4))
                vitesse(-k, k)
            else:
                k = ang * 3
                vitesse(2.5 - k, 2.5 + k)

    # ----- VIDER : le bac est vidé et la batterie rechargée -----
    elif etat == "VIDER":
        vitesse(0, 0)
        if t - t_etat > T_VIDAGE:
            bac, batt = 0.0, 100.0
            n_vidages += 1
            log(f"VIDAGE OK : bac=0 %  batt=100 %  | bons={n_ok} faux={n_faux} vidages={n_vidages}")
            oublier_cible()
            sens = 0
            dernier = t
            pas_avant = t + 1.0
            changer("EXPLORER")
