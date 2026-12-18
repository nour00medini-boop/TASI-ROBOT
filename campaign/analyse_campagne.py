"""Analyse de la campagne : flou vs seuil, par scénario, sur des graines APPARIÉES.

Usage :
    python analyse_campagne.py results_test.csv
    python analyse_campagne.py results_pilot.csv --out analyse_pilote      (pour tester sur le pilote)

Sorties (dans le dossier --out, 'analyse' par défaut) :
    tableau_resultats.csv   tous les chiffres (moyenne, écart-type, différence, p-values)
    tableau_resultats.md    même tableau lisible, à recopier dans Word
    fig_*.png               figures pour le rapport
    resume.txt              ce qu'il faut dire honnêtement (graines, crashs, tests significatifs)

Dépendances : pandas, numpy, scipy, matplotlib.
"""
import argparse, os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDRE = ["nominal", "bruit", "ambigus", "contraintes", "dense"]
COULEURS = {"seuil": "#888888", "flou": "#1f77b4"}

# nom : (libellé, sens souhaité)  ->  "+" plus grand = mieux, "-" plus petit = mieux
METRIQUES = {
    "taux_collecte": ("Taux de collecte réussie (collectés / valides)", "+"),
    "false_collect": ("Fausses collectes (objets non valides ramassés)", "-"),
    "false_trigger": ("Faux déclenchements (départs vers un mauvais objet)", "-"),
    "missed":        ("Objets valides manqués", "-"),
    "complete":      ("Missions terminées (0/1)", "+"),
    "sim_time":      ("Temps de mission (s, plafonné)", "-"),
    "distance":      ("Distance parcourue (m)", "-"),
    "batt_depleted": ("Batterie épuisée (0/1)", "-"),
    "base_fail":     ("Retours base échoués", "-"),
}
PRINCIPALES = ["taux_collecte", "false_collect", "false_trigger", "sim_time"]


def holm(p):
    """Correction de Holm (contrôle du risque global sur plusieurs tests). NaN ignorés."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    idx = [i for i in np.argsort(np.where(np.isnan(p), np.inf, p)) if not np.isnan(p[i])]
    m, run = len(idx), 0.0
    for rang, i in enumerate(idx):
        run = max(run, (m - rang) * p[i])
        out[i] = min(1.0, run)
    return out


def charger(chemin):
    df = pd.read_csv(chemin)
    df["seed"] = df["seed"].astype(int)
    brut = df.copy()
    df = df[df["status"] == "ok"].copy()
    for c in ["n_valides", "collected_ok", "false_collect", "false_trigger", "missed", "complete",
              "sim_time", "distance", "batt_depleted", "base_ok", "base_fail", "vidages"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["taux_collecte"] = df["collected_ok"] / df["n_valides"]
    # Si un run a été consigné plusieurs fois, on garde la dernière ligne
    df = df.drop_duplicates(["scenario", "method", "seed"], keep="last")
    return brut, df


def paires(df, sc, metrique):
    sub = df[df["scenario"] == sc]
    w = sub.pivot(index="seed", columns="method", values=metrique)
    if not {"seuil", "flou"}.issubset(w.columns):
        return pd.DataFrame(columns=["seuil", "flou"])
    return w.dropna(subset=["seuil", "flou"])


def tester(a, b):
    """Wilcoxon apparié bilatéral. NaN si toutes les différences sont nulles ou n < 2."""
    d = np.asarray(a) - np.asarray(b)
    if len(d) < 2 or np.allclose(d, 0):
        return np.nan
    try:
        return float(wilcoxon(a, b, zero_method="wilcox").pvalue)
    except ValueError:
        return np.nan


def construire_tableau(df):
    lignes = []
    for m in METRIQUES:
        ps = []
        bloc = []
        for sc in ORDRE:
            w = paires(df, sc, m)
            if w.empty:
                continue
            p = tester(w["flou"], w["seuil"])
            ps.append(p)
            bloc.append(dict(
                scenario=sc, metrique=m, n_paires=len(w),
                moy_seuil=w["seuil"].mean(), std_seuil=w["seuil"].std(ddof=1),
                moy_flou=w["flou"].mean(), std_flou=w["flou"].std(ddof=1),
                diff_flou_moins_seuil=(w["flou"] - w["seuil"]).mean(), p_wilcoxon=p))
        corr = holm(ps) if ps else []
        for b, pc in zip(bloc, corr):
            b["p_holm"] = pc
            lignes.append(b)
    return pd.DataFrame(lignes)


def fmt(m, s):
    return "—" if pd.isna(m) else (f"{m:.2f} ± {s:.2f}" if not pd.isna(s) else f"{m:.2f}")


def fmt_p(p):
    return "—" if pd.isna(p) else ("<0,001" if p < 0.001 else f"{p:.3f}".replace(".", ","))


def ecrire_md(tab, chemin):
    with open(chemin, "w", encoding="utf-8") as f:
        for m, (lib, sens) in METRIQUES.items():
            t = tab[tab["metrique"] == m]
            if t.empty:
                continue
            f.write(f"\n### {lib}  ({'plus grand = mieux' if sens == '+' else 'plus petit = mieux'})\n\n")
            f.write("| Scénario | n paires | Seuil (moy ± σ) | Flou (moy ± σ) | Δ flou−seuil | p (Wilcoxon) | p (Holm) |\n")
            f.write("|---|---|---|---|---|---|---|\n")
            for _, r in t.iterrows():
                f.write(f"| {r.scenario} | {int(r.n_paires)} | {fmt(r.moy_seuil, r.std_seuil)} | "
                        f"{fmt(r.moy_flou, r.std_flou)} | {r.diff_flou_moins_seuil:+.2f} | "
                        f"{fmt_p(r.p_wilcoxon)} | {fmt_p(r.p_holm)} |\n")


def figure_barres(tab, m, dossier):
    t = tab[tab["metrique"] == m]
    if t.empty:
        return
    scs = [s for s in ORDRE if s in set(t["scenario"])]
    x = np.arange(len(scs))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for k, me in enumerate(["seuil", "flou"]):
        moy = [t[t.scenario == s][f"moy_{me}"].iloc[0] for s in scs]
        std = [np.nan_to_num(t[t.scenario == s][f"std_{me}"].iloc[0]) for s in scs]
        ax.bar(x + (k - 0.5) * 0.36, moy, 0.36, yerr=std, capsize=3, label=me, color=COULEURS[me])
    for i, s in enumerate(scs):
        r = t[t.scenario == s].iloc[0]
        if not pd.isna(r.p_holm) and r.p_holm < 0.05:
            ax.annotate("*", (x[i], max(r.moy_seuil, r.moy_flou) + np.nan_to_num(max(r.std_seuil, r.std_flou))),
                        ha="center", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(scs)
    ax.set_ylabel(METRIQUES[m][0], fontsize=8)
    ax.set_title(f"{METRIQUES[m][0]}\nmoyenne ± écart-type, graines appariées (* : p Holm < 0,05)", fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(dossier, f"fig_{m}.png"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="analyse")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    brut, df = charger(a.csv)
    tab = construire_tableau(df)
    tab.to_csv(os.path.join(a.out, "tableau_resultats.csv"), index=False, encoding="utf-8-sig")
    ecrire_md(tab, os.path.join(a.out, "tableau_resultats.md"))
    for m in ["taux_collecte", "false_collect", "false_trigger", "missed", "complete", "sim_time", "distance"]:
        figure_barres(tab, m, a.out)

    # ---- résumé honnête ----
    L = []
    L.append(f"Fichier : {a.csv}")
    L.append(f"Lignes totales : {len(brut)} | statuts : {brut['status'].value_counts().to_dict()}")
    L.append("Paires (graine valide pour les 2 méthodes) par scénario :")
    for sc in ORDRE:
        n = len(paires(df, sc, "taux_collecte"))
        L.append(f"  - {sc:12s} : {n} paires")
    L.append("")
    L.append("Tests significatifs après correction de Holm (p < 0,05), sur les métriques principales :")
    sig = tab[(tab["p_holm"] < 0.05) & (tab["metrique"].isin(PRINCIPALES))]
    if sig.empty:
        L.append("  Aucun. À écrire tel quel : pas de différence statistiquement détectable "
                 "avec ce nombre de graines. Ce n'est pas un échec.")
    else:
        for _, r in sig.iterrows():
            sens = METRIQUES[r.metrique][1]
            mieux = "flou" if ((r.diff_flou_moins_seuil > 0) == (sens == "+")) else "seuil"
            L.append(f"  - {r.scenario} / {r.metrique} : Δ={r.diff_flou_moins_seuil:+.2f}, p_Holm={fmt_p(r.p_holm)} -> meilleur : {mieux}")
    L.append("")
    L.append("Rappels pour le rapport :")
    L.append("  * sim_time est plafonné par MAX_SIM_TIME pour les missions incomplètes : à lire avec 'complete'.")
    L.append("  * Avec peu de graines (< 10), le test de Wilcoxon a peu de puissance : p élevé != absence d'effet.")
    L.append("  * Holm est appliqué sur les 5 scénarios, séparément pour chaque métrique.")
    L.append("  * Les runs 'crash' et 'timeout' sont exclus des statistiques mais comptés ci-dessus : à déclarer.")
    txt = "\n".join(L)
    with open(os.path.join(a.out, "resume.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    print(f"\nFichiers écrits dans : {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()