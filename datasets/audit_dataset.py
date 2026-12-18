"""Compte images / étiquettes / instances par classe et par split.

    python datasets/audit_dataset.py            # TACO et Webots
    python datasets/audit_dataset.py taco       # un seul jeu
"""
import glob, collections, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JEUX = {"taco": ROOT / "dataset", "webots": ROOT / "webots" / "dataset_webots"}
names = ["canette", "bouteille", "paper_cup", "tissues", "autre_objet"]

for nom in (sys.argv[1:] or JEUX):
    base = JEUX[nom]
    print(f"##### {nom} ({base})")
    for s in ("train", "val", "test"):
        imgs = glob.glob(f"{base}/images/{s}/*.*")
        labs = glob.glob(f"{base}/labels/{s}/*.txt")
        c, empty = collections.Counter(), 0
        for f in labs:
            L = [l for l in open(f) if l.strip()]
            empty += (len(L) == 0)
            for l in L:
                c[int(l.split()[0])] += 1
        print(f"{s}: {len(imgs)} images, {len(labs)} étiquettes, {empty} vides")
        print("   ", {names[k]: v for k, v in sorted(c.items())})
