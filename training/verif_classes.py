from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
JEUX = {
    "TACO":   ROOT / "dataset",
    "WEBOTS": ROOT / "webots" / "dataset_webots",
}
IDS, N, T = [0, 1], 6, 128

lignes = []
for nom, base in JEUX.items():
    for cid in IDS:
        crops = []
        for lab in sorted((base / "labels" / "train").glob("*.txt")):
            if len(crops) >= N:
                break
            for l in lab.read_text().splitlines():
                p = l.split()
                if len(p) < 5 or int(p[0]) != cid:
                    continue
                imgs = list((base / "images" / "train").glob(lab.stem + ".*"))
                if not imgs:
                    continue
                im = cv2.imread(str(imgs[0]))
                if im is None:
                    continue
                h, w = im.shape[:2]
                x, y, bw, bh = map(float, p[1:5])
                x1, y1 = int((x - bw / 2) * w), int((y - bh / 2) * h)
                x2, y2 = int((x + bw / 2) * w), int((y + bh / 2) * h)
                c = im[max(0, y1):y2, max(0, x1):x2]
                if c.size:
                    crops.append(cv2.resize(c, (T, T)))
                    break
        while len(crops) < N:
            crops.append(np.zeros((T, T, 3), np.uint8))
        bandeau = np.zeros((T, 200, 3), np.uint8)
        cv2.putText(bandeau, f"{nom} id={cid}", (8, T // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        lignes.append(np.hstack([bandeau] + crops))

sortie = ROOT / "docs" / "images" / "verif_classes.png"
sortie.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(sortie), np.vstack(lignes))
print("verif_classes.png enregistree")