# TASI-ROBOT — Autonomous waste-collecting robot (YOLOv8 + fuzzy logic + Webots)

A simulated Pioneer 3-DX robot explores an arena, **detects litter with a YOLOv8 camera model**, decides *whether it is worth collecting* with a **fuzzy-logic controller (Mamdani FIS)**, and manages its battery and bin, returning to base to empty and recharge.

The project also contains a **statistical comparison campaign**: the fuzzy decision is compared with a classic fixed-threshold rule across 5 scenarios, using paired random seeds and Wilcoxon tests.

> Code comments and logs are in French (the project was developed for a French-language course); this README is in English.

## How it works

```
 Camera ──► YOLOv8 ──► class + confidence ┐
 Lidar  ──► obstacle avoidance            │      ┌─► collect / ignore
 Odometry/battery/bin level ──────────────┴─► FIS ─┤
        (conf, distance, battery, bin)  → score 0-100 (> 50 = collect)
```

**Robot state machine** (`webots/controllers/Campagne/Campagne.py`):
`EXPLORER → ALIGNER (evaluate) → APPROCHER → COLLECTER → EXPLORER …`, with `RETOUR_BASE → VIDER` triggered when the battery drops below 20 % or the bin is ≥ 90 % full.

**Detection classes** (5): `canette` (can), `bouteille` (bottle), `paper_cup`, `tissues` are collected; `autre_objet` ("other object") is a **decoy that must not be collected**.

**Fuzzy controller FIS-A** (`fuzzy_logic/fuzzy_decision.py`): inputs *YOLO confidence, distance, battery, bin fill*; output *collection score* (centroid defuzzification); 10 rules, including hard "vetoes" for a full bin or low battery.
The baseline it is compared to is `seuil_decide`: `conf > 0.5 and dist < 2 m and battery > 20 and bin < 90`.

| Fuzzy decision surface (battery 70 %, bin 20 %) | YOLO confidence: true vs false positives |
|---|---|
| ![surface](docs/images/surface_FIS_A.png) | ![hist](docs/images/hist_conf_B.png) |

**Two detectors are trained:** model **A** on real images only (TACO), model **B** on TACO + simulated Webots images. The robot uses B.

## Repository layout

```
configs/        YOLO dataset configs (relative paths - no editing needed)
datasets/       TACO → YOLO conversion, dataset audits / visual checks
training/       train / evaluate models A and B, confidence histogram, class check
fuzzy_logic/    fuzzy_decision.py (FIS-A + threshold baseline + self-tests), mission.py (state machine prototype, no simulator)
webots/         Webots project: worlds/, controllers/, protos/, shared/scene.py
campaign/       experiment launcher, config, analysis script, pilot results
models/         put trained weights here (best_B.pt) - not in git
docs/images/    figures
archive/        earlier development steps (not needed)
```

Webots controllers:

| Controller | Purpose |
|---|---|
| `Campagne` | **Main mission controller** (YOLO + FIS or threshold + state machine). Used by `Campagne.wbt` |
| `Capture_Dataset` | Generates labelled simulated images for YOLO (`Capture_Test.wbt`) |
| `Check_Recognition` | Verifies Webots' `Recognition` labels (`test_protos.wbt`, `collecteur.wbt`) |
| `Check_Environment` | Prints Python/torch/CUDA and the robot's device list |
| `Collecteur2` | Hardware/scene diagnostic without any AI dependency (`collecteur.wbt`) |

## Requirements

- Python 3.10+ (developed on 3.12)
- [Webots](https://cyberbotics.com) **R2025a** (worlds use `#VRML_SIM R2025a`)
- A GPU is recommended for training (developed on a GTX 1050 Ti); the robot controller runs on CPU
- Python packages: see `requirements.txt`

```bash
git clone https://github.com/nour00medini-boop/tasi-robot.git
cd tasi-robot
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

For PyTorch with CUDA, install it first from [pytorch.org](https://pytorch.org/get-started/locally/).

## Quick start

### 1. Try the fuzzy controller (no simulator, no data needed)
```bash
python fuzzy_logic/fuzzy_decision.py    # coverage test, sanity cases, veto tests, saves the decision surface
python fuzzy_logic/mission.py           # state machine on fake data, fuzzy vs threshold
```

### 2. Run the robot in Webots
You need the detector weights first (see step 3 or `models/README.md`): place them at `models/best_B.pt`.

1. In Webots: *Tools ▸ Preferences ▸ Python command* → the Python of the venv above (it must have `ultralytics` installed).
2. Open `webots/worlds/Campagne.wbt` and press play.
   Run by hand, the controller uses fuzzy decision with seed 42. Edit `METHODE` (`"flou"` or `"seuil"`) at the top of `Campagne.py` to switch.

### 3. Build the datasets and train (optional - to reproduce the detectors)
```bash
# Real images: download TACO (http://tacodataset.org) so that TACO/data/annotations.json exists
python datasets/convert_taco.py          # → dataset/  (70/15/15 split, 5 classes)
python datasets/audit_dataset.py taco    # class counts per split

# Simulated images: open webots/worlds/Capture_Test.wbt and run it
#   → webots/dataset_webots/

python training/train_A.py               # TACO only
python training/train_B.py               # TACO + Webots
python training/eval_B.py                # mAP on TACO test and Webots test
cp runs/detect/runs_tasi/B_taco_webots/weights/best.pt models/best_B.pt
```
No GPU? Set `device="cpu"` in the training scripts.

### 4. Run the experimental campaign
Compares `seuil` (threshold) and `flou` (fuzzy) over **5 scenarios** with identical seeds for both methods (so the scene and the injected noise are the same):

| Scenario | What changes |
|---|---|
| `nominal` | 2 objects of each of the 5 types |
| `bruit` | multiplicative noise on confidence (±20 %) and distance (±10 %) |
| `ambigus` | +8 extra decoys |
| `contraintes` | start with 45 % battery and a 40 % full bin |
| `dense` | 5 objects of each type |

```bash
export WEBOTS_EXE=/path/to/webots      # optional; sensible default per OS (Windows/macOS/Linux)
python campaign/run_campaign.py --split pilot               # 1 seed × 5 × 2 = 10 runs
python campaign/run_campaign.py --split val  --n-seeds 5
python campaign/run_campaign.py --split test --n-seeds 15   # up to 30 seeds
python campaign/analyse_campagne.py campaign/results/results_test.csv --out campaign/analyse
```
The launcher resumes automatically (finished runs in the CSV are skipped). Do **not** use `--no-rendering`: the camera, hence YOLO, needs rendering. Runs that crash or time out are logged, excluded from the statistics, and counted in `resume.txt`.

The analysis produces `tableau_resultats.csv/.md`, bar charts `fig_*.png`, and an honest summary (Wilcoxon paired test with Holm correction per metric).

## Results so far

Only the **pilot** (1 seed, 10 runs) is included in `campaign/results/`. One seed per scenario is far too little for any conclusion — the analysis script reports no significant difference, as expected. Run the `val` / `test` splits to get meaningful numbers.

## Configuration cheat-sheet

| What | Where |
|---|---|
| Fuzzy membership functions / rules | `fuzzy_logic/fuzzy_decision.py` (`build_fis_a`) |
| Threshold baseline parameters | `seuil_decide` in the same file |
| Scenarios, seeds, timeouts, Webots path | `campaign/campaign_config.py` |
| Robot speeds, battery drain (0.1 %/s), bin size (3 objects), return thresholds | top of `Campagne.py` |
| Arena size / object placement | `webots/shared/scene.py` |
| Training hyper-parameters | `training/train_*.py` |

## Troubleshooting

- **`Poids YOLO introuvables`** – weights missing; see `models/README.md`.
- **Webots crashes at start / torch errors** – in `Campagne.py` keep `DEVICE = "cpu"`; make sure Webots' Python command points to an environment with `ultralytics`.
- **Robot turns away from the object** – set `INVERSER_CAM = True` in `Campagne.py`.
- **Manual run behaves like the last campaign run** – delete `campaign/current_run.json` (the controller reads it if present).
- **CUDA out of memory in training** – `batch=8`; **freezes** – `workers=0`.
- **Dataset not found by YOLO** – run the scripts after generating `dataset/` and `webots/dataset_webots/`; the configs in `configs/` use paths relative to themselves.

## Credits

- [TACO – Trash Annotations in Context](http://tacodataset.org) for the real litter images (check its image licences before redistributing).
- [Webots](https://cyberbotics.com), [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), [scikit-fuzzy](https://github.com/scikit-fuzzy/scikit-fuzzy).
