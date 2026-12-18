# Webots PROTOs

Five PROTO objects, one per YOLO class, plus the decoy.

| File | YOLO class (`model` field) | Role |
|---|---|---|
| `Canette.proto` | canette | target to collect |
| `Bouteille.proto` | bouteille | target to collect |
| `PaperCup.proto` | paper_cup | target to collect |
| `Tissues.proto` | tissues | target to collect |
| `AutreObjet.proto` | autre_objet | decoy, must NOT be collected |

## Usage

Nothing to install: the worlds in `../worlds/` reference these files with relative `EXTERNPROTO "../protos/..."` lines, so open a world from this Webots project and they load.
To add one by hand: *Add a node* > **PROTO nodes (Current Project)**.

## Notes

- The `model` field must be exactly the class name (lowercase); it is what Webots' `Recognition` returns.
- Header is `#VRML_SIM R2025a`. Change it (e.g. `R2024b`) if your Webots version differs.
- `recognitionColors` is on the `Shape`, not on the `Material`: do not move it.
- Sizes are real-world scale (can 12 cm, bottle 25 cm...). If objects are too small in the image (< 10 px at 1.5 m), multiply `radius`/`height`/`size` by ~1.8.

## Known limitations

- Plain colours by default; the optional `texture` field expects images in `protos/textures/` (not included). The dataset-capture controller uses them if present.
- One variant per class; `autre_objet` would benefit from 2-3 variants (box, tin, foam cup).
