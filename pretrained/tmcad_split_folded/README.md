# TMCAD-Pretraining-Split (test → train gefaltet)

Dieser Split wird fürs **Vortraining** auf TMCAD verwendet. Der ursprüngliche
Test-Split ist **ins Training gefaltet**, weil die TMCAD-Testzahl im
Transfer-Setup ohnehin nicht berichtet wird (die unverzerrte Auswertung passiert
auf dem Robot-Datensatz). Die **Validierungsmenge bleibt unverändert** und dient
nur der Checkpoint-Auswahl (`best.ckpt` = min `val_loss`, `best_acc.ckpt` = max
`val_acc`) und der Overfitting-Überwachung — sie fließt nie in die Gewichte ein.

```
train.txt : 8189 Teile  (= ursprüngliches train 6745  +  test 1444)
val.txt   : 1446 Teile  (unverändert)
test.txt  : leer         (bewusst; wird im Training nicht genutzt)
```
Herkunft: stratifiziert-nach-Klasse 70/15/15, Seed 42, abzüglich der 68 Teile,
die im Parallel-Experiment nicht verarbeitet werden konnten. Zahlen + SHA-256
stehen in `manifest.json`.

---

## Nutzung für UV-Net
Diese drei `.txt` als Split-Quelle verwenden (die `.bin`-Graphen bleiben in
`tmcad_graphs`):

- **Kaggle:** als Dataset hochladen, dessen Name `uvsplit` enthält (z. B.
  `uvsplits-folded`) → das Pretrain-Notebook findet es automatisch; ODER den
  bestehenden `uvsplits`-Dataset-Inhalt durch diese Dateien ersetzen.
- **Lokal/CLI:** `python classification.py train --dataset tmcad
  --dataset_path <tmcad_graphs> --split_dir tmcad_split_folded ...`

---

## Denselben Split für einen ANDEREN Backbone (Vergleichbarkeit)

Damit ein zweites Modell (andere Architektur/Methode) auf **exakt derselben**
Train/Val-Aufteilung trainiert, gilt die Regel: **nicht neu würfeln — dieselben
Dateien wörtlich wiederverwenden.**

**Anweisung (an die andere Pipeline):**

1. Jede TMCAD-Komponente wird durch einen **stabilen Stem** identifiziert:
   `<klasse>__<pfad>` (z. B. `bearing__12`, `bolt_screw__bolt__5`) — das
   path-geflachte Schema aus `process/tmcad_to_graphs.py`. Bilde die Teile deiner
   Pipeline auf **genau diese Stems** ab.
2. **Trainiere** ausschließlich auf den Stems in `train.txt` (8189).
3. **Wähle** den besten Checkpoint ausschließlich auf den Stems in `val.txt`
   (1446). Verwende dafür dieselbe Auswahlregel (min `val_loss`), damit beide
   Modelle dasselbe Objekt vergleichen.
4. Nimm **kein** val-Beispiel ins Training und **kein** train-Beispiel in die
   Auswahl. `test.txt` ist leer und wird nicht benutzt.
5. **Verifiziere die Identität** über die SHA-256 aus `manifest.json`:
   ```bash
   sha256sum train.txt val.txt
   ```
   Müssen mit `manifest.json → sha256` übereinstimmen. Nur dann sind die Mengen
   bit-identisch und die Backbones fair vergleichbar.

> Kurz: **dieselben `train.txt`/`val.txt` an beide Trainings geben.** Eine
> Neuberechnung (anderer Seed, andere Datenmenge, andere Rundung) ergäbe eine
> andere Aufteilung und machte den Vergleich ungültig.

---

## Falls der Split in einer fremden Umgebung neu erzeugt werden MUSS
(nur wenn die Dateien dort nicht verfügbar sind — sonst immer die Dateien nutzen)

1. Ausgangspunkt: stratifizierter 70/15/15-Split pro Klasse, `random.Random(42)`,
   erzeugt von `process/tmcad_to_graphs.py:make_splits` (siehe dortige exakte
   Schritt-für-Schritt-Beschreibung: pro Klasse `sorted()` → `rng.shuffle` →
   `n_test=max(1,round(n*0.15))`, `n_val=max(1,round(n*0.15))`,
   `n_val=min(n_val,n-n_test-1)`, Rest = train).
2. Entferne die 68 im Parallel-Experiment gescheiterten Stems aus allen drei
   Mengen.
3. **Falte:** neues `train = train ∪ test` (lexikografisch sortiert, dedupliziert),
   `val` unverändert, `test` leer.
4. Prüfe gegen `manifest.json` (Zählungen + SHA-256). Weichen die Hashes ab, ist
   die Aufteilung NICHT identisch — dann die Original-`.txt` beschaffen statt neu
   zu erzeugen.
