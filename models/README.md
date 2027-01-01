# Pinned OCR models

Store only explicitly licensed model artifacts here. Record each artifact in a
reviewed manifest with its engine, model name, source/license, and SHA-256 hash.

## Models available

| Model | Engine | Source | Licence | Size |
|---|---|---|---|---|
| `greek-english_porson_sophoclesplaysa05campgoog.mlmodel` | Kraken | AjaxMultiCommentary/OCR-kraken-models | CC-BY-4.0 | 17 MB |
| `greek-german_serifs_sophokle1v3soph.mlmodel` | Kraken | AjaxMultiCommentary/OCR-kraken-models | CC-BY-4.0 | 18 MB |
| `greek-german_serifs_bsb10234118.mlmodel` | Kraken | AjaxMultiCommentary/OCR-kraken-models | CC-BY-4.0 | 18 MB |
| `greek-polytonic_multibook.mlmodel` (default) | Kraken | this project | CC-BY-SA-4.0 | 18 MB |

The first three are the Ciaconna-family models described in arXiv 2110.06817, trained on
the Pogretra dataset for polytonic/ancient Greek print. All four are validated
by their SHA-256 hashes in `manifest.json`.

The shared core exposes `sha256_file()` and `verify_model_hash()` for adapters
and CI to validate artifacts before recognition.

## The default model, `greek-polytonic_multibook.mlmodel`

Fine-tuned from `greek-german_serifs_sophokle1v3soph.mlmodel` (AjaxMultiCommentary, CC-BY-4.0). The training
data is 14,839 printed lines from 29 books, most of them also as artificially worn copies: page images from Wikimedia
Commons, text from the proofread pages of Wikisource (CC-BY-SA-4.0, by the Wikisource contributors). The model is shared under CC-BY-SA-4.0 for that reason.
Another 5,000 lines are text of the same books set in eight free fonts and worn like scans: GFS Porson, GFS Didot Classic,
GFS Baskerville, GFS Bodoni, GFS Solomos, Theano Didot, Theano Modern and Theano Old Style (SIL Open Font License). Some
line numbers were set in four fonts that come with Windows.
Results are in `docs/ENGINE_ACCURACY.md`. Retrained twice on 2026-12-31 under the same name; the earlier versions are in
the git history.

Trained on (file names on Wikimedia Commons or Wikisource):

- Athides Aurai Georgios Vizyinos
- Manussos
- Ελεγεία και Σάτιρες
- The New Testament in the Original Greek (1894)
- Βίοι Πελοποννησίων ανδρών
- Περί νομίσματος και της κτητικής δυνάμεως των πολύτιμων μετάλλων κατά τους βυζαντινούς χρόνους
- Σύνταγμα της Κρητικής Πολιτείας 1907
- Τα ψηλά βουνά, 1918
- Ημερολόγιο Σκόκου (1886)
- Γεωργίου X. Ζαλοκώστα Τα άπαντα
- Η εθνική ημών μουσική
- Διήγησις ακριβής όπως εβαπτίσθη το των Ρώσσων Έθνος
- Διονύσου Διθύραμβοι
- Η βιογραφία του στρατηγού Γεωργίου Καραϊσκάκη
- Συριανά Αφηγήματα, Εμμανουήλ Ροΐδου
- Ελληνομνήμων Αρ.1 (1843)
- Aeschylus (Smyth 1926) v2
- Ésope - Fables - Émile Chambry
- Μελέτη 1 (1912)
- Περί του Ανατολικού ζητήματος Δημήτριος Αινιάν
- Homeri Opera, vol. 1 (1920)
- Lucian, Vol 3
- Aeschylus (Smyth 1927) v1
- HermannUsenerEpicurea1887
- Marini Vita Procli Graece et Latine (1814)
- Hermetis Trismegisti Poemander (1854)
- Λουκής Λάρας (1881)
- Η Βάρβιτος
- Μελέτη 2 (1912)

Kept out of the training, for testing:

- Λόγια της πλώρης (1924)
- Η Α. Θ. Παναγιότης ο Άνθιμος ο Ζ. εν Καλύμνω
- Apollonii Rhodii Argonautica (1900)
- Ο Κόδρος
- Το ποιητικόν έργο του Κ. Π. Καβάφη

## Getting the files

The `.mlmodel` files are stored in Git LFS. After cloning, run `git lfs pull` (or
`git lfs pull --include="models/<name>.mlmodel"` for one). Without it each file is a
~130-byte pointer, and the ensemble refuses to start with a message saying so.

## Adding a model

1. Place the artifact file here.
2. Compute its SHA-256 digest: `python -c "from omniocr.infrastructure.models import sha256_file; print(sha256_file('models/your-model.mlmodel'))"`
3. Add an entry to `manifest.json` with engine, name, source, licence, sha256.

One entry for Kraken has `"default": true`. Without it, or when its file is missing, OmniOCR uses
the only other model and says so on stderr. Among several it stops with an error that lists them,
because the filename does not say which one reads best. It also stops when `manifest.json` cannot
be read.

## Promoted models

`scripts/train_kraken.py` promotes a fine-tuned model only if it beat its parent on the held-out
test split. Promotions are kept in `models/promoted/` (`promoted.json` plus the weights) and are
not committed. `omniocr run` uses the newest promotion for its `--script` when `--model` is not
given, and prints which one on stderr. To go back to the manifest default, pass `--model` with that
model's path, or delete `models/promoted/`. `scripts/train_kraken.py` starts from the same model
when `--base-model` is omitted, so each fine-tune continues from the last promotion.

A promotion is used only while it, or the promotions it continues from, started from the current
manifest default: it was measured against that model and no other. After the default changes, or
when `--base-model` named another model, the promotion stays on disk and is not used. Pass
`--model` to use it anyway. Promotions stored before their parent was recorded are still used.
`omniocr doctor` lists these, the ones that are not used, and damaged records.
