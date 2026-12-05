# Image dataset: how to build the image-pair corpus

**Nothing is trained.** CLIP and BLIP are used as pretrained models. The image pairs are only used for
1. **development / calibration**: choose the CLIP thresholds (`split=dev`);
2. **final test**: evaluate the whole system on unseen pairs (`split=test`).

The repository ships **no real image**. Real multimodal evaluation is therefore **not done** until you add some.
Synthetic images (`python scripts/make_smoke_images.py`) are for smoke tests only: they say nothing about quality.

## 1. Where to get licensed images
Wikimedia Commons (CC BY / CC BY-SA / CC0), Unsplash and Pexels (free licences), Flickr (filter on CC licences).
Avoid press agency photos (AFP, Reuters...) and anything without a clear licence. Keep the licence and URL for each file
(columns `license`, `source_url`): the PDF asks for it.

## 2. Where to put them
`data/images/<category>/<file>.jpg` (jpg, png, webp, bmp, gif; < 15 MB). Suggested folders already exist:
`sports, politics, economy, technology, health, culture, religion, generic`
(`generic` = portraits, logos, archive photos). The folder is organisational only: the label that counts is `expected_match`.

## 3. Associate images with Arabic articles: `data/image_pairs.csv`
| column | meaning |
|---|---|
| `pair_id` | unique id |
| `article_id` | id in `data/corpus.json` (e.g. `sanad_000010`) |
| `image_path` | path relative to `data/images/` |
| `expected_match` | `coherent` (image fits the article), `incoherent` (deliberate mismatch), `generic` (portrait/logo/archive: expected *indeterminee*) |
| `split` | `dev` (calibration) or `test` (final evaluation). **Never put the same article or image in both.** |
| `category`, `license`, `source_url`, `notes` | optional / provenance |

See `data/image_pairs.example.csv` (illustrative rows, files do not exist).

## 4. Build matching and mismatching pairs
* Matching: pick a corpus article (sports) and a sports photo -> `coherent`.
* Mismatching: pair the **same kind of article** with a photo of another topic (economy article + football photo) -> `incoherent`.
  Reuse an article in several pairs **within the same split**, never across dev and test.
* Portraits / logos / archive photos -> `generic`.
* Aim for at least ~30 `coherent` and ~30 `incoherent` dev pairs (the script warns below that) and a separate test set.
* Optional: list the article ids you use in a text file and rebuild the corpus with
  `python builders/build_corpus.py --pairs ids.txt` so these articles are held out of the classifier training.

## 5. Run the evaluation
```bash
python scripts/download_models.py                 # once, needs internet
python eval/calibrate_thresholds.py               # dev pairs -> precision/recall curves, eval/results/thresholds_dev.json
python eval/calibrate_thresholds.py --apply       # writes low/high into server/config/coherence.yaml (stays provisional if too few pairs)
python eval/eval_coherence.py                     # test pairs, frozen thresholds -> alert precision/recall, failures
python eval/eval_agent.py --pairs-split test --modes multi single   # JSON validity, tool-call rate, latency, tokens
```
Report the thresholds as **calibrated on your dev set** (with its size), never as universal values.
