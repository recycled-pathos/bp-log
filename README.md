# BP Log

Photograph the screen of an Omron X7 Smart blood pressure monitor and the app logs systolic, diastolic and pulse.
All data stays on the phone, in the browser's IndexedDB.

## How it works

1. **Photo.** "New reading" opens the phone's own camera. Take an ordinary photo of the monitor; no lining up.
2. **Screen finder** (`app/js/finder.js`). A small CNN predicts the 4 corners of the LCD panel. It runs twice:
   first on the whole photo, then on a straightened, zoomed view to refine the corners.
   The screen is then perspective-corrected into a fixed-size crop.
3. **Digit slots** (`app/layout.json`). Each digit sits at a fixed position on the straightened screen, so the
   crop is cut into slots (3 each for SYS, DIA and pulse, plus the small history display for training).
4. **Digit model** (`app/js/cnn.js`). A ~28k-parameter CNN classifies each slot as `0`–`9` or blank.
5. **Confirm.** You check the values and fix any highlighted digit. Every confirmed photo, with its screen corners,
   becomes training data for both models.

Both models run in plain JS on the phone. Nothing is uploaded.

## Project layout

```
app/                 the installable web app (static files, no build step)
  layout.json        display aspect + digit slot positions, shared with training
  model/weights.json the trained model (written by training/train.py)
training/
  synth.py           synthetic 7-segment digit generator
  data.py            loads real photos exported from the app
  train.py           trains the digit model, exports app/model/weights.json
  finder.py          screen-finder network; finder_data.py = augmentation + two-pass search
  train_finder.py    trains the screen finder, exports app/model/finder.json
  parity_test.mjs    checks the JS preprocessing + model match Python exactly
  preview.py         contact sheet of model inputs, for eyeballing
```

## Collecting training photos: training sessions

The X7 Smart's memory buttons (◁ ▷) don't change the big main reading. They change the small **history display**
on the left. So the layout also has `prior_*` slots for the history digits. They're used only for training, and
they give the model digit variety.

1. In the app, open ⚙︎ → turn on **Training session**.
2. Photograph the screen, type or check the small history values, then tap **Save & next**. Press ◁ on the monitor and repeat.
   The main reading is carried over from the previous photo, so you only type it once.
3. Training-session photos are kept out of your log and CSV export.

## Retraining with your own photos

1. In the app, open ⚙︎ → **Export photos + labels (.zip)**.
2. Unzip it into `training/data/` (one folder per export is fine, duplicates are skipped).
3. Run:
   ```
   cd training
   .venv\Scripts\python train.py
   .venv\Scripts\python train_finder.py
   node parity_test.mjs
   node finder_parity_test.mjs
   ```
4. Redeploy the `app/` folder. The new `model/weights.json` is picked up on the next launch.

`train.py` holds back 20% of your photos and reports how many it reads perfectly.
`python train.py --eval` re-checks the last trained model on every labelled photo.

Raw phone photos (not taken in the app) can be used too. `match_display.py` finds the screen in each photo by
feature-matching against a straightened reference (`.cache/reference.png`). Its corners then go in the
`corners` column of a `labels.csv` (see `data.py`).

**Tip:** the monitor's memory button recalls past readings, so one sitting can give many differently-numbered photos.
Vary the lighting and angle.

## Running it

- **On this PC:** `python -m http.server 8000 -d app`, then open http://localhost:8000 (uses the webcam).
- **On a phone:** the camera only works over HTTPS. Host the `app/` folder on any static HTTPS host
  (e.g. GitHub Pages), open it in Chrome (or Safari on iPhone), then "Add to Home screen".
