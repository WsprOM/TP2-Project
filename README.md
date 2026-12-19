# Machine Learning Predictive Maintenance – Offshore Oil Wells

A machine learning model, trained on **real sensor data from Petrobras offshore oil wells**, that raises an
alarm when a well starts to develop a problem. A small app replays recordings the model never saw and
shows the readings, the failure risk, where the problem probably is and what to check first.

## What's in this folder

| File / folder | What it is |
|---|---|
| **Well PdM Dashboard** (shortcut) | Double-click to open the app |
| `PdM_Notebook.ipynb` | **The whole project, step by step** (data → clues → training → results) |
| `app.py` | The app (5 pages: Live monitoring, Fix guide, Results, Alarm settings, About the data) |
| `models/` | The trained model + results, saved by the notebook |
| `playbook.json` | For each problem type: the zone, the part to check, the suggested fix and the first steps (easy to edit) |
| `fields.json` | The field number of each well. **Example numbers made up for this project**, because the dataset does not name the fields |
| `data/raw/` | The real well recordings (Petrobras 3W dataset) |

## Results – tested on 9 new wells the model never saw

The data is split **by well**: 31 wells to learn from, 9 completely different wells (245 recordings) as the
final test. This is the fair test: it shows how the model would do on a new platform.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 54.2% | 40.8% | 14.7% | 21.6% |
| **Random Forest (best)** | **55.1%** | **48.4%** | **68.4%** | **56.7%** |
| Classic rule, no ML (pressure > 0.5 bar or temperature > 0.5 °C change in 5 min) | 56.9% | 49.7% | 39.4% | 44.0% |

**Is machine learning worth it?** Compared with a simple rate-of-change alarm (its limits tuned on the training wells).
Both alarms must last 20 minutes in a row.

| Tested on | Alarm | F1 | Warned early | False alarms / day | Alarm on while the well is fine |
|---|---|---|---|---|---|
| **Wells it already knows** | **Our model** | **83%** | **22 of 37** | **0.14** | **0.1%** |
| | Simple alarm | 60% | 17 of 37 | 0.56 | 0.3% |
| **New wells** | Our model | 57% | 18 of 34 | 10.7 | 30% |
| | Simple alarm | 44% | 9 of 34 | 1.9 | 1% |

- **On wells it already knows, the model is better on every measure.** This is an easier test, because recordings
  from the same well look alike.
- **On new wells it is not clearly better.** It warns early more often (a median of 79 minutes ahead), but its alarm is
  on 30% of the time when the well is fine, so some early warnings may be luck. Its risk score separates problem minutes
  from normal ones only a little better than guessing (AUC 0.55, where 0.5 is guessing; on known wells it is 0.91).
- **Conclusion:** every well behaves differently, so on a real platform the model should first be trained on that
  platform's own wells, and run silently next to the existing alarms before anyone relies on it.

**Does it name the right problem?** A second Random Forest names the problem type when the alarm goes off. Each type belongs to
one part of the well, so it also tells the operator where to look.

| Tested on | First guess right | In its top 3 | First guess right, every type counted equally |
|---|---|---|---|
| Wells it already knows | 92% | 98% | 71% |
| New wells | 37% | 76% | 33% |

These count only the problem recordings where the alarm went off (113 of 131 known, 98 of 114 new). Most of them are flow
instability, so the last column is the stricter score. Some types have very few recordings.

**What changed to work on new wells**
- **Clues:** the plain sensor average was replaced by **drift** – the 5-minute average minus the well's own average
  of the last hour. Each well has its own normal pressure, so comparing a well with its own past carries over better.
- **Alarm:** risk above 50% for **20 minutes in a row** (was 3), which cut false alarms by about 4×.
- The 20 minutes and the simpler forest were chosen after seeing first results on the test wells, so the numbers may be
  slightly optimistic.

**Data cleaning** – broken sensor readings (exactly 0, or no change for 30 minutes) are marked as missing.
The downhole pressure sensor was broken in 72% of readings.

**Alarm level** – trade-off on the new wells:

| Alarm level | Recall | Precision | Early warning | False alarms / day |
|---|---|---|---|---|
| 30% | 86% | 46% | 59% | 9.9 |
| 40% | 77% | 47% | 59% | 12.8 |
| **50% (used)** | **68%** | **48%** | **53%** | **10.7** |
| 60% | 34% | 41% | 41% | 6.1 |
| 70% | 15% | 40% | 24% | 3.6 |

The 50% level was fixed in advance. Picking the best-looking level from this table would mean tuning on the test wells.

## The app

- **Live monitoring** – replays a hidden recording minute by minute: sensors, failure risk, alarm log.
  - **Which wells?** Switch between wells the model knows (default) and brand new wells (harder).
  - **Danger banner** – green, amber or a flashing red beacon, with an optional siren. "I have seen it" stops the flashing.
    After the alarm stops, it stays amber until someone presses "Mark as fixed", because readings can calm down while the problem is still there.
  - **Where is it?** A drawing of the well with the field, well, zone and part to check. The well number is real; the field number is an example.
  - **What is it, and what should we do?** The model's best guesses, with a suggested fix and first steps for each. These are a checklist written for
    this project from general practice (`playbook.json`), not made by the model. A real platform must use its own procedures.
  - **Who noticed first?** Lanes for what really happened, our model and a simple alarm without machine learning,
    so you can see which one warns first.
  - Best recordings to show: *Safety valve closes · Well 11 · 15 May 2014* (default, known well). On new wells:
    *Safety valve closes · Well 3 · 28 Jul 2017* and
    *Ice-like plug, service pipe · Well 16 · 18 Apr 2015* (the alarm comes 93 minutes ahead and the simple alarm never
    goes off, but the risk was already high before the problem began).
  - Pick a recording with the two lists at the top: what happens, then which recording.
- **Fix guide** – pick a known problem, such as *Safety valve closes*, and see where it is, the suggested fix and the steps. It does not use the model.
- **Results** – model comparison, our model vs a simple alarm (known and new wells), alarm-level trade-off, confusion matrix, important clues.
- **Alarm settings** – sliders for the alarm level and the minutes in a row; shows problems caught, early warnings,
  warning time and false alarms per day on the new wells, compared with the project setting and the classic rule.
- **About the data** – the dataset, the steps and the data cleaning.

## How to run

- **App:** double-click **Well PdM Dashboard**. Close the window to stop it.
- **Notebook:** open a terminal in this folder and run the command below, then open `PdM_Notebook.ipynb` and run the cells
  from top to bottom (`Shift + Enter`).

```bash
.venv\Scripts\python -m notebook
```

The notebook saves the model the app uses, so re-running it updates the app.

### Moving to another PC

1. Copy the folder **without** `.venv`, `__pycache__`, `launcher.log` and the old `.lnk` shortcut.
2. On the new PC, install **Python 3.14** from python.org and tick "Add python.exe to PATH".
3. Double-click **`setup.bat`**. It installs everything (internet needed, a few minutes) and puts the app shortcut on the Desktop.

## The 7 steps (in the notebook)

1. **Look at the data** – 1,119 real recordings, one reading per second, sorted by problem type.
2. **See a problem** – plot a recording where a hydrate forms.
3. **Clean and make clues** – remove broken sensor readings, then every minute: drift (vs the well's own last hour), shaking and change of 4 sensors over the last 5 minutes (12 clues).
4. **Split** – by well: 31 wells to learn from, 9 new wells hidden as the final test.
5. **Train** – Logistic Regression and Random Forest, compared with a classic rule-based alarm.
6. **Test** – accuracy, precision, recall, F1, confusion matrix, important clues, early warning, warning time in minutes, false alarms per day, known wells vs new wells, alarm-level trade-off.
7. **Save** – the best model, for the app.

## Data

Petrobras **3W dataset** (real instances only), CC BY 4.0 – https://github.com/petrobras/3W.
Vargas, R.E.V., et al. *A realistic and public dataset with rare undesirable real events in oil wells.*
Journal of Petroleum Science and Engineering 181 (2019).

Banner photo (`assets/platform_p51.jpg`): P-51 platform, Brazil – Divulgação Petrobras / Agência Brasil,
CC BY 3.0 BR, via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Oil_platform_P-51_(Brazil).jpg).
