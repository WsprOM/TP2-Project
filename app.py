"""Dashboard for the predictive maintenance project.

It replays the hidden TEST recordings (never seen in training) minute by minute
and shows the readings, the model's failure risk and the alarms.
Run:  streamlit run app.py   (or double-click the desktop shortcut)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Well Predictive Maintenance", page_icon=str(ROOT / "app.ico"), layout="wide")

SENSORS = {"P-PDG": ("Pressure deep in the well", "bar"), "P-TPT": ("Pressure at the top of the well", "bar"),
           "T-TPT": ("Temperature at the top of the well", "°C"), "P-MON-CKP": ("Pressure at the choke valve", "bar")}
PROBLEMS = {0: "Normal operation", 1: "Abrupt increase of water (BSW)", 2: "Safety valve closed by itself (DHSV)",
            3: "Severe slugging", 4: "Flow instability", 5: "Rapid productivity loss",
            6: "Quick restriction in choke valve", 7: "Scaling in choke valve",
            8: "Hydrate in production line", 9: "Hydrate in service line"}
# The same problems in everyday words (the technical name is shown next to it)
SIMPLE = {0: "Normal day, no problem", 1: "Sudden rise in water", 2: "Safety valve closes",
          3: "Bursts of gas and liquid", 4: "Unsteady flow", 5: "Fast drop in production",
          6: "Choke valve narrows", 7: "Mineral build-up in valve",
          8: "Ice-like plug, main pipe", 9: "Ice-like plug, service pipe"}
ALARM_RISK = 0.5      # alarm when risk is above 50% ...
ALARM_MINUTES = 20    # ... for 20 minutes in a row
# Recordings that show the idea best: they are listed first for their problem
GOOD_DEMOS = {"known": ["2/WELL-00011_20140515083000.parquet", "7/WELL-00001_20170226130146.parquet", "8/WELL-00027_20230918170106.parquet"],
              "new": ["2/WELL-00003_20170728130240.parquet", "9/WELL-00016_20150418132043.parquet"]}
FONT = "Inter, Segoe UI, sans-serif"
PLAYBOOK = json.loads((ROOT / "playbook.json").read_text(encoding="utf-8"))     # where each problem is, and how to fix it
FIELDS = json.loads((ROOT / "fields.json").read_text(encoding="utf-8"))         # example field numbers, not from the dataset


def well_number(name):
    return int(name.split("/")[1][5:10])


def field_of(well):
    return next((f for f, wells in FIELDS.items() if f != "_note" and well in wells), "Not set")

# ------------------------------------------------------------ look and feel
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"], .stMarkdown, button, input, select, textarea { font-family: Inter, "Segoe UI", sans-serif !important; }
/* keep the header (it holds the "open sidebar" arrow) but make it invisible, and hide only the menu items */
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stMainMenu"], [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"],
[data-testid="stDecoration"], footer { display: none !important; }
[data-testid="stExpandSidebarButton"] { background: #141d27; border: 1px solid rgba(255,255,255,.1); border-radius: 10px; }
[data-testid="stExpandSidebarButton"]:hover { background: #1d2a37; }
.block-container { padding-top: 1.4rem !important; padding-bottom: 1rem !important; max-width: 1500px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f1720 0%, #0b1016 100%); border-right: 1px solid rgba(255,255,255,.06); }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] { padding-top: 1.6rem; }
.brand { display: flex; align-items: center; gap: 12px; margin-bottom: 4px; }
.brand .logo { width: 42px; height: 42px; border-radius: 12px; display: grid; place-items: center; font-size: 22px;
  background: linear-gradient(135deg, #f5a524, #f97316); box-shadow: 0 6px 18px rgba(245,165,36,.3); }
.brand b { font-size: 18px; font-weight: 800; letter-spacing: -.02em; display: block; }
.brand small { color: #8a99ab; font-size: 12px; }
div[role="radiogroup"] label { padding: 8px 12px; border-radius: 10px; transition: background .2s; width: 100%; }
div[role="radiogroup"] label:hover { background: rgba(255,255,255,.04); }
div[role="radiogroup"] label:has(input:checked) { background: rgba(245,165,36,.12); }
.fade { animation: rise .6s ease both; }
@keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
.h1 { font-size: 34px; font-weight: 800; letter-spacing: -.02em; margin: 0; }
.lead { color: #aab6c4; font-size: 14.5px; margin: 8px 0 0; max-width: 520px; line-height: 1.55; }
.hero .h1 { font-size: 38px !important; font-weight: 800; letter-spacing: -.025em; color: #fff; line-height: 1.15; }
.hero .lead { font-size: 15px; color: #c3cdd8; }
table.cmp, table.cmp th, table.cmp td, table.cmp tr { border: none !important; background: transparent; }
table.cmp td { border-top: 1px solid rgba(255,255,255,.06) !important; }
table.cmp tr.best td { background: rgba(245,165,36,.06) !important; }
.hero { position: relative; border-radius: 20px; padding: 40px 36px 46px; margin-bottom: 18px; background-size: cover;
  border: 1px solid rgba(255,255,255,.08); box-shadow: 0 18px 40px rgba(0,0,0,.35); overflow: hidden;
  animation: heroin 1s cubic-bezier(.2,.8,.2,1) both; }
@keyframes heroin { from { opacity: 0; background-size: 112%; } to { opacity: 1; background-size: 100%; } }
.hero .tag { display: inline-block; font-size: 11.5px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
  color: #f5a524; background: rgba(245,165,36,.12); border: 1px solid rgba(245,165,36,.35); padding: 5px 12px; border-radius: 99px; margin-bottom: 14px; }
.hero .credit { position: absolute; right: 14px; bottom: 10px; font-size: 10.5px; color: rgba(255,255,255,.6); }
.hero .credit a { color: rgba(255,255,255,.75); }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 18px; }
.cards.five { grid-template-columns: repeat(5, minmax(0, 1fr)); }
.cards.five .val { font-size: 32px; }
@media (max-width: 1100px) { .cards.five { grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); } }
.card { background: linear-gradient(180deg, #151f2a, #111922); border: 1px solid rgba(255,255,255,.07); border-radius: 16px;
  padding: 18px 20px; box-shadow: 0 10px 30px rgba(0,0,0,.25); animation: rise .6s ease both; }
.card .lbl { color: #8a99ab; font-size: 12px; font-weight: 500; text-transform: uppercase; letter-spacing: .06em; }
.card .val { font-size: 36px; font-weight: 800; letter-spacing: -.03em; margin-top: 6px; }
.card .sub { color: #8a99ab; font-size: 12.5px; margin-top: 2px; }
.bar { height: 6px; border-radius: 9px; background: #1d2834; margin-top: 12px; overflow: hidden; }
.bar i { display: block; height: 100%; border-radius: 9px; animation: grow 1.2s cubic-bezier(.2,.8,.2,1) both; }
@keyframes grow { from { width: 0 !important; } }
.sec { font-size: 17px; font-weight: 700; margin: 8px 0 12px; }
table.cmp { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 14px; }
table.cmp th { text-align: left; color: #8a99ab; font-weight: 500; font-size: 12px; text-transform: uppercase; letter-spacing: .05em; padding: 10px 14px; }
table.cmp td { padding: 14px; border-top: 1px solid rgba(255,255,255,.06); }
table.cmp tr.best td { background: rgba(245,165,36,.06); }
.pill { display: inline-block; padding: 3px 10px; border-radius: 99px; font-size: 11.5px; font-weight: 600; background: rgba(245,165,36,.15); color: #f5a524; margin-left: 8px; }
.cell { display: flex; align-items: center; gap: 10px; }
.cell .track { flex: 1; height: 6px; background: #1d2834; border-radius: 9px; overflow: hidden; min-width: 60px; }
.cell .track i { display: block; height: 100%; border-radius: 9px; animation: grow 1.2s cubic-bezier(.2,.8,.2,1) both; }
.steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 14px; }
.step .num { width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center; font-weight: 800;
  background: rgba(56,189,248,.12); color: #38bdf8; margin-bottom: 12px; }
.step b { font-size: 15px; } .step p { color: #8a99ab; font-size: 13px; margin: 6px 0 0; line-height: 1.5; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def photo_b64():
    import base64
    return base64.b64encode((ROOT / "assets" / "platform_p51.jpg").read_bytes()).decode()


def hero(title, lead, position="right 0 top 62%"):
    """Banner with the Petrobras P-51 photo behind the page title."""
    st.markdown(f"""<div class="hero" style="background-image: linear-gradient(90deg, rgba(11,16,22,.97) 0%,
rgba(11,16,22,.9) 40%, rgba(11,16,22,.35) 68%, rgba(11,16,22,.05) 100%), url(data:image/jpeg;base64,{photo_b64()});
background-position: {position};">
<div class="tag">Real data from Petrobras</div><div class="h1">{title}</div><div class="lead">{lead}</div>
<div class="credit">Photo: P-51 platform, Brazil · Divulgação Petrobras / ABr ·
<a href="https://commons.wikimedia.org/wiki/File:Oil_platform_P-51_(Brazil).jpg">CC BY 3.0 BR</a></div></div>""",
                unsafe_allow_html=True)


def plot_style(fig, height, title=None):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=44 if title else 10, b=10),
                      title=dict(text=title, font=dict(size=15, family=FONT, color="#e8edf3")) if title else None,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
                      font=dict(family=FONT, color="#8a99ab", size=12))
    fig.update_xaxes(gridcolor="rgba(255,255,255,.05)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,.05)", zeroline=False)
    return fig


# ------------------------------------------------------------ load model + data
@st.cache_resource
def load_model(group="new"):
    """"new": tested on wells it has never seen. "known": tested on new recordings from wells it has learned from."""
    return joblib.load(ROOT / "models" / ("model.joblib" if group == "new" else "known_wells.joblib"))


@st.cache_data
def load_test(group="new"):
    test = pd.read_parquet(ROOT / "models" / ("test_recordings.parquet" if group == "new" else "known_recordings.parquet"))
    saved = load_model(group)
    test["risk"] = saved["model"].predict_proba(test[saved["clues"]].fillna(saved["typical"]))[:, 1]
    # Classic alarm without machine learning (limits tuned in the notebook): a big change in 5 minutes
    b = json.loads((ROOT / "models" / "results.json").read_text())["baseline"]
    pressure_change = test[["P-PDG change", "P-TPT change", "P-MON-CKP change"]].abs().max(axis=1)
    test["rule"] = ((pressure_change > b["pressure_limit_bar"]) |
                    (test["T-TPT change"].abs() > b["temperature_limit_c"])).astype(int)
    return test


def persist(flags, minutes):
    """Alarm = flag on for `minutes` minutes in a row."""
    return pd.Series(flags).astype(int).rolling(minutes).sum().to_numpy() == minutes


@st.cache_data
def recording(name, group):
    """One recording, minute by minute, with the alarm worked out."""
    r = load_test(group).query("recording == @name").sort_values("time").reset_index(drop=True)
    r["alarm"] = persist(r["risk"] > ALARM_RISK, ALARM_MINUTES)
    r["rule_alarm"] = persist(r["rule"], ALARM_MINUTES)
    return r


def guesses(r, group):
    """Chance of each problem type (1 to 9) every minute, averaged over the last 20 minutes like in the notebook."""
    saved = load_model(group)
    chance = saved["diagnosis"].predict_proba(r[saved["clues"]].fillna(saved["typical"]))
    chance = pd.DataFrame(chance, columns=saved["diagnosis"].classes_).reindex(columns=range(1, 10), fill_value=0)
    return chance.rolling(ALARM_MINUTES, min_periods=1).mean().round(3).to_numpy().tolist()


@st.cache_data
def live_html(name, title, group, book, field):
    """Fill the animated live view (ui/live.html) with this recording's data."""
    r = recording(name, group)
    d = results["diagnosis"]["new_wells" if group == "new" else "known_wells"]
    trust = (f"This well is new to the model, so check every guess: the first one was right in only {d['first']:.0%} of our tests."
             if group == "new" else f"On wells it knows, the first guess was right in {d['first']:.0%} of our tests ({d['first_per_type']:.0%} if every problem type counts the same).")
    clean = lambda s: [None if pd.isna(v) else round(float(v), 4) for v in s]
    data = {
        "subtitle": title,
        "times": r["time"].dt.strftime("%Y-%m-%dT%H:%M:%S").tolist(),
        "risk": clean(r["risk"]), "alarm": r["alarm"].astype(bool).tolist(),
        "rule": r["rule_alarm"].astype(bool).tolist(), "well": f"Well {well_number(name)}", "field": field,
        "stage": r["stage"].astype(int).tolist(), "threshold": ALARM_RISK, "start": min(10, len(r) - 1),
        "guess": guesses(r, group), "names": SIMPLE, "book": book, "trust": trust, "wait": ALARM_MINUTES,
        "sensors": [{"name": n, "unit": u, "values": clean(r[f"{s} avg"])} for s, (n, u) in SENSORS.items()],
    }
    return (ROOT / "ui" / "live.html").read_text(encoding="utf-8").replace("__DATA__", json.dumps(data))


results = json.loads((ROOT / "models" / "results.json").read_text())


@st.cache_data
def recording_list(group):
    info = load_test(group).groupby("recording").agg(kind=("problem_type", "first"), start=("time", "min"), minutes=("time", "size"))
    info = info[info.minutes >= 60].sort_values(["kind", "start"])
    info["label"] = [f"Well {well_number(n)} · {r.start:%d %b %Y, %H:%M}" for n, r in info.iterrows()]
    return info


# ------------------------------------------------------------ sidebar
LOGO = """<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#1a1205" stroke-width="2.2"
stroke-linecap="round" stroke-linejoin="round"><path d="M12 2.5C9 7 6.5 10 6.5 14a5.5 5.5 0 0 0 11 0c0-4-2.5-7-5.5-11.5z"/>
<path d="M8.5 14.5h1.6l1.1-2.2 1.6 4 1.1-1.8h1.6"/></svg>"""
st.sidebar.markdown(f"""<div class="brand"><div class="logo">{LOGO}</div>
<div><b>Well PdM</b><small>Spots well problems early</small></div></div>""", unsafe_allow_html=True)
st.sidebar.caption("Uses real data from offshore oil wells")
st.sidebar.write("")
page = st.sidebar.radio("Page", [":material/monitoring: Live monitoring", ":material/build: Fix guide", ":material/analytics: Results",
                                 ":material/tune: Alarm settings", ":material/database: About the data"],
                        label_visibility="collapsed")


# ------------------------------------------------------------ page 1: live monitoring
def live():
    group = st.radio("Which wells?", ["known", "new"], horizontal=True, key="group",
                     format_func=lambda g: {"known": "Wells the model knows", "new": "Brand new wells (harder)"}[g],
                     help="The recordings are always hidden from the model. The choice is whether it has learned from the same well before.")
    info = recording_list(group)
    left, right = st.columns(2)
    kinds = sorted(info.kind.unique(), key=lambda k: (k == 0, k))          # problems first, normal days last
    kind = left.selectbox("1. What happens in the recording?", kinds, index=kinds.index(2), key=f"kind_{group}",
                          format_func=lambda k: SIMPLE[k], help="Every recording is real and was hidden from the model.")
    names = sorted(info.index[info.kind == kind], key=lambda n: n not in GOOD_DEMOS[group])      # best demo first
    choice = right.selectbox("2. Which recording?", names, key=f"recording_{group}_{kind}",
                             format_func=lambda n: info.label[n] + (" (good demo)" if n in GOOD_DEMOS[group] else ""))
    if kind:
        left.caption(f"Technical name: {PROBLEMS[kind]}")
    right.caption("Press **Play** below, or **Skip to problem** to jump close to the event.")
    components.html(live_html(choice, f"{SIMPLE[kind]} · {info.label[choice]}", group, PLAYBOOK, field_of(well_number(choice))), height=2000)


# ------------------------------------------------------------ page 2: look up the fix for a known problem
def fix_guide():
    hero("Fix guide", "Already know what went wrong? Pick the problem to see where it is and what to do first.", "right 0 top 50%")
    kind = st.selectbox("What is the problem?", range(1, 10), index=1, key="fix_kind", format_func=lambda k: SIMPLE[k])
    st.caption(f"Technical name: {PROBLEMS[kind]}")
    b = PLAYBOOK[str(kind)]
    steps = "".join(f'<li style="margin-bottom:8px">{s}</li>' for s in b["steps"])
    st.markdown(f"""<div class="card" style="border-color:rgba(34,197,94,.45);margin-bottom:14px"><div class="lbl">Suggested fix</div>
<div style="font-size:21px;font-weight:700;line-height:1.4;margin-top:6px">{b['fix']}</div></div>
<div class="cards"><div class="card"><div class="lbl">Zone</div><div style="font-size:18px;font-weight:700;margin-top:6px">{b['zone']}</div></div>
<div class="card"><div class="lbl">Part to check</div><div style="font-size:18px;font-weight:700;margin-top:6px">{b['part']}</div></div></div>
<div class="card" style="margin-bottom:14px"><div class="sec">Step by step</div><ol style="margin:0;padding-left:22px;line-height:1.55">{steps}</ol></div>""",
                unsafe_allow_html=True)
    st.warning(f"**Be careful:** {b['care']}", icon=":material/warning:")
    st.caption("This page is a checklist we wrote from general industry practice. It does not use the model. "
               "The operator and the site procedure always decide.")


# ------------------------------------------------------------ page 3: results
def results_page():
    d, e = results["data"], results["early_warning"]
    best = next(x for x in results["results"] if x["Model"] == results["best_model"])
    hero("Results", f"How well does it work? We tested the model on {d['test_wells']} wells it had never seen before "
                    f"({d['test_recordings']} recordings).", "right 0 top 72%")
    st.markdown(f"""<div class="cards five">
 <div class="card"><div class="lbl">Problems caught</div><div class="val" style="color:#22c55e">{best['Recall']:.0%}</div>
   <div class="sub">of all the minutes with a problem (recall)</div><div class="bar"><i style="width:{best['Recall']:.0%};background:#22c55e"></i></div></div>
 <div class="card" style="animation-delay:.08s"><div class="lbl">Correct warnings</div><div class="val" style="color:#38bdf8">{best['Precision']:.0%}</div>
   <div class="sub">of the minutes it called a problem really were one (precision)</div><div class="bar"><i style="width:{best['Precision']:.0%};background:#38bdf8"></i></div></div>
 <div class="card" style="animation-delay:.16s"><div class="lbl">Overall score</div><div class="val" style="color:#a78bfa">{best['F1']:.0%}</div>
   <div class="sub">the first two numbers combined (F1)</div><div class="bar"><i style="width:{best['F1']:.0%};background:#a78bfa"></i></div></div>
 <div class="card" style="animation-delay:.24s"><div class="lbl">Warned early</div><div class="val" style="color:#f5a524">{e['while_developing']:.0%}</div>
   <div class="sub">{e['caught']} of {e['recordings']} problems, typically <b>{e['median_warning_minutes']:.0f} minutes</b> ahead</div>
   <div class="bar"><i style="width:{e['while_developing']:.0%};background:#f5a524"></i></div></div>
 <div class="card" style="animation-delay:.32s"><div class="lbl">False alarms</div><div class="val" style="color:#ef4444">{results['false_alarms_per_day']:.1f}<span style="font-size:16px;color:#8a99ab"> / day</span></div>
   <div class="sub">The alarm is on {results['fair']['new_wells']['normal_time_on']:.0%} of the time when the well is fine. This is the weak spot.</div></div>
</div>""", unsafe_allow_html=True)

    colors = {"Accuracy": "#8a99ab", "Precision": "#38bdf8", "Recall": "#22c55e", "F1": "#a78bfa"}
    plain = {"Accuracy": "Right overall", "Precision": "Correct warnings", "Recall": "Problems caught", "F1": "Overall score"}
    rows = ""
    for m in results["results"]:
        is_best = m["Model"] == results["best_model"]
        cells = "".join(f'<td><div class="cell"><span style="width:44px">{m[k]:.0%}</span><div class="track">'
                        f'<i style="width:{m[k]:.0%};background:{c}"></i></div></div></td>' for k, c in colors.items())
        rows += f'<tr class="{"best" if is_best else ""}"><td><b>{m["Model"].replace("Rule-based alarm (no ML)", "Simple alarm (no machine learning)")}</b>{"<span class=pill>OUR PICK</span>" if is_best else ""}</td>{cells}</tr>'
    st.markdown(f"""<div class="card" style="animation-delay:.3s"><div class="sec">Which model did best on the new wells?</div>
<table class="cmp"><tr><th>Model</th>{''.join(f'<th>{plain[k]}<br><small>{k}</small></th>' for k in colors)}</tr>{rows}</table></div>""",
                unsafe_allow_html=True)
    st.write("")

    # Machine learning vs a simple alarm, on wells the model knows and on new wells
    b, fair = results["baseline"], results["fair"]
    def row(name, v, cls=""):
        on = f"{v['normal_time_on']:.0%}" if v["normal_time_on"] >= 0.005 else "under 1%"
        return (f'<tr class="{cls}"><td><b>{name}</b></td><td>{v["early"]} of {v["early_of"]}</td>'
                f'<td>{v["false_per_day"]:.1f}</td><td>{on}</td></tr>')
    def group(title):
        return f'<tr><td colspan="4" style="color:#f5a524;font-weight:600">{title}</td></tr>'
    st.markdown(f"""<div class="card" style="animation-delay:.35s"><div class="sec">Is machine learning worth it?</div>
<table class="cmp"><tr><th>Alarm</th><th>Warned early</th><th>False alarms per day</th><th>Alarm on while the well is fine</th></tr>
{group("On wells it already knows (an easier test)")}
{row("Our model", fair["known_wells"], "best")}
{row("Simple alarm", fair["known_wells_rule"])}
{group("On wells it has never seen")}
{row("Our model", fair["new_wells"], "best")}
{row("Simple alarm", fair["new_wells_rule"])}
</table></div>""", unsafe_allow_html=True)
    st.write("")
    st.info("**Our conclusion:** yes, on wells the model has already learned from. There it catches more problems early and gives fewer "
            "false alarms than the simple alarm. On brand new wells it is not clearly better yet: its alarm is on too often, "
            "so some of its early warnings may just be luck. Every well is different, so a real platform should first train "
            "the model on its own wells.", icon=":material/lightbulb:")
    st.caption(f"The simple alarm uses no machine learning. It goes off when pressure moves more than {b['pressure_limit_bar']:g} bar, "
               f"or temperature more than {b['temperature_limit_c']:g} °C, within 5 minutes, and this lasts 20 minutes.")
    st.write("")

    # Second model: does it name the right problem?
    g = results["diagnosis"]
    def named(name, v):
        return (f'<tr><td><b>{name}</b></td><td>{v["first"]:.0%}</td><td>{v["top3"]:.0%}</td>'
                f'<td>{v["first_per_type"]:.0%}</td><td>{v["with_alarm"]} of {v["recordings"]}</td></tr>')
    st.markdown(f"""<div class="card"><div class="sec">Does it name the right problem?</div>
<table class="cmp"><tr><th>Tested on</th><th>First guess right</th><th>Right answer in its top 3</th><th>First guess right, every problem type counted equally</th><th>Problem recordings with an alarm</th></tr>
{named("Wells it already knows", g["known_wells"])}{named("Wells it has never seen", g["new_wells"])}</table></div>""", unsafe_allow_html=True)
    st.caption("When the alarm goes off, a second model names the likely problem. That also tells us which part of the well to check. "
               "Most recordings are one problem type (unsteady flow), so the fourth column is the stricter score.")
    st.write("")

    # Alarm level trade-off: lower level = more problems caught, but more false alarms
    t = pd.DataFrame(results["tradeoff"])
    fig = go.Figure()
    fig.add_bar(x=t["Alarm level"], y=t["False alarms / day"], name="False alarms per day", yaxis="y2",
                marker=dict(color=["rgba(239,68,68,.85)" if lv == "50%" else "rgba(239,68,68,.35)" for lv in t["Alarm level"]]),
                hovertemplate="%{y:.1f} false alarms per day<extra></extra>")
    for col, label, color in [("Recall", "Problems caught", "#22c55e"), ("Precision", "Correct warnings", "#38bdf8"),
                              ("Early warning", "Warned early", "#f5a524")]:
        fig.add_scatter(x=t["Alarm level"], y=t[col], name=label, mode="lines+markers",
                        line=dict(color=color, width=3, shape="spline"), marker=dict(size=9),
                        hovertemplate=f"{label}: %{{y:.0%}}<extra></extra>")
    plot_style(fig, 420, "How sensitive should the alarm be? We use 50%")
    fig.update_layout(showlegend=True, margin=dict(t=90),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color="#c3cdd8")),
                      yaxis=dict(range=[0, 1], tickformat=".0%", title="share"),
                      yaxis2=dict(overlaying="y", side="right", title="false alarms per day", showgrid=False,
                                  tickformat=".0f", range=[0, max(t["False alarms / day"]) * 1.6]),
                      hovermode="x unified", bargap=0.55)
    fig.update_xaxes(type="category", title="the alarm goes off when the risk stays above…")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption("A lower level catches more problems. A higher level gives fewer false alarms, but misses more. "
               "We use 50%, the middle.")

    left, right = st.columns(2)
    c = results["confusion"]
    cm = [[c["correct_normal"], c["false_alarms"]], [c["missed"], c["caught"]]]
    words = [["Correct", "Wrong warning"], ["Missed", "Caught"]]
    fig = go.Figure(go.Heatmap(z=[[1, 0.25], [0.35, 0.9]], x=["Model said: all good", "Model said: problem"],
                               y=["It was fine", "It was a problem"], showscale=False,
                               colorscale=[[0, "#3b1d24"], [0.5, "#1e3a5f"], [1, "#0e4f6e"]],
                               text=[[f"<b>{cm[i][j]:,}</b><br>{words[i][j]}" for j in range(2)] for i in range(2)],
                               texttemplate="%{text}", textfont=dict(size=15, family=FONT, color="#e8edf3"),
                               hoverinfo="skip", xgap=6, ygap=6))
    fig.update_yaxes(autorange="reversed")
    with left:
        st.plotly_chart(plot_style(fig, 380, "Right and wrong answers, in minutes (confusion matrix)"), width="stretch",
                        config={"displayModeBar": False})
    imp = pd.Series(results["importance"]).sort_values()
    sensor = {"P-PDG": "Deep pressure", "P-TPT": "Top pressure", "T-TPT": "Top temperature", "P-MON-CKP": "Valve pressure"}
    imp.index = [f"{sensor[c.rsplit(' ', 1)[0]]}: {c.rsplit(' ', 1)[1]}" for c in imp.index]
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h",
                           marker=dict(color=imp.values, colorscale=[[0, "#1e3a5f"], [1, "#38bdf8"]]),
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    with right:
        st.plotly_chart(plot_style(fig, 380, "What the model looks at most"), width="stretch",
                        config={"displayModeBar": False})


# ------------------------------------------------------------ page 4: alarm settings playground
@st.cache_data
def recordings_arrays():
    """Every test recording as plain arrays, for fast what-if calculations."""
    out = []
    for _, g in load_test().sort_values("time").groupby("recording"):
        out.append((int(g["problem_type"].iloc[0]), g["stage"].to_numpy(), g["risk"].to_numpy(),
                    g["rule"].to_numpy(), g["time"].to_numpy()))
    return out


@st.cache_data
def alarm_stats(level, minutes, use_rule=False):
    """Early warning, warning minutes and false alarms per day for one alarm setting (same as the notebook)."""
    early, warn, false_alarms, hours, minutes_on = [], [], 0, 0.0, 0
    for kind, stage, risk, rule, time in recordings_arrays():
        a = persist(rule if use_rule else risk > level, minutes)
        if kind == 0:
            hours += len(a) / 60
            minutes_on += int(a.sum())
            false_alarms += int(a[0] + (a[1:] & ~a[:-1]).sum())
        elif stage[0] == 0:
            warned = a & (stage == 1)
            early.append(warned.any())
            if warned.any() and (stage == 2).any():
                warn.append((time[stage == 2][0] - time[warned][0]) / np.timedelta64(1, "m"))
    t = load_test()
    pred, truth = t["risk"] > level, t["stage"] > 0
    caught = (pred & truth).sum()
    return {"recall": caught / truth.sum(), "precision": caught / max(pred.sum(), 1),
            "early": float(np.mean(early)), "early_n": int(np.sum(early)), "early_of": len(early),
            "warning": float(np.median(warn)) if warn else float("nan"), "false_per_day": 24 * false_alarms / hours,
            "normal_on": minutes_on / (60 * hours)}


def reset_settings():
    st.session_state.level, st.session_state.minutes = int(ALARM_RISK * 100), ALARM_MINUTES


def settings_page():
    hero("Alarm settings", "Move the two sliders and see what changes. A sensitive alarm catches more problems. "
         "A patient one gives fewer false alarms.", "right 0 top 40%")
    st.session_state.setdefault("level", int(ALARM_RISK * 100))
    st.session_state.setdefault("minutes", ALARM_MINUTES)
    c1, c2, c3 = st.columns([5, 5, 2], vertical_alignment="bottom")
    level = c1.slider("Sound the alarm when the risk is above", 20, 80, step=5, format="%d%%", key="level",
                      help="Lower catches more problems, but is wrong more often.")
    minutes = c2.slider("and stays there for this many minutes", 1, 40, key="minutes",
                        help="Waiting longer ignores short jumps, so there are fewer false alarms. But the alarm comes later.")
    c3.button("Reset", help="Back to our setting: 50% for 20 minutes", on_click=reset_settings, width="stretch", icon=":material/restart_alt:")

    now, ref = alarm_stats(level / 100, minutes), alarm_stats(ALARM_RISK, ALARM_MINUTES)
    rule = alarm_stats(ALARM_RISK, minutes, use_rule=True)

    def delta(key, fmt, better_high=True):
        d = now[key] - ref[key]
        if np.isnan(d) or abs(d) < 1e-9:
            return '<div class="sub">same as our setting</div>'
        good = (d > 0) == better_high
        return (f'<div class="sub" style="color:{"#22c55e" if good else "#ef4444"}">{"▲" if d > 0 else "▼"} '
                f'{fmt(abs(d))} compared with our setting</div>')

    pct = lambda v: f"{v:.0%}"
    warn = "–" if np.isnan(now["warning"]) else f"{now['warning']:.0f}<span style='font-size:16px;color:#8a99ab'> min</span>"
    st.markdown(f"""<div class="cards">
 <div class="card"><div class="lbl">Problems caught</div><div class="val" style="color:#22c55e">{now['recall']:.0%}</div>
   {delta("recall", pct)}<div class="bar"><i style="width:{now['recall']:.0%};background:#22c55e"></i></div></div>
 <div class="card" style="animation-delay:.08s"><div class="lbl">Warned early</div><div class="val" style="color:#f5a524">{now['early']:.0%}</div>
   {delta("early", pct)}<div class="bar"><i style="width:{now['early']:.0%};background:#f5a524"></i></div></div>
 <div class="card" style="animation-delay:.16s"><div class="lbl">Typical time ahead</div><div class="val" style="color:#38bdf8">{warn}</div>
   {delta("warning", lambda v: f"{v:.0f} min")}</div>
 <div class="card" style="animation-delay:.24s"><div class="lbl">False alarms per day</div><div class="val" style="color:#ef4444">{now['false_per_day']:.1f}</div>
   {delta("false_per_day", lambda v: f"{v:.1f}", better_high=False)}</div>
</div>""", unsafe_allow_html=True)

    warn_txt = "" if np.isnan(now["warning"]) else f", typically **{now['warning']:.0f} minutes** ahead"
    st.info(f"**With these settings:** the model warns early for **{now['early_n']} of {now['early_of']}** "
            f"problems{warn_txt}. It also gives about **{now['false_per_day']:.1f} false alarms per day**, "
            f"and is on {now['normal_on']:.0%} of the time when the well is fine.\n\n"
            f"A simple alarm without machine learning would warn early for {rule['early_n']} of {rule['early_of']}, "
            f"with {rule['false_per_day']:.1f} false alarms per day, and would be on {rule['normal_on']:.0%} of the time when the well is fine.", icon=":material/lightbulb:")

    # How the waiting time changes things, at the chosen alarm level
    options = sorted({1, 5, 10, 15, 20, 25, 30, 40, minutes})
    sweep = pd.DataFrame([{"minutes": m, **alarm_stats(level / 100, m)} for m in options])
    fig = go.Figure()
    fig.add_bar(x=sweep["minutes"].astype(str), y=sweep["false_per_day"], name="False alarms per day", yaxis="y2",
                marker=dict(color=["rgba(239,68,68,.9)" if m == minutes else "rgba(239,68,68,.35)" for m in options]),
                hovertemplate="%{y:.1f} false alarms per day<extra></extra>")
    fig.add_scatter(x=sweep["minutes"].astype(str), y=sweep["early"], name="Warned early", mode="lines+markers",
                    line=dict(color="#f5a524", width=3, shape="spline"), marker=dict(size=9),
                    hovertemplate="Warned early: %{y:.0%}<extra></extra>")
    plot_style(fig, 400, "What if the alarm waits longer?")
    fig.update_layout(showlegend=True, margin=dict(t=90), hovermode="x unified", bargap=0.5,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color="#c3cdd8")),
                      yaxis=dict(range=[0, 1], tickformat=".0%", title="warned early"),
                      yaxis2=dict(overlaying="y", side="right", title="false alarms per day", showgrid=False,
                                  tickformat=".0f", range=[0, max(sweep["false_per_day"].max(), 1) * 1.3]))
    fig.update_xaxes(type="category", title="minutes the alarm waits")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption("Our setting is 50% for 20 minutes. To be honest: we picked the 20 minutes after seeing the first results "
               "on these same wells, so real-life numbers may be a little worse.")


# ------------------------------------------------------------ page 5: about the data
def about():
    d = results["data"]
    hero("About the data", 'Everything here is real. Petrobras, an oil company in Brazil, shared recordings from its sea wells in the free '
         '<a href="https://github.com/petrobras/3W" style="color:#38bdf8">3W dataset on GitHub</a>.')
    st.markdown(f"""<div class="cards">
 <div class="card"><div class="lbl">Real recordings</div><div class="val">{d['recordings']:,}</div><div class="sub">from {d['wells']} different wells</div></div>
 <div class="card" style="animation-delay:.08s"><div class="lbl">Minutes of data</div><div class="val">{d['minutes']:,}</div><div class="sub">used to teach and test the model</div></div>
 <div class="card" style="animation-delay:.16s"><div class="lbl">Sensors</div><div class="val">4</div><div class="sub">3 for pressure, 1 for temperature</div></div>
 <div class="card" style="animation-delay:.24s"><div class="lbl">Clues per minute</div><div class="val">12</div><div class="sub">3 clues from each sensor</div></div>
</div>
<div class="sec">How we built it</div>
<div class="steps">
 <div class="card step"><div class="num">1</div><b>Get the data</b><p>Real sensor readings, one every second. Experts already marked when each problem happened.</p></div>
 <div class="card step" style="animation-delay:.06s"><div class="num">2</div><b>Clean it and find clues</b><p>Throw out readings from broken sensors. Then, every minute, ask: is it away from its usual level (drift)? Is it shaking? Did it just change?</p></div>
 <div class="card step" style="animation-delay:.12s"><div class="num">3</div><b>Keep some wells hidden</b><p>The model learns from 31 wells. The other 9 are kept secret for the final exam.</p></div>
 <div class="card step" style="animation-delay:.18s"><div class="num">4</div><b>Teach the model</b><p>We show it many examples of good and bad moments. We tried two models, and Random Forest did best. A second one learns to name the problem.</p></div>
 <div class="card step" style="animation-delay:.24s"><div class="num">5</div><b>Sound the alarm</b><p>Every minute it gives a risk score. If the risk stays above 50% for 20 minutes, the alarm goes off.</p></div>
</div>""", unsafe_allow_html=True)
    st.write("")
    cl = results["cleaning"]
    st.markdown('<div class="sec">Cleaning: how many readings we threw out</div><div class="cards">' + "".join(
        f'<div class="card" style="animation-delay:{.06 * i}s"><div class="lbl">{list(SENSORS.values())[i][0]}</div>'
        f'<div class="val" style="font-size:28px">{share:.0%}</div><div class="sub">thrown out ({name.split(" (")[0].lower()})</div>'
        f'<div class="bar"><i style="width:{share:.0%};background:#ef4444"></i></div></div>'
        for i, (name, share) in enumerate(cl.items())) + "</div>", unsafe_allow_html=True)
    st.caption("A reading is thrown out if it is exactly 0, or if the sensor is stuck on the same number for 30 minutes. "
               "The sensor deep in the well is broken in many wells, so most of its readings had to go.")
    counts = pd.Series({SIMPLE[int(k)]: v for k, v in d["problem_counts"].items()}).sort_values()
    fig = go.Figure(go.Bar(x=counts.values, y=counts.index, orientation="h", text=counts.values, textposition="outside",
                           marker=dict(color=["#22c55e" if n == SIMPLE[0] else "#f5a524" for n in counts.index]),
                           hovertemplate="%{y}: %{x} recordings<extra></extra>"))
    fig.update_xaxes(type="log", title="number of recordings (each step on this scale is 10 times more)", dtick=1)
    st.plotly_chart(plot_style(fig, 400, "What is in the recordings? Green is normal, orange is a problem"), width="stretch",
                    config={"displayModeBar": False})


if page.endswith("Live monitoring"):
    live()
elif page.endswith("Fix guide"):
    fix_guide()
elif page.endswith("Results"):
    results_page()
elif page.endswith("Alarm settings"):
    settings_page()
else:
    about()
