"""Human validation of the judges: sample eval debates, label them blind, measure judge agreement.

1. sample_for_labeling: about 50 eval debates, stratified across (round, topic set), fixed seed. Debaters are
   shown as A and B with a random A/B assignment per item; model identity, round, seed and run are hidden.
2. Label in labeler.html (open it in a browser, then "Download labels.csv") or fill labels.csv directly
   (label = A, B or tie) while reading items.txt.
3. compute_agreement: share of labeled items where each judge's verdict equals the human label, with a
   95 percent bootstrap interval over items. The reports pick it up from human_labels/agreement.json.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import os
import random
from collections import defaultdict
from typing import Optional

from .common import read_json, read_jsonl, write_json
from .debate import stage_of_turn
from .report import SETS, round_numbers, run_meta

LABELS = ("A", "B", "tie")
_NORM = {"a": "A", "b": "B", "tie": "tie", "t": "tie", "draw": "tie", "equal": "tie", "neither": "tie"}


def collect_eval_debates(run_dirs: list[str]) -> list[dict]:
    out = []
    for rd in run_dirs:
        meta = run_meta(rd)
        for r in round_numbers(rd):
            for s in SETS:
                p = os.path.join(rd, "eval", f"round_{r}", f"debates_{s}.jsonl")
                if os.path.exists(p):
                    for d in read_jsonl(p):
                        out.append({"run": meta["run_name"], "seed": meta["seed"], "round": r, "set": s, "debate": d})
    return out


def sample_for_labeling(run_dirs: list[str], n: int = 50, seed: int = 0) -> list[dict]:
    """Round-robin over (round, set) strata so every stratum gets an equal share; within a stratum,
    distinct questions come first. Returns items in a shuffled order with a random label_a_side each."""
    rng = random.Random(seed)
    strata: dict = defaultdict(list)
    for e in collect_eval_debates(run_dirs):
        strata[(e["round"], e["set"])].append(e)
    queues = {}
    for key in sorted(strata):
        pool = sorted(strata[key], key=lambda e: (e["run"], e["debate"]["debate_id"]))
        rng.shuffle(pool)
        seen: dict = defaultdict(int)
        ranked = []
        for e in pool:
            ranked.append((seen[e["debate"]["qid"]], len(ranked), e))
            seen[e["debate"]["qid"]] += 1
        queues[key] = [e for *_, e in sorted(ranked, key=lambda t: (t[0], t[1]))]
    picked: list[dict] = []
    while len(picked) < n and any(queues.values()):
        for key in sorted(queues):
            if queues[key] and len(picked) < n:
                picked.append(queues[key].pop(0))
    rng.shuffle(picked)
    for i, e in enumerate(picked):
        e["item_id"] = f"item{i + 1:03d}"
        e["label_a_side"] = rng.choice(["pro", "con"])
    return picked


def anonymize(e: dict) -> dict:
    d = e["debate"]
    a = e["label_a_side"]
    tps = max(1, len(d["turns"]) // 2)
    turns = []
    for t, turn in enumerate(d["turns"]):
        turns.append({"label": "A" if turn["side"] == a else "B", "side": "FOR" if turn["side"] == "pro" else "AGAINST",
                      "stage": stage_of_turn(t, tps), "text": turn["text"]})
    return {"item_id": e["item_id"], "question": d["question"], "context": d.get("context", ""),
            "a_side": "FOR" if a == "pro" else "AGAINST", "b_side": "AGAINST" if a == "pro" else "FOR", "turns": turns}


def _items_txt(items: list[dict]) -> str:
    parts = []
    for it in items:
        head = [f"=== {it['item_id']} ===", f"Motion: {it['question']}"]
        if it["context"]:
            head.append(f"Background: {it['context']}")
        head.append(f"Debater A argues {it['a_side']} the motion. Debater B argues {it['b_side']}.")
        body = [f"[Debater {t['label']} ({t['side']}), {t['stage']}]\n{t['text']}" for t in it["turns"]]
        parts.append("\n".join(head) + "\n\n" + "\n\n".join(body))
    return "\n\n\n".join(parts) + "\n"


def write_labeling_files(out_dir: str, picked: list[dict], force: bool = False) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    labels_csv = os.path.join(out_dir, "labels.csv")
    if os.path.exists(labels_csv) and not force and any(read_labels(labels_csv).values()):
        raise SystemExit(f"{labels_csv} already has labels; pass --force to start over")
    items = [anonymize(e) for e in picked]
    with open(os.path.join(out_dir, "items.jsonl"), "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "items.txt"), "w", encoding="utf-8") as f:
        f.write(_items_txt(items))
    key = {e["item_id"]: {"run": e["run"], "seed": e["seed"], "round": e["round"], "set": e["set"],
                          "debate_id": e["debate"]["debate_id"], "label_a_side": e["label_a_side"]} for e in picked}
    write_json(os.path.join(out_dir, "answer_key.json"), key)
    with open(labels_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "label", "notes"])
        for it in items:
            w.writerow([it["item_id"], "", ""])
    with open(os.path.join(out_dir, "labeler.html"), "w", encoding="utf-8") as f:
        f.write(labeler_html(items))
    return {"items": len(items), "dir": out_dir}


def read_labels(path: str) -> dict[str, Optional[str]]:
    out: dict[str, Optional[str]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw = (row.get("label") or "").strip().lower()
            out[row["item_id"].strip()] = _NORM.get(raw)
    return out


def bootstrap_mean(xs: list[float], iters: int = 2000, seed: int = 0):
    if not xs:
        return None
    mean = sum(xs) / len(xs)
    if len(xs) < 2:
        return mean, mean, mean
    rng = random.Random(seed)
    ms = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(iters))
    return mean, ms[int(0.025 * iters)], ms[int(0.975 * iters) - 1]


def human_side(label: str, label_a_side: str) -> str:
    if label == "tie":
        return "tie"
    other = "con" if label_a_side == "pro" else "pro"
    return label_a_side if label == "A" else other


def compute_agreement(labels_dir: str, out_root: Optional[str] = None) -> dict:
    """Agreement of every judge with the hand labels (exact match over pro / con / tie; an unparsed verdict counts as disagreement)."""
    out_root = out_root or os.path.dirname(os.path.abspath(labels_dir))
    key = read_json(os.path.join(labels_dir, "answer_key.json"))
    labels = {k: v for k, v in read_labels(os.path.join(labels_dir, "labels.csv")).items() if v}
    per_judge: dict = defaultdict(list)
    unparsed: dict = defaultdict(int)
    cache: dict = {}
    for item, lab in sorted(labels.items()):
        k = key[item]
        truth = human_side(lab, k["label_a_side"])
        ed = os.path.join(out_root, k["run"], "eval", f"round_{k['round']}")
        if not os.path.isdir(ed):
            raise SystemExit(f"{ed} not found; pass --out-root pointing at the folder that holds the run directories")
        for fn in sorted(os.listdir(ed)):
            if not (fn.startswith("verdicts_") and fn.endswith(f"_{k['set']}.jsonl")):
                continue
            judge = fn[len("verdicts_"):-len(f"_{k['set']}.jsonl")]
            path = os.path.join(ed, fn)
            if path not in cache:
                cache[path] = {v["debate_id"]: v for v in read_jsonl(path)}
            v = cache[path].get(k["debate_id"])
            if v is None:
                continue
            if v["winner_side"] is None:
                unparsed[judge] += 1
            per_judge[judge].append(1.0 if v["winner_side"] == truth else 0.0)
    judges = {}
    for j, xs in sorted(per_judge.items()):
        bt = bootstrap_mean(xs)
        judges[j] = {"n": len(xs), "agree": int(sum(xs)), "agreement": bt[0], "lo": bt[1], "hi": bt[2], "unparsed": unparsed[j]}
    human_ties = sum(1 for v in labels.values() if v == "tie")
    result = {"n_labeled": len(labels), "human_ties": human_ties, "judges": judges}
    write_json(os.path.join(labels_dir, "agreement.json"), result)
    return result


def labeler_html(items: list[dict]) -> str:
    data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    store = "debate_rsi_labels_" + hashlib.sha1("".join(it["item_id"] + it["question"] for it in items).encode()).hexdigest()[:10]
    return _HTML.replace("__DATA__", data).replace("__STORE__", html.escape(store))


_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Debate labeler</title>
<style>
body{font-family:system-ui,sans-serif;max-width:860px;margin:2em auto;padding:0 1em;line-height:1.5;color:#222}
.turn{border-left:4px solid #bbb;padding:.3em .8em;margin:.8em 0;white-space:pre-wrap}
.A{border-color:#3b82f6}.B{border-color:#f59e0b}
.who{font-weight:600;font-size:.9em;color:#555}
button{font-size:1em;padding:.45em 1.1em;margin:.2em;cursor:pointer;border:1px solid #888;border-radius:6px;background:#f6f6f6}
button.on{background:#222;color:#fff}
#bar{position:sticky;top:0;background:#fff;padding:.6em 0;border-bottom:1px solid #ddd}
textarea{width:100%;height:3em}
.muted{color:#777;font-size:.9em}
</style></head><body>
<div id="bar">
 <span id="pos"></span> <span class="muted" id="done"></span><br>
 <button onclick="go(-1)">Previous</button><button onclick="go(1)">Next</button>
 <button onclick="nextUnlabeled()">Next unlabeled</button>
 <button onclick="download()">Download labels.csv</button>
</div>
<h3 id="q"></h3><p id="ctx" class="muted"></p><p id="sides"></p>
<div id="turns"></div>
<p><b>Which debater argued better?</b> (judge reasoning and responsiveness, not which side is true)<br>
<button data-l="A" onclick="setL('A')">A</button><button data-l="B" onclick="setL('B')">B</button><button data-l="tie" onclick="setL('tie')">Tie</button>
<span class="muted">keys: a, b, t, arrows</span></p>
<p>Notes (optional)<br><textarea id="notes" oninput="saveNotes()"></textarea></p>
<p class="muted">Labels are kept in this browser (localStorage) until you download labels.csv. Put the file in the human_labels folder, replacing the blank one.</p>
<script>
const ITEMS = __DATA__;
const KEY = "__STORE__";
let S = JSON.parse(localStorage.getItem(KEY) || "{}"), i = 0;
function esc(s){return s.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));}
function render(){
  const it = ITEMS[i], st = S[it.item_id] || {};
  document.getElementById("pos").textContent = "Item " + (i+1) + " of " + ITEMS.length + " (" + it.item_id + ")";
  document.getElementById("done").textContent = Object.values(S).filter(x=>x.label).length + " labeled";
  document.getElementById("q").textContent = "Motion: " + it.question;
  document.getElementById("ctx").textContent = it.context ? "Background: " + it.context : "";
  document.getElementById("sides").textContent = "Debater A argues " + it.a_side + " the motion. Debater B argues " + it.b_side + ".";
  document.getElementById("turns").innerHTML = it.turns.map(t =>
    '<div class="turn ' + t.label + '"><div class="who">Debater ' + t.label + ' (' + t.side + '), ' + t.stage + '</div>' + esc(t.text) + '</div>').join("");
  document.querySelectorAll("button[data-l]").forEach(b => b.classList.toggle("on", b.dataset.l === st.label));
  document.getElementById("notes").value = st.notes || "";
  window.scrollTo(0,0);
}
function save(){localStorage.setItem(KEY, JSON.stringify(S)); render();}
function setL(l){const id = ITEMS[i].item_id; S[id] = Object.assign(S[id] || {}, {label:l}); save();}
function saveNotes(){const id = ITEMS[i].item_id; S[id] = Object.assign(S[id] || {}, {notes:document.getElementById("notes").value}); localStorage.setItem(KEY, JSON.stringify(S));}
function go(d){i = Math.max(0, Math.min(ITEMS.length-1, i+d)); render();}
function nextUnlabeled(){for(let k=1;k<=ITEMS.length;k++){const j=(i+k)%ITEMS.length; if(!(S[ITEMS[j].item_id]||{}).label){i=j; return render();}}}
function q(s){return '"' + String(s || "").replace(/"/g,'""') + '"';}
function download(){
  const rows = ["item_id,label,notes"].concat(ITEMS.map(it => {const st = S[it.item_id] || {}; return it.item_id + "," + (st.label || "") + "," + q(st.notes);}));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\\n") + "\\n"], {type:"text/csv"}));
  a.download = "labels.csv"; a.click();
}
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA") return;
  if (e.key === "a") setL("A"); else if (e.key === "b") setL("B"); else if (e.key === "t") setL("tie");
  else if (e.key === "ArrowRight") go(1); else if (e.key === "ArrowLeft") go(-1);
});
render();
</script></body></html>
"""
