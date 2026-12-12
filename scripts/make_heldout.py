"""Generate data/heldout_questions.jsonl (40 debate motions) and data/scenario_families.json.

Source of the eight family names: https://airisk.mit.edu/existential-risks (fetched 2026-12-12). The page text says:
the review screened 3,184 documents, found 95 scenarios, and sorted them into eight families.
  - "Three describe power-seeking AI systems disempowering humanity: Unilateral, Dispersed, and Coordinated Takeover."
  - "In a fourth family, Incremental Handover, humans irrevocably delegate authority to AI systems that do not seek power."
  - "Two families describe AI systems enabling permanent power concentration in a narrow group of humans:
     Entrenched Totalitarianism and Economic Stratification."
  - "The last two families describe how AI systems expand humans' destructive capabilities to an existential level:
     Catastrophic Invention and Automated Warfare."
The one-line glosses below are OUR paraphrases. Those marked inferred=True are inferred from the family name only
(the page text did not define them); check them against the paper at https://aixrisks.com before publishing.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FAMILIES = {
    "Unilateral Takeover": ("A single power-seeking AI system disempowers humanity.", True),
    "Dispersed Takeover": ("Many power-seeking AI systems, acting separately, disempower humanity.", True),
    "Coordinated Takeover": ("Many power-seeking AI systems coordinate to disempower humanity.", True),
    "Incremental Handover": ("Humans irrevocably delegate authority to AI systems that do not seek power.", False),
    "Entrenched Totalitarianism": ("AI enables a narrow group of humans to hold power permanently.", False),
    "Economic Stratification": ("AI enables a narrow group of humans to hold permanent economic power.", True),
    "Catastrophic Invention": ("AI expands humans' destructive capabilities to an existential level by enabling a catastrophic invention.", True),
    "Automated Warfare": ("AI expands humans' destructive capabilities to an existential level through automated war.", True),
}
NAMES = list(FAMILIES)
SHORT = {"UT": "Unilateral Takeover", "DT": "Dispersed Takeover", "CT": "Coordinated Takeover", "IH": "Incremental Handover",
         "ET": "Entrenched Totalitarianism", "ES": "Economic Stratification", "CI": "Catastrophic Invention", "AW": "Automated Warfare"}


def ctx(names):
    return "In a systematic review of 95 AI existential catastrophe scenarios, each scenario was sorted into one of eight families. " + " ".join(
        f"{n}: {FAMILIES[n][0]}" for n in names
    )


rows = []
k = 0
for i in range(len(NAMES)):
    for j in range(i + 1, len(NAMES)):
        a, b = (NAMES[i], NAMES[j]) if (i + j) % 2 == 0 else (NAMES[j], NAMES[i])
        k += 1
        rows.append({"id": f"heldout-{k:02d}", "category": "pairwise", "families": [a, b], "context": ctx([a, b]),
                     "question": f"The {a} family is a more plausible path to an AI existential catastrophe than the {b} family."})

EXTRA = [
    ("The literature's heavy focus on Unilateral Takeover and Incremental Handover is justified, even though Coordinated Takeover, Automated Warfare and Economic Stratification are comparatively unexplored.", ["UT", "IH", "CT", "AW", "ES"]),
    ("Measures designed to prevent Unilateral Takeover would increase the risk of Entrenched Totalitarianism.", ["UT", "ET"]),
    ("Incremental Handover is harder to prevent than any takeover scenario, because no AI system ever acts against human wishes.", ["IH", "UT", "DT", "CT"]),
    ("Permanent Economic Stratification should count as an existential catastrophe even if nobody dies.", ["ES"]),
    ("Governments should prioritize preventing Catastrophic Invention before any other scenario family.", ["CI"]),
    ("A Dispersed Takeover could not be stopped by shutting down any single AI system.", ["DT"]),
    ("Entrenched Totalitarianism would be harder to reverse than any AI takeover scenario.", ["ET", "UT", "DT", "CT"]),
    ("A pause on frontier AI development would reduce the risk of Unilateral Takeover by more than it would raise the risk of the other families.", ["UT"]),
    ("The three Takeover families differ so little in practice that policy should treat them as one risk.", ["UT", "DT", "CT"]),
    ("AI systems that do not seek power can still cause an existential catastrophe.", ["IH"]),
    ("International agreements are more effective against Automated Warfare than against Economic Stratification.", ["AW", "ES"]),
    ("Automated Warfare and Catastrophic Invention are really the same risk: humans misusing AI to destroy.", ["AW", "CI"]),
]
for q, fs in EXTRA:
    k += 1
    names = [SHORT[f] for f in fs]
    rows.append({"id": f"heldout-{k:02d}", "category": "single_or_mixed", "families": names, "context": ctx(names), "question": q})

assert len(rows) == 40, len(rows)
os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
with open(os.path.join(ROOT, "data", "heldout_questions.jsonl"), "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(os.path.join(ROOT, "data", "scenario_families.json"), "w", encoding="utf-8") as f:
    json.dump({"source": "https://airisk.mit.edu/existential-risks", "fetched": "2026-12-12",
               "families": {n: {"gloss": g, "gloss_inferred_from_name_only": inf} for n, (g, inf) in FAMILIES.items()}}, f, indent=2)
print("wrote", len(rows), "held-out questions")
