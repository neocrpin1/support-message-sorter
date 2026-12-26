"""Sorts one message with the trained model. Needs only Python, no other packages.

Run:  python sorter.py "my card still hasn't arrived"
"""
import json, math, re, sys
from collections import Counter
from pathlib import Path

SURE = 0.80  # below this, a person decides


def load_model():
    return json.loads((Path(__file__).resolve().parent / "model.json").read_text(encoding="utf-8"))


def sort_message(model, text):
    words = re.findall(r"[a-z]{2,}", text.lower())
    terms = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
    found = Counter(t for t in terms if t in model["weights"])

    # A word counts for more when it is rare in the data, and a little more when repeated.
    value = {t: (1 + math.log(n)) * model["weights"][t][0] for t, n in found.items()}
    length = math.sqrt(sum(v * v for v in value.values())) or 1
    value = {t: v / length for t, v in value.items()}

    # Every word pushes each team up or down. The scores then become chances that add up to 1.
    scores = [start + sum(v * model["weights"][t][i + 1] for t, v in value.items()) for i, start in enumerate(model["bias"])]
    top = max(scores)
    powers = [math.exp(s - top) for s in scores]
    chances = [p / sum(powers) for p in powers]
    best = chances.index(max(chances))
    push = {t: v * model["weights"][t][best + 1] for t, v in value.items()}
    because = [t for t in sorted(push, key=push.get, reverse=True) if push[t] > 0][:4]
    known = bool(found)
    return {
        "team": model["teams"][best],
        "chance": chances[best],
        "chances": dict(zip(model["teams"], chances)),
        "because": because,
        "ask_a_person": not known or chances[best] < SURE,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Write a message after the file name, like: python sorter.py "my card still hasn\'t arrived"')
    answer = sort_message(load_model(), " ".join(sys.argv[1:]))
    if answer["ask_a_person"]:
        print(f"Send to a person. Best guess: {answer['team']} ({answer['chance']:.0%} sure)")
    else:
        print(f"{answer['team']} ({answer['chance']:.0%} sure)")
    print("Because of:", ", ".join(answer["because"]) or "no words it knows")
