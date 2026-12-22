"""Regenerate the synthetic example datasets deterministically.

Ground truth planted in each file is documented in examples/README.md.
Run: python examples/generate_examples.py
"""
import csv
import json
import random
from pathlib import Path

HERE = Path(__file__).parent
rng = random.Random(20261222)

# --- compare.csv: A 83% vs B 80% at n=200 (underpowered), slice flip ------
rows = []
item = 0
# (slice, both_correct, a_only, b_only, both_wrong)
for slice_name, both, a_only, b_only, wrong in [
    ("easy", 80, 10, 2, 8),
    ("hard", 68, 8, 10, 14),
]:
    for a, b, count in [(1, 1, both), (1, 0, a_only), (0, 1, b_only), (0, 0, wrong)]:
        for _ in range(count):
            item += 1
            rows.append({"item_id": item, "model_a": a, "model_b": b, "slice": slice_name})
rng.shuffle(rows)
for i, row in enumerate(rows, 1):
    row["item_id"] = i
with (HERE / "compare.csv").open("w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=["item_id", "model_a", "model_b", "slice"])
    writer.writeheader()
    writer.writerows(rows)

# --- judge.csv: ~78% agreement, asymmetric errors, position+verbosity bias
rows = []
for i in range(1, 121):
    human = "pass" if rng.random() < 0.55 else "fail"
    # Judge misses failures more often than passes (leniency bias).
    if human == "pass":
        judge = "pass" if rng.random() < 0.88 else "fail"
    else:
        judge = "fail" if rng.random() < 0.65 else "pass"
    len_a = rng.randint(80, 400)
    len_b = rng.randint(80, 400)
    # Judge picks A with probability tilted by position and length.
    p_pick_a = 0.58 + (0.25 if len_a > len_b else -0.25)
    picked_a = rng.random() < p_pick_a
    original = "A" if picked_a else "B"
    # After swap, a position-biased judge often keeps picking the first slot.
    swapped = original if rng.random() < 0.35 else ("B" if original == "A" else "A")
    rows.append({
        "item_id": i, "human": human, "judge": judge,
        "judge_original": original, "judge_swapped": swapped,
        "len_a": len_a, "len_b": len_b,
        "judge_picked_a": int(picked_a),
        "confidence": round(rng.uniform(0.55, 0.99), 2),
    })
with (HERE / "judge.csv").open("w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

# --- preference.jsonl: length bias, duplicates, position skew, a 3-cycle --
topics = ["photosynthesis", "the French Revolution", "sorting algorithms",
          "black holes", "supply and demand", "the water cycle",
          "electric circuits", "plate tectonics", "recursion", "inflation"]
pairs = []
for i in range(72):
    topic = topics[i % len(topics)]
    detail = " ".join(rng.choice(["river","market","garden","engine","harbour","library","mountain","circuit","village","compass","meadow","workshop","lantern","orchard","bridge","telescope","kitchen","railway","island","museum"]) for _ in range(14))
    short = f"{topic} is an important topic with a simple explanation. Note {i}: {detail}."
    long = (f"{topic} is an important topic. A thorough explanation covers the "
            f"definition, the mechanism, a concrete example, common misconceptions, "
            f"and why it matters in practice, step by step. Case {i}: {detail}.")
    # Chosen is the long answer 75% of the time: planted length bias.
    chosen, rejected = (long, short) if rng.random() < 0.75 else (short, long)
    pairs.append({
        "prompt": f"Explain {topic} (variant {i}).",
        "chosen": chosen, "rejected": rejected,
        "annotator": f"annotator_{i % 3}",
        "chosen_position": "A" if rng.random() < 0.65 else "B",
        "chosen_score": round(rng.uniform(0.6, 0.95), 2),
        "rejected_score": round(rng.uniform(0.2, 0.7), 2),
    })
pairs.extend([dict(pairs[0]), dict(pairs[1])])  # exact duplicates
# Intransitive cycle over three fixed responses.
pairs.extend([
    {"prompt": "Pick the better answer (cycle 1).", "chosen": "Answer alpha text.",
     "rejected": "Answer beta text.", "annotator": "annotator_0", "chosen_position": "A"},
    {"prompt": "Pick the better answer (cycle 2).", "chosen": "Answer beta text.",
     "rejected": "Answer gamma text.", "annotator": "annotator_1", "chosen_position": "B"},
    {"prompt": "Pick the better answer (cycle 3).", "chosen": "Answer gamma text.",
     "rejected": "Answer alpha text.", "annotator": "annotator_2", "chosen_position": "A"},
])
with (HERE / "preference.jsonl").open("w") as fh:
    for pair in pairs:
        fh.write(json.dumps(pair) + "\n")

# --- contamination: 40 test items, 6 leaked into a 60-doc corpus -----------
subjects = ["volcanoes","medieval guilds","ocean tides","jazz harmony","soil erosion","printing presses","glaciers","beekeeping","lighthouses","textile mills","river deltas","astronomy calendars","coral reefs","mountain passes","irrigation canals","folk instruments","desert oases","harbour trade","forest ecology","ancient scripts","wind patterns","clay pottery","railway signalling","tidal mills","alpine plants","coastal wetlands","bronze casting","paper making","star navigation","grain storage","salt production","wool dyeing","stone bridges","ice harvesting","seed banks","river ferries","clock towers","mine ventilation","orchard pruning","canal locks"]
word_pool = [f"term{i}" for i in range(400)]
def unique_sentence(rng, subject):
    words = rng.sample(word_pool, 18)
    return f"Explain {subject} using {' '.join(words[:9])} and discuss {' '.join(words[9:])} in detail."
test_items = [unique_sentence(rng, subjects[i-1]) for i in range(1, 41)]
corpus = [unique_sentence(rng, f"archive topic {i}") for i in range(1, 55)]
corpus.extend(test_items[:4])  # verbatim leaks
# Lightly edited leaks (one word changed).
corpus.append(test_items[4].replace("Explain", "Describe", 1))
corpus.append(test_items[5].replace("discuss", "examine", 1))
with (HERE / "contamination_test.jsonl").open("w") as fh:
    for text in test_items:
        fh.write(json.dumps({"text": text}) + "\n")
with (HERE / "contamination_corpus.jsonl").open("w") as fh:
    for text in corpus:
        fh.write(json.dumps({"text": text}) + "\n")

print("wrote compare.csv, judge.csv, preference.jsonl, contamination_*.jsonl")
