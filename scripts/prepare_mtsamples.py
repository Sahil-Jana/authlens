"""Write data/processed/mtsamples/{notes,demo_notes}.jsonl and app/demo_notes.jsonl."""

from collections import Counter

from authlens.data.mtsamples import demo_group, prepare

if __name__ == "__main__":
    counts, demo = prepare()
    for step, rows in counts.items():
        print(f"{step}: {rows}")
    print(f"demo notes: {len(demo)} {dict(Counter(map(demo_group, demo)))}")
