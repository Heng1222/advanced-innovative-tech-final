"""Agreement between the batch labels and an independent review sample, plus phase-0 gates.

Usage: uv run python -m memeswap.data.review
"""
from __future__ import annotations

import json

import pandas as pd

from memeswap.config import DATA, RESULTS
from memeswap.data.label import LDIR, load_labels


def agreement() -> dict:
    rev = json.loads((LDIR / "review_labels.json").read_text())
    lab = load_labels().set_index("id")
    n = strict = lenient = 0
    for mid, mine in rev.items():
        if mid not in lab.index:
            continue
        theirs, topics = lab.topic_main[mid], list(lab.topics[mid])
        theirs = None if pd.isna(theirs) else theirs
        n += 1
        strict += mine == theirs
        # lenient: my topic is among their (multi-label) topics / both find the topic unclear
        lenient += (mine in topics) if mine else (theirs is None or lab.topic_conf[mid] < 0.6)
    return dict(n=n, strict_agreement=strict / n, lenient_agreement=lenient / n)


def coverage(df: pd.DataFrame, min_topics=3, min_each=5) -> dict:
    tab = pd.crosstab(df.template_id, df.topic_main)
    ok = (tab >= min_each).sum(1)
    return dict(
        n_images=int(len(df)),
        n_templates=int(df.template_id.nunique()),
        min_images_per_template=int(df.template_id.value_counts().min()),
        templates_with_3plus_topics=int((ok >= min_topics).sum()),
        swap_combos_ge5=int((tab >= min_each).sum().sum()),
        frac_with_topic=float(df.topic_main.notna().mean()),
        topic_counts=df.topic_main.value_counts().to_dict(),
    )


def main() -> None:
    df = pd.read_parquet(DATA / "labeled.parquet")
    agr, cov = agreement(), coverage(df)
    gates = {
        "images>=2000": cov["n_images"] >= 2000,
        "templates>=20_each>=60": cov["n_templates"] >= 20 and cov["min_images_per_template"] >= 60,
        "label_agreement>=0.8": agr["strict_agreement"] >= 0.8,
        "coverage_templates>=10": cov["templates_with_3plus_topics"] >= 10,
    }
    out = dict(agreement=agr, coverage=cov, gates=gates, go=all(gates.values()))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "phase0.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
