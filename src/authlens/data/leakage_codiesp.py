"""Cross-split leakage checks for CodiEsp."""

from itertools import combinations

from sklearn.feature_extraction.text import TfidfVectorizer

NEAR_DUPLICATE_THRESHOLD = 0.9
SNIPPET_CHARS = 200


def source_article(doc_id: str) -> str:
    """CodiEsp ids are <journal article id>-<case number>."""
    return doc_id.rsplit("-", 1)[0]


def _snippet(text: str) -> str:
    return " ".join(text[:SNIPPET_CHARS].split())


def find_leakage(records: dict[str, list[dict]], threshold: float = NEAR_DUPLICATE_THRESHOLD):
    """Compare every pair of splits. `records` maps split name to its records."""
    everything = [r for split_records in records.values() for r in split_records]
    matrix = TfidfVectorizer().fit_transform(r["text_en"] for r in everything)
    rows, offset = {}, 0
    for split, split_records in records.items():
        rows[split] = matrix[offset : offset + len(split_records)]
        offset += len(split_records)

    results = []
    for first, second in combinations(records, 2):
        a, b = records[first], records[second]
        exact = {}
        for field in ("text_en", "text_es"):
            seen = {}
            for record in a:
                seen.setdefault(record[field].strip(), []).append(record["doc_id"])
            exact[field] = [
                (doc_id, record["doc_id"])
                for record in b
                for doc_id in seen.get(record[field].strip(), [])
            ]
        # Rows are L2-normalised, so the dot product is the cosine similarity.
        similarity = (rows[first] @ rows[second].T).toarray()
        near = [
            {
                "score": float(similarity[i, j]),
                "doc_a": a[i]["doc_id"],
                "doc_b": b[j]["doc_id"],
                "snippet_a": _snippet(a[i]["text_en"]),
                "snippet_b": _snippet(b[j]["text_en"]),
            }
            for i, j in zip(*(similarity > threshold).nonzero(), strict=True)
        ]
        results.append(
            {
                "splits": (first, second),
                "id_overlap": sorted({r["doc_id"] for r in a} & {r["doc_id"] for r in b}),
                "exact": exact,
                "near": sorted(near, key=lambda p: -p["score"]),
                "max_similarity": float(similarity.max()),
                "shared_articles": sorted(
                    {source_article(r["doc_id"]) for r in a}
                    & {source_article(r["doc_id"]) for r in b}
                ),
            }
        )
    return results


def render_leakage(results: list[dict], threshold: float = NEAR_DUPLICATE_THRESHOLD) -> str:
    lines = [
        f"| Split pair | Shared doc_ids | Exact duplicate EN | Exact duplicate ES | "
        f"Near-duplicates (cosine > {threshold}) | Highest cosine | Shared source articles |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['splits'][0]} / {r['splits'][1]} | {len(r['id_overlap'])} "
            f"| {len(r['exact']['text_en'])} | {len(r['exact']['text_es'])} | {len(r['near'])} "
            f"| {r['max_similarity']:.3f} | {len(r['shared_articles'])} |"
        )
    for r in results:
        first, second = r["splits"]
        for doc_id in r["id_overlap"]:
            lines.append(f"\n- Shared doc_id ({first}/{second}): `{doc_id}`")
        for field, pairs in r["exact"].items():
            for doc_a, doc_b in pairs:
                lines.append(f"\n- Exact duplicate {field}: `{doc_a}` / `{doc_b}`")
        for pair in r["near"]:
            lines += [
                f"\n**{pair['score']:.3f}**: {first} `{pair['doc_a']}` / "
                f"{second} `{pair['doc_b']}`",
                f"- {first}: {pair['snippet_a']}",
                f"- {second}: {pair['snippet_b']}",
            ]
        if r["shared_articles"]:
            listed = ", ".join(f"`{a}`" for a in r["shared_articles"])
            lines.append(f"\nSource articles in both {first} and {second}: {listed}")
    if not any(r["near"] for r in results):
        lines.append(f"\nNo cross-split pair is above {threshold}.")
    lines.append(
        "\nTF-IDF uses word unigrams of `text_en`, fitted on all documents. A shared source "
        "article means two different cases whose doc_ids differ only in the case number."
    )
    return "\n".join(lines)
