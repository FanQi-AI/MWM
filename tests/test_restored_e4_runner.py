import pytest
from scripts.train import summarize


def test_song_balance_and_global_counts_are_different_aggregations():
    metrics = ("rbde", "rhythm_jsd", "chroma_jsd", "role_structure_error", "tsse")
    rows = []
    # Three windows of song A must not outweigh song B for structural metrics.
    for model in ("PP", "BHC", "Persistence", "Oracle"):
        for song, values in (("A", [1.0, 1.0, 1.0]), ("B", [3.0])):
            for index, value in enumerate(values):
                counts = (
                    {"tp": 1, "fp": 0, "fn": 0}
                    if song == "A"
                    else {"tp": 0, "fp": 1, "fn": 1}
                )
                rows.append(
                    dict(
                        scope="terminal",
                        horizon=1,
                        model=model,
                        song_id=song,
                        window_id=f"{song}:{index}",
                        scalars={k: value for k in metrics},
                        events={
                            k: counts
                            for k in ("onset", "activity", "addition", "deletion")
                        },
                    )
                )
    summary = summarize(rows)
    score = summary["scores"]["terminal"]["1"]["PP"]
    assert score["main"]["rbde"]["mean"] == 2.0
    assert score["events"]["onset"]["f1"] == 0.75
    assert score["events"]["onset"]["tp"] == 3
    assert summary["bhc_minus_pp"]["terminal"]["1"]["main"]["rbde"]["ci95"] == [
        0.0,
        0.0,
        0.0,
    ]
    assert summary["bhc_minus_pp"]["terminal"]["1"]["events"]["onset"]["ci95"][
        "f1"
    ] == [0.0, 0.0, 0.0]
