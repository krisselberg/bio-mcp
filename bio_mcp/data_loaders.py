"""
Dataset loading and canonical cleaning utilities for the Bio-MCP benchmark.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BAT_CONTEXT_NAMES = {
    0: "Unknown",
    1: "Separation",
    2: "Biting",
    3: "Feeding",
    4: "Fighting",
    5: "Grooming",
    6: "Isolation",
    7: "Kissing",
    8: "Landing",
    9: "MatingProtest",
    10: "Threat",
    11: "General",
    12: "Sleeping",
}


def load_clean_zebra_finches(base_dir: str | None = None) -> dict:
    """
    Load cleaned Elie & Theunissen (2016) zebra finch features and foundation embeddings.
    Case-normalizes bird IDs (merging HPiHPi4748 and HpiHpi4748), drops Unknown* bird buckets,
    keeps Tuck distinct from Thuk, and retains call types with >= 40 calls (2,782 calls, 25 birds, 8 types).
    """
    root = base_dir or BASE
    d196 = np.load(f"{root}/data/elie_zebra_finch/zebra_finch_features_196d.npz", allow_pickle=True)
    dfnd = np.load(f"{root}/data/elie_zebra_finch/zebra_finch_foundation_embs.npz", allow_pickle=True)

    birds_norm = np.array([str(b).strip().lower() for b in d196["birds"]])
    not_unk = np.array([not b.startswith("unknown") for b in birds_norm])

    def _canon(c: str) -> str:
        cl = str(c).lower()
        if cl in ("dc", "distc", "distance"):
            return "DC"
        if cl in ("ag", "aggc", "agg"):
            return "Ag"
        if cl in ("so", "song"):
            return "Song"
        if cl in ("te", "tet", "tetc"):
            return "Tet"
        if cl in ("th", "thuc", "thuk", "thukc", "thuckc"):
            return "Thuk"
        if cl in ("tukc", "tuk"):
            return "Tuck"
        if cl in ("ne", "nest", "nestc", "nestcseq", "nestseq", "neseq", "nekaklec"):
            return "Nest"
        if cl in ("wh", "whine", "whinec"):
            return "Whine"
        return str(c)

    call_norm = np.array([_canon(c) for c in d196["calls"]])
    vc = pd.Series(call_norm[not_unk]).value_counts()
    keep_types = vc[vc >= 40].index.tolist()
    mask = not_unk & np.isin(call_norm, keep_types)

    X196 = d196["X"][mask].astype(np.float32)
    E_bio = dfnd["E_biolingual"][mask].astype(np.float32)
    E_hub = dfnd["E_hubert"][mask].astype(np.float32)
    birds = birds_norm[mask]
    y_str = call_norm[mask]
    type_to_id = {t: i for i, t in enumerate(keep_types)}
    Y_sem = np.array([type_to_id[t] for t in y_str], dtype=np.int64)
    return {
        "X196": X196,
        "E_bio": E_bio,
        "E_hub": E_hub,
        "birds": birds,
        "y_str": y_str,
        "Y_sem": Y_sem,
        "types": keep_types,
        "n_classes": len(keep_types),
        "n_birds": int(len(np.unique(birds))),
        "type_counts": pd.Series(y_str).value_counts().to_dict(),
    }
