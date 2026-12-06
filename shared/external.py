"""External training data: the Open Pool and prvsiyan's Extended set, as an extended train and validation set.

    python -m shared.external          # from the repo root: download (~150 MB), check, build, report

    from shared.external import load_extended
    train, val = load_extended(fold=0)                    # our fold 0 + external
    train, val = load_extended(fold=0, n_per_class=2500)  # at most 2,500 external passages per class
    val_real = val[val["source"] == "competition"]        # choose models on THIS part

Sources (pinned versions, sha256-checked, no Kaggle login needed), in data/external/ (not in git):
  - crtproduction/name-that-llm-open-pool v20 (CC BY-SA 4.0; per-row source and licence kept)
  - prvsiyan/prvsiyans-extended-name-that-llm-dataset v13 (CC BY 4.0), split `new` only. Left out: `train_regen*`
    (answers to our prompts, held-out ones included), `new2` (incomplete, mostly Kaggle proxy, stronger em-dash
    drift), `new_kimi_nothink`, `pilot_range`, and `proxy_v1` (already in the pool).

Filters, in order (counts in shared/external_manifest.json):
  1. prvsiyan rows failing its quality funnel;
  2. texts identical to a competition passage or to an earlier row (exact match; prvsiyan's copy is kept);
  3. em dashes for labels that use them in under 2% of D.train passages (the Gemini labels).
Kept on purpose: pool rows generated through Kaggle's Benchmarks proxy after the hosts said (28 Oct 2026) that its quota
is not meant for training data. They are in a public dataset, and the hosts allow training on public datasets.
`late_proxy` marks them; drop with `df[~df["late_proxy"]]`.
Nothing is removed for being SIMILAR: external rows may share topics with our prompts and with validation prompts.

External validation set: complete panels (one passage from each of the 18 models) on randomly chosen prompts. Other
rows with the same prompt id stay out of the training set, so known prompt ids never sit on both sides.

Columns fitted on all of train.csv (match_weight, style_score, max_cos_train, ...) are dropped on purpose: they have
seen our held-out split. Our held-out split is never part of either set.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from shared.data import ROOT, load_data
from shared.eval_harness import load_folds

EXT_DIR = ROOT / "data" / "external"
OUT_DIR = ROOT / "data" / "extended"
MANIFEST = ROOT / "shared" / "external_manifest.json"
API = "https://www.kaggle.com/api/v1/datasets/download"

# local path -> (dataset, version, file, sha256)
POOL, PRV = "crtproduction/name-that-llm-open-pool", "prvsiyan/prvsiyans-extended-name-that-llm-dataset"
FILES = {
    "open-pool-v20/ntl_open_pool.parquet": (POOL, 20, "135ab360b3791ac776d051f2705d516d77bf98c6ebe792041ca601a4a76780ec"),
    "prvsiyan-v13/passages.csv": (PRV, 13, "09bc4f4e3c09f32dacee2093666327a4ffb4ae080c5a017c4c0a8c04df43ebe9"),
}

SEED = 42
N_VAL_PROMPTS = {"open-pool": 150, "prvsiyan": 50}  # at most; 18 passages each
COLUMNS = ["id", "prompt_id", "text", "model", "source", "source_dataset", "license", "gen_reasoning", "kaggle_proxy", "late_proxy"]


# --------------------------------------------------------------------------- download
def fetch() -> None:
    for rel, (slug, version, sha) in FILES.items():
        dest = EXT_DIR / rel
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"{API}/{slug}/{dest.name}?datasetVersionNumber={version}"
            print(f"downloading {slug} v{version}: {dest.name}")
            tmp = dest.with_suffix(dest.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(dest)
        got = hashlib.sha256(dest.read_bytes()).hexdigest()
        if got != sha:
            raise SystemExit(f"{dest} has sha256 {got}, expected {sha}. Delete it and run again.")


# --------------------------------------------------------------------------- build
def _read_sources(counts: dict) -> pd.DataFrame:
    P = pd.read_parquet(EXT_DIR / "open-pool-v20/ntl_open_pool.parquet")
    Q = pd.read_csv(EXT_DIR / "prvsiyan-v13/passages.csv", low_memory=False)
    counts["raw"] = {"open-pool": len(P), "prvsiyan": len(Q)}
    Q = Q[(Q["split"] == "new") & Q["passes_funnel"].astype(bool)]
    pool = pd.DataFrame({
        "id": P["id"], "prompt_id": P["prompt_canon"].fillna(""), "text": P["text"], "model": P["model"],
        "source": "open-pool", "source_dataset": P["source_dataset"], "license": P["source_license"],
        "gen_reasoning": P["gen_reasoning"], "kaggle_proxy": P["flag_kb_proxy"],
        "late_proxy": P["flag_kb_proxy_after_ruling"],
    })
    prv = pd.DataFrame({
        "id": Q["id"].astype(str), "prompt_id": "prv_" + Q["prompt_id"], "text": Q["text"], "model": Q["model"],
        "source": "prvsiyan", "source_dataset": PRV, "license": "CC BY 4.0",
        "gen_reasoning": "default", "kaggle_proxy": Q["provider_route"] == "kaggle_proxy", "late_proxy": False,  # `new` was made on 17-18 Oct
    })
    return pd.concat([prv, pool], ignore_index=True)[COLUMNS]  # prvsiyan first: its copy of a duplicate is kept


def build() -> dict:
    D, counts, rng = load_data(), {}, np.random.default_rng(SEED)
    X = _read_sources(counts)
    note = lambda step: counts.__setitem__(step, X["source"].value_counts().to_dict())
    note("after_source_filters")
    assert set(X["model"]) == set(D.classes) and X["id"].is_unique

    X = X[~X["text"].duplicated() & ~X["text"].isin(set(D.full["text"]))]
    note("after_duplicates")

    rate = D.train["text"].str.contains("—").groupby(D.train["model"]).mean()
    no_dash = sorted(rate[rate < 0.02].index)
    X = X[~(X["model"].isin(no_dash) & X["text"].str.contains("—"))]
    counts["labels_without_em_dash"] = no_dash
    note("after_em_dash")

    val_parts = []
    for source, n_max in N_VAL_PROMPTS.items():
        d = X[(X["source"] == source) & X["prompt_id"].str.startswith("p")]
        size = d.groupby("prompt_id")["model"].nunique()
        d = d[d["prompt_id"].isin(size[size == len(D.classes)].index)]
        d = d.sample(frac=1, random_state=SEED).drop_duplicates(["prompt_id", "model"])
        names = np.sort(d["prompt_id"].unique())
        counts[f"complete_panels_{source}"] = len(names)
        chosen = rng.choice(names, size=min(n_max, len(names)), replace=False)
        val_parts.append(d[d["prompt_id"].isin(chosen)])
    val = pd.concat(val_parts)

    rest = X.drop(index=val.index)
    same_prompt = rest["prompt_id"].isin(set(val["prompt_id"]))
    counts["left_out_same_prompt_id_as_val"] = int(same_prompt.sum())
    train = rest[~same_prompt]
    train, val = (d.sort_values("id").reset_index(drop=True) for d in (train, val))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, d in (("external_train", train), ("external_val", val)):
        d.to_parquet(OUT_DIR / f"{name}.parquet", index=False)
        key = "\n".join(f"{a}\t{b}\t{c}" for a, b, c in zip(d["id"], d["model"], d["text"]))
        counts[name] = {
            "rows": len(d), "by_source": d["source"].value_counts().to_dict(),
            "by_model": d["model"].value_counts().sort_index().to_dict(),
            "prompts": int(d.loc[d["prompt_id"] != "", "prompt_id"].nunique()),
            "fingerprint": hashlib.sha256(key.encode()).hexdigest(),
        }
    return counts


# --------------------------------------------------------------------------- load
def load_external():
    """(external_train, external_val): external rows only."""
    paths = [OUT_DIR / f"external_{s}.parquet" for s in ("train", "val")]
    if not all(p.exists() for p in paths):
        raise FileNotFoundError("run `python -m shared.external` from the repo root first")
    return tuple(pd.read_parquet(p) for p in paths)


def load_extended(fold: int = 0, repeat: int = 0, n_per_class: int | None = None, seed: int = SEED):
    """(train, val) for one shared fold: our fold's training part + external_train, our fold's test part + external_val.

    `source` is "competition" for our rows. `n_per_class` caps the EXTERNAL training passages per class.
    Both frames come in a fixed order (our rows first): shuffle when training.
    """
    D, (ext_train, ext_val) = load_data(), load_external()
    tr, te = next((a, b) for r, k, a, b in load_folds(D.train["id"].tolist()) if (r, k) == (repeat, fold))
    if n_per_class is not None:
        ext_train = pd.concat([g.sample(min(n_per_class, len(g)), random_state=seed) for _, g in ext_train.groupby("model")])
    ours = D.train[["id", "prompt_id", "text", "model"]].assign(
        source="competition", source_dataset="name-that-llm", license="CC BY-SA 4.0", gen_reasoning="unknown", kaggle_proxy=False, late_proxy=False)
    return tuple(pd.concat([ours.iloc[i], e], ignore_index=True)[COLUMNS] for i, e in ((tr, ext_train), (te, ext_val)))


def main() -> None:
    fetch()
    got = build()
    if MANIFEST.exists():
        want = json.loads(MANIFEST.read_text())
        for s in ("external_train", "external_val"):
            if want[s]["fingerprint"] != got[s]["fingerprint"]:
                raise SystemExit(f"{s}: fingerprint differs from {MANIFEST.name}: you do not have the same rows.")
        print("OK: same rows as the committed manifest")
    else:
        MANIFEST.write_text(json.dumps(got, indent=2) + "\n")
        print(f"wrote {MANIFEST}")
    for s in ("external_train", "external_val"):
        print(f"{s}: {got[s]['rows']:,} rows, {got[s]['prompts']:,} known prompts -> {OUT_DIR / s}.parquet")


if __name__ == "__main__":
    main()
