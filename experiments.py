#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Эксперименты поверх ranker.py. Использует признаки из cache/ (сначала запусти ranker.py prep).

Этап 1. Прогнать все варианты на трёх временных фолдах и получить таблицу:
    python experiments.py            # (в PyCharm: Run, DEFAULT_STAGE = "eval")

Этап 2. Собрать сабмит выбранного варианта (или блендa) и упаковать:
    python experiments.py make te_loc            # один вариант
    python experiments.py make blend             # усреднение топ-3 из таблицы
    python experiments.py make te_loc xendcg     # любой набор: скоры усредняются
    (в PyCharm: DEFAULT_STAGE = "make", имена в MAKE_NAMES)

Результаты вариантов кэшируются в cache/exp/: если прогон прервался, просто запусти снова,
посчитанное пропустится. --force пересчитает всё.
"""
import argparse
import gc
import json
import subprocess
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import ranker as R

BASE = R.BASE
DEFAULT_STAGE = "eval"          # "eval" или "make"
MAKE_NAMES = ["blend"]          # что собирать, если stage = make и имена не заданы
THREADS = R.THREADS

# (дни обучения, день проверки): скользящая проверка вперёд по времени
FOLDS = [([0, 1], 2), ([0, 1, 2], 3), ([0, 1, 2, 3], 4)]
CHECKPOINTS = [100, 150, 200, 250, 300, 400, 500]
MAX_ROUNDS = 500
N_OOF = 5                        # число частей для out-of-fold target encoding
TE_M = 100                       # сглаживание target encoding

TE_COLS = ["te_loc", "lift_loc", "lcnt_loc", "te_catloc", "lift_catloc"]
GRP3 = ["pctr_z", "pctr_pct", "pctr_std_s", "lp_z", "loc_share",
        "n_prior_view", "abs_price_dev_rank"]
HOURS = ["user_item_hours_since_view", "user_logcat_hours_since_view",
         "user_item_hours_clean", "user_logcat_hours_clean",
         "log_user_item_hours", "log_user_logcat_hours"]

XENDCG = {"objective": "rank_xendcg"}

# Описание вариантов: drop / add — убрать / добавить признаки, cats — какие признаки категориальные,
# params — переопределение параметров LightGBM, binary — бинарная цель (target > 0).
VARIANTS = {
    "base":           {},
    "no_loc":         {"drop": ["location_id"]},
    "no_cat":         {"drop": ["category"]},
    "no_both":        {"drop": ["location_id", "category"]},
    "loc_numeric":    {"cats": ["category"]},              # location_id как число, не категория
    "te_loc":         {"drop": ["location_id"], "add": TE_COLS},
    "te_plus_loc":    {"add": TE_COLS},
    "grp3":           {"add": GRP3},
    "no_hours":       {"drop": HOURS},                     # устойчивость к «устаревшей» истории в test
    "xendcg":         {"params": XENDCG},
    "reg":            {"params": {"num_leaves": 15, "min_data_in_leaf": 500, "lambda_l2": 20.0}},
    "binary":         {"binary": True, "params": {"objective": "binary"}},
    "te_grp3":        {"drop": ["location_id"], "add": TE_COLS + GRP3},
    "te_grp3_xendcg": {"drop": ["location_id"], "add": TE_COLS + GRP3, "params": XENDCG},
}


# --------------------------------------------------------------------------- признаки
def add_grp3(d: pd.DataFrame) -> None:
    """Дополнительные групповые признаки. Нужны целые выдачи (в кэше они целые)."""
    g = d.groupby("search_id")
    d["pctr_z"] = ((d["pctr"] - g["pctr"].transform("mean")) /
                   (g["pctr"].transform("std") + 1e-6)).astype("float32")
    d["pctr_pct"] = g["pctr"].rank(pct=True, ascending=False).astype("float32")
    d["pctr_std_s"] = g["pctr"].transform("std").astype("float32")
    lp = np.log1p(d["price"].clip(lower=0).astype("float64"))
    lg = lp.groupby(d["search_id"])
    d["lp_z"] = ((lp - lg.transform("mean")) / (lg.transform("std") + 1e-6)).astype("float32")
    d["loc_share"] = (d.groupby(["search_id", "location_id"])["pctr"].transform("size")
                      / d["n_items_in_search"]).astype("float32")
    d["n_prior_view"] = g["has_user_item_view"].transform("sum").astype("float32")
    dev = d["price_vs_user_logcat_median_7d"].abs()
    d["abs_price_dev_rank"] = dev.groupby(d["search_id"]).rank(pct=True).astype("float32")


def fold_of(search_ids: pd.Series) -> np.ndarray:
    arr = search_ids.to_numpy(dtype=object)
    return (pd.util.hash_array(arr) % N_OOF).astype(int)


def _enc(dst_keys: pd.DataFrame, keys: list, src: pd.DataFrame):
    py, pp = src["y"].mean(), src["pctr"].mean()
    tbl = (src.groupby(keys).agg(sy=("y", "sum"), sp=("pctr", "sum"), c=("y", "size"))
           .reset_index())
    x = dst_keys[keys].merge(tbl, on=keys, how="left")
    sy = x["sy"].fillna(0).to_numpy()
    sp = x["sp"].fillna(0).to_numpy()
    c = x["c"].fillna(0).to_numpy()
    te = (sy + TE_M * py) / (c + TE_M)                 # сглаженная доля открытий
    lift = (sy + TE_M * py) / (sp + TE_M * pp)         # реальность / прогноз pctr
    return te.astype("float32"), lift.astype("float32"), np.log1p(c).astype("float32")


def add_te(train_df: pd.DataFrame, others: list, raw_src: pd.DataFrame) -> None:
    """Target encoding по location_id и (category, location_id).
    train_df: out-of-fold (нет утечки собственной метки). others: статистика по всему raw_src."""
    train_df["fold"] = fold_of(train_df["search_id"])
    folds = train_df["fold"].to_numpy()
    for tag, keys in [("loc", ["location_id"]), ("catloc", ["category", "location_id"])]:
        te = np.zeros(len(train_df), "float32")
        lift = np.zeros(len(train_df), "float32")
        cnt = np.zeros(len(train_df), "float32")
        for f in range(N_OOF):
            mk = folds == f
            if mk.any():
                te[mk], lift[mk], cnt[mk] = _enc(train_df.loc[mk], keys, raw_src[raw_src["fold"] != f])
        train_df[f"te_{tag}"], train_df[f"lift_{tag}"] = te, lift
        if tag == "loc":
            train_df["lcnt_loc"] = cnt
        for o in others:
            t, l, c = _enc(o, keys, raw_src)
            o[f"te_{tag}"], o[f"lift_{tag}"] = t, l
            if tag == "loc":
                o["lcnt_loc"] = c


def load_action(cache):
    df = pd.read_pickle(cache / "train_action.pkl")
    add_grp3(df)
    return df


def load_raw():
    raw = pd.read_csv(R.find_file("train.csv"),
                      usecols=["search_id", "day", "location_id", "category", "pctr", "target"])
    raw["y"] = (raw["target"] > 0).astype("float32")
    raw["fold"] = fold_of(raw["search_id"])
    return raw.drop(columns=["target"])


# --------------------------------------------------------------------------- модель
def variant_setup(spec):
    feats = [c for c in R.FEATURES if c not in spec.get("drop", [])] + spec.get("add", [])
    cats = [c for c in spec.get("cats", R.CAT) if c in feats]
    return feats, cats


def train_variant(spec, tr, feats, cats, rounds, seed=42):
    params = {k: v for k, v in R.PARAMS.items() if k not in ("metric", "ndcg_eval_at")}
    params.update(spec.get("params", {}))
    params.update(num_threads=THREADS, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
    if spec.get("binary"):
        for k in ("label_gain", "lambdarank_truncation_level"):
            params.pop(k, None)
        ds = lgb.Dataset(tr[feats], label=(tr["y"] > 0).astype(int),
                         categorical_feature=cats, free_raw_data=False, params={"verbose": -1})
    else:
        groups = tr.groupby("search_id", sort=False).size().to_numpy()   # tr отсортирован по search_id
        ds = lgb.Dataset(tr[feats], label=tr["y"], group=groups,
                         categorical_feature=cats, free_raw_data=False, params={"verbose": -1})
    return lgb.train(params, ds, num_boost_round=rounds)


def zscore_in_search(search_ids, scores):
    t = pd.DataFrame({"s": np.asarray(scores, dtype="float64"), "q": np.asarray(search_ids, dtype=object)})
    g = t.groupby("q")["s"]
    return ((t["s"] - g.transform("mean")) / (g.transform("std").fillna(0) + 1e-9)).to_numpy()


def paired_boot(a: pd.Series, b: pd.Series, n=2000, seed=0):
    idx = a.index.intersection(b.index)
    d = (b.loc[idx] - a.loc[idx]).to_numpy()
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(d, len(d)).mean() for _ in range(n)])
    return d.mean(), np.percentile(means, [2.5, 97.5])


# --------------------------------------------------------------------------- этап eval
def run_eval(a):
    cache = R.Path(a.cache_dir)
    exp_dir = cache / "exp"
    exp_dir.mkdir(parents=True, exist_ok=True)
    cps = [n for n in CHECKPOINTS if n <= a.max_rounds] or [a.max_rounds]

    t0 = time.time()
    df = load_action(cache)
    raw = load_raw()
    fold_data = []
    for tr_days, vd in FOLDS:
        tr = df[df["day"].isin(tr_days)].copy()
        va = df[df["day"] == vd].copy()
        add_te(tr, [va], raw[raw["day"].isin(tr_days)])
        tr = tr.sort_values("search_id", kind="mergesort").reset_index(drop=True)
        va = va.sort_values(["search_id", "item_id"], kind="mergesort").reset_index(drop=True)
        fold_data.append((tr, va))
        print(f"фолд: train дни {tr_days} ({len(tr)} строк) -> val день {vd} "
              f"({va['search_id'].nunique()} выдач с действием)")
    del df, raw
    gc.collect()
    print(f"данные готовы, {time.time()-t0:.0f}s\n")

    names = ["base"] + [n for n in (a.only or list(VARIANTS)) if n != "base"]
    unknown = [n for n in names if n not in VARIANTS]
    if unknown:
        raise SystemExit(f"неизвестные варианты: {unknown}. Доступны: {list(VARIANTS)}")

    all_preds = {}
    for name in names:
        path = exp_dir / f"{name}.pkl"
        if path.exists() and not a.force:
            saved = pd.read_pickle(path)
            if saved["cps"] == cps:
                all_preds[name] = saved["preds"]
                print(f"[{name}] взято из кэша")
                continue
        t1 = time.time()
        spec = VARIANTS[name]
        feats, cats = variant_setup(spec)
        preds = []
        for tr, va in fold_data:
            model = train_variant(spec, tr, feats, cats, a.max_rounds)
            preds.append({n: model.predict(va[feats], num_iteration=n).astype("float32") for n in cps})
        pd.to_pickle({"preds": preds, "cps": cps}, path)
        all_preds[name] = preds
        print(f"[{name}] готово за {time.time()-t1:.0f}s ({len(feats)} признаков)")

    # ---- оценка: на каждом чекпоинте считаем NDCG по выдачам
    def fold_series(fi, scores):
        va = fold_data[fi][1]
        tmp = va[["search_id", "item_id", "target"]].copy()
        tmp["score"] = scores
        return R.ndcg_per_search(tmp)

    rows, series_best, n_star = {}, {}, {}
    pctr_series = [fold_series(fi, fold_data[fi][1]["pctr"].to_numpy()) for fi in range(len(FOLDS))]
    for name in names:
        best = None
        for n in cps:
            ser = [fold_series(fi, all_preds[name][fi][n]) for fi in range(len(FOLDS))]
            means = [s.mean() for s in ser]
            if best is None or np.mean(means) > best[0]:
                best = (np.mean(means), n, means, ser)
        avg, n, means, ser = best
        rows[name] = {"n": n, "folds": means, "avg": avg}
        series_best[name] = pd.concat(ser)
        n_star[name] = n

    # ---- бленд топ-3 по среднему
    top = sorted(names, key=lambda k: -rows[k]["avg"])[:3]
    if len(top) >= 2:
        ser = []
        for fi in range(len(FOLDS)):
            va = fold_data[fi][1]
            z = np.mean([zscore_in_search(va["search_id"], all_preds[k][fi][n_star[k]]) for k in top], axis=0)
            ser.append(fold_series(fi, z))
        means = [s.mean() for s in ser]
        rows["blend_top3"] = {"n": "-", "folds": means, "avg": float(np.mean(means))}
        series_best["blend_top3"] = pd.concat(ser)

    # ---- таблица
    base_series = series_best["base"]
    out = []
    pm = [s.mean() for s in pctr_series]
    out.append({"variant": "(pctr, для сравнения)", "n*": "-", **{f"день{vd}": round(m, 4) for (_, vd), m in zip(FOLDS, pm)},
                "среднее": round(float(np.mean(pm)), 4), "Δ к base": "", "95% ДИ": "", "знач.": ""})
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]["avg"]):
        d, ci = paired_boot(base_series, series_best[name]) if name != "base" else (0.0, (0.0, 0.0))
        sig = "" if name == "base" else ("да" if (ci[0] > 0 or ci[1] < 0) else "нет")
        out.append({"variant": name, "n*": r["n"],
                    **{f"день{vd}": round(m, 4) for (_, vd), m in zip(FOLDS, r["folds"])},
                    "среднее": round(r["avg"], 4), "Δ к base": f"{d:+.4f}",
                    "95% ДИ": "" if name == "base" else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]", "знач.": sig})
    table = pd.DataFrame(out)
    print("\n" + "=" * 100)
    print(table.to_string(index=False))
    print("=" * 100)
    print("Δ к base: разница среднего NDCG@10 с вариантом base; 95% ДИ: парный бутстреп по выдачам;")
    print("знач. = да, если интервал не включает 0. n* = число итераций с лучшим средним по фолдам.")
    if any(r["n"] == max(cps) for r in rows.values() if r["n"] != "-"):
        print(f"ВНИМАНИЕ: у части вариантов n* = {max(cps)}: можно поднять --max-rounds.")
    table.to_csv(cache / "exp_table.csv", index=False)
    json.dump({"n_star": {k: int(v) for k, v in n_star.items()},
               "avg": {k: float(r["avg"]) for k, r in rows.items()},
               "top3": top}, open(cache / "exp_results.json", "w"), ensure_ascii=False, indent=1)
    print(f"\nтоп-3 для blend: {top}\nтаблица сохранена: {cache / 'exp_table.csv'}, всего {time.time()-t0:.0f}s")


# --------------------------------------------------------------------------- этап make
def run_make(a):
    cache = R.Path(a.cache_dir)
    res_path = cache / "exp_results.json"
    res = json.load(open(res_path)) if res_path.exists() else {"n_star": {}, "top3": []}

    names = a.names or MAKE_NAMES
    expanded = []
    for n in names:
        expanded += (res["top3"] if n == "blend" else [n])
    expanded = list(dict.fromkeys(expanded))
    if not expanded:
        raise SystemExit("нечего собирать: для blend сначала запусти eval")
    unknown = [n for n in expanded if n not in VARIANTS]
    if unknown:
        raise SystemExit(f"неизвестные варианты: {unknown}. Доступны: {list(VARIANTS)}")
    print("собираю:", expanded)

    df = load_action(cache)
    raw = load_raw()
    test = pd.read_pickle(cache / "test_feats.pkl")
    add_grp3(test)
    add_te(df, [test], raw)                                 # train: out-of-fold, test: по всему train
    del raw
    gc.collect()
    tr = df.sort_values("search_id", kind="mergesort").reset_index(drop=True)
    del df

    all_scores = []
    for name in expanded:
        spec = VARIANTS[name]
        feats, cats = variant_setup(spec)
        rounds = int(res["n_star"].get(name, 300) * 1.15)
        s = np.zeros(len(test))
        for seed in a.seeds:
            t1 = time.time()
            model = train_variant(spec, tr, feats, cats, rounds, seed=seed)
            s += model.predict(test[feats])
            print(f"  {name}: seed {seed}, {rounds} итераций, {time.time()-t1:.0f}s")
        all_scores.append(s / len(a.seeds))

    if len(all_scores) == 1:
        final = all_scores[0]
    else:
        final = np.mean([zscore_in_search(test["search_id"], s) for s in all_scores], axis=0)

    tag = "blend" if names == ["blend"] else "_".join(expanded)[:60]
    csv_path = BASE / f"submission_{tag}.csv"
    top_path = BASE / f"submission_{tag}-top10.txt"

    sub = test[["search_id", "item_id"]].copy()
    sub["score"] = final
    sample_path = R.find_file("sample_submission.csv", required=False)
    if sample_path is not None:
        sample = pd.read_csv(sample_path, dtype=str)
    else:
        sample = pd.read_csv(R.find_file("test.csv"), dtype=str, usecols=["search_id", "item_id"])
    out = sample[["search_id", "item_id"]].merge(sub, on=["search_id", "item_id"], how="left")
    assert len(out) == len(sample), "длина не совпала"
    assert np.isfinite(out["score"]).all(), "в score есть NaN/inf"
    out.to_csv(csv_path, index=False)
    print("сохранено:", csv_path, out.shape)

    pack = R.find_file("pack_submission.py", required=False)
    cmd = [sys.executable, str(pack) if pack else "pack_submission.py", str(csv_path),
           "--candidates", str(R.find_file("test.csv")), "--output", str(top_path)]
    if pack is None:
        print("pack_submission.py не найден. Запусти вручную:", " ".join(cmd))
        return
    top_path.unlink(missing_ok=True)                          # упаковщик не перезаписывает файл
    try:
        subprocess.run(cmd, check=True, cwd=BASE)
        print("готово, сдавать этот файл:", top_path)
    except Exception as e:
        print("pack_submission завершился с ошибкой:", e, "\nвручную:", " ".join(cmd))


# --------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?", default=DEFAULT_STAGE, choices=["eval", "make"])
    ap.add_argument("names", nargs="*", help="для make: имена вариантов или blend")
    ap.add_argument("--cache-dir", default=str(BASE / "cache"))
    ap.add_argument("--threads", type=int, default=THREADS)
    ap.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    ap.add_argument("--only", nargs="*", help="для eval: только эти варианты (base считается всегда)")
    ap.add_argument("--force", action="store_true", help="для eval: пересчитать, игнорируя кэш")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42], help="для make")
    a = ap.parse_args()
    THREADS = a.threads

    if a.stage == "eval":
        run_eval(a)
    else:
        run_make(a)
