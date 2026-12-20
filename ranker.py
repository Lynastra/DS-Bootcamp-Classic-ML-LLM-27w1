#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Avito Boostcamp: ранжирование объявлений (LightGBM lambdarank).
Локальный запуск, экономный по памяти.

Этапы (каждый можно запускать отдельно, промежуточные результаты лежат в cache/):
    python ranker.py prep      # скачать данные, посчитать признаки кусками, сохранить в cache/
    python ranker.py val       # обучение на днях 0-3, проверка на дне 4, подбор числа итераций
    python ranker.py submit    # обучение на днях 0-4, предсказание test, submission.csv
    python ranker.py all       # всё подряд

Файлы train.csv, test.csv (можно и .csv.gz) и pack_submission.py лежат в папке проекта.
sample_submission.csv необязателен: если его нет, пары берутся из test.csv.
Из PyCharm: просто нажми Run, аргументы не нужны. Какой этап запускать, задаёт
DEFAULT_STAGE ниже ("all", "prep", "val" или "submit").

Нужно: pip install pandas numpy lightgbm
"""
import argparse
import gc
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent      # папка со скриптом: data/ и cache/ создаются рядом
DEFAULT_STAGE = "all"                        # что запускать при Run без аргументов
THREADS = 6                                  # Ryzen 5 5560U: 6 физических ядер


# Ровно те 41 признак, на которых получилось 0.27897 на val
FEATURES = [
    "pctr", "price", "item_age_days", "category", "location_id",
    "user_known", "user_history_present", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
    "query_len", "title_len", "n_common_tokens", "jaccard", "query_token_share",
    "query_in_title",
    "n_items_in_search", "price_rank", "price_rel_median", "price_rel_min",
    "pctr_rank", "pctr_rel_max", "age_rank", "age_rel_median",
    "log_user_views", "log_user_logcat_views", "log_user_item_views",
    "user_item_hours_clean", "user_logcat_hours_clean",
    "log_user_item_hours", "log_user_logcat_hours",
    "has_user_item_view", "has_logcat_history",
    "is_user_item_hours_nan", "is_price_vs_median_nan", "log_price",
]
CAT = ["category", "location_id"]
ID_COLS = ["search_id", "item_id", "day"]
TARGET_MAP = {0: 0, 1: 1, 3: 2}   # вместе с label_gain=[0, 1, 3] даёт веса 0 / 1 / 3
N_CHUNKS = 6                       # на скольких кусках (по search_id) считать признаки

PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [10],
    "label_gain": [0, 1, 3],
    "lambdarank_truncation_level": 10,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "feature_fraction": 0.8,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "seed": 42,
    "verbose": -1,
}


# --------------------------------------------------------------------------- данные
def find_file(name: str, required: bool = True):
    """Ищет файл в папке проекта, затем в data/. Для 'train.csv' подойдёт и 'train.csv.gz'."""
    for folder in (BASE, BASE / "data"):
        for suffix in ("", ".gz"):
            p = folder / (name + suffix)
            if p.exists() and p.stat().st_size > 0:
                return p
    if required:
        raise FileNotFoundError(f"Не нашла {name} ни в {BASE}, ни в {BASE / 'data'}")
    return None


# --------------------------------------------------------------------------- метрика
def ndcg_per_search(df: pd.DataFrame, score_col="score", k=10) -> pd.Series:
    """NDCG@k по каждой выдаче с target>0. Ничьи: выше item_id с меньшим значением."""
    d = df[["search_id", "item_id", "target", score_col]].sort_values(
        ["search_id", score_col, "item_id"], ascending=[True, False, True], kind="mergesort")
    pos = d.groupby("search_id").cumcount() + 1
    top = d[pos <= k]
    dcg = (top["target"] / np.log2(pos[pos <= k] + 1)).groupby(top["search_id"]).sum()

    di = df[["search_id", "target"]].sort_values(
        ["search_id", "target"], ascending=[True, False], kind="mergesort")
    pi = di.groupby("search_id").cumcount() + 1
    ti = di[pi <= k]
    idcg = (ti["target"] / np.log2(pi[pi <= k] + 1)).groupby(ti["search_id"]).sum()

    valid = idcg[idcg > 0].index
    return (dcg.reindex(valid).fillna(0.0) / idcg.loc[valid])


def mean_ndcg(df, score_col="score", k=10) -> float:
    return float(ndcg_per_search(df, score_col, k).mean())


# --------------------------------------------------------------------------- признаки
_TOKEN_RE = re.compile(r"[a-zA-Zа-яА-Я0-9]+")


def _tokens(s: str) -> set:
    return {t.lower() for t in _TOKEN_RE.findall(s)}


def add_text_features(d: pd.DataFrame) -> None:
    """Те же признаки, что раньше, но считаются по уникальным парам (query, title): в разы быстрее."""
    q = d["query"].fillna("").astype(str).to_numpy()
    t = d["title"].fillna("").astype(str).to_numpy()
    keys = pd.DataFrame({"q": q, "t": t})
    pairs = keys.drop_duplicates().reset_index(drop=True)

    n_common, jac, q_share, q_in = [], [], [], []
    for qs, ts in zip(pairs["q"], pairs["t"]):
        qset, tset = _tokens(qs), _tokens(ts)
        common, union = qset & tset, qset | tset
        n_common.append(len(common))
        jac.append(len(common) / len(union) if union else 0.0)
        q_share.append(len(common) / len(qset) if qset else 0.0)
        q_in.append(1 if (qs and qs.lower() in ts.lower()) else 0)
    pairs["query_len"] = pairs["q"].str.len()
    pairs["title_len"] = pairs["t"].str.len()
    pairs["n_common_tokens"] = n_common
    pairs["jaccard"] = jac
    pairs["query_token_share"] = q_share
    pairs["query_in_title"] = q_in

    m = keys.merge(pairs, on=["q", "t"], how="left")     # порядок строк сохраняется
    assert len(m) == len(d)
    for c in ["query_len", "title_len", "n_common_tokens", "jaccard",
              "query_token_share", "query_in_title"]:
        d[c] = m[c].to_numpy()


def add_group_features(d: pd.DataFrame) -> None:
    g = d.groupby("search_id")
    d["n_items_in_search"] = g["item_id"].transform("size")
    d["price_rank"] = g["price"].rank(method="average")
    d["price_rel_median"] = d["price"] / g["price"].transform("median")
    d["price_rel_min"] = d["price"] / g["price"].transform("min")
    d["pctr_rank"] = g["pctr"].rank(method="average")
    d["pctr_rel_max"] = d["pctr"] / g["pctr"].transform("max")
    d["age_rank"] = g["item_age_days"].rank(method="average")
    d["age_rel_median"] = d["item_age_days"] / g["item_age_days"].transform("median")

    d["log_user_views"] = np.log1p(d["user_views_7d"].fillna(0).clip(lower=0))
    d["log_user_logcat_views"] = np.log1p(d["user_logcat_views_7d"].fillna(0).clip(lower=0))
    d["log_user_item_views"] = np.log1p(d["user_item_views_7d"].fillna(0).clip(lower=0))
    d["user_item_hours_clean"] = d["user_item_hours_since_view"].fillna(99999)
    d["user_logcat_hours_clean"] = d["user_logcat_hours_since_view"].fillna(99999)
    d["log_user_item_hours"] = np.log1p(d["user_item_hours_clean"])
    d["log_user_logcat_hours"] = np.log1p(d["user_logcat_hours_clean"])


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    """d должен содержать ВСЕ строки каждой выдачи (групповые признаки считаются внутри выдачи)."""
    add_text_features(d)
    add_group_features(d)
    d["has_user_item_view"] = (d["user_item_views_7d"].fillna(0) > 0).astype(int)
    d["has_logcat_history"] = (d["user_logcat_views_7d"].fillna(0) > 0).astype(int)
    d["is_user_item_hours_nan"] = d["user_item_hours_since_view"].isna().astype(int)
    d["is_price_vs_median_nan"] = d["price_vs_user_logcat_median_7d"].isna().astype(int)
    d["log_price"] = np.log1p(d["price"].clip(lower=0))
    return d


def slim(d: pd.DataFrame, extra: list) -> pd.DataFrame:
    keep = list(dict.fromkeys(extra + FEATURES))
    d = d[keep].copy()
    f64 = [c for c in d.columns if d[c].dtype == "float64"]
    return d.astype({c: "float32" for c in f64})


# --------------------------------------------------------------------------- этап prep
def stage_prep(a):
    cache = Path(a.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    train_path, test_path = find_file("train.csv"), find_file("test.csv")
    print("беру данные:", train_path, "|", test_path)

    # --- test: все строки (предсказывать надо для каждой пары)
    t0 = time.time()
    test = pd.read_csv(test_path)
    test = slim(build_features(test), ["search_id", "item_id"])
    test.to_pickle(cache / "test_feats.pkl")
    print(f"test: {test.shape}, {time.time()-t0:.0f}s")
    del test
    gc.collect()

    # --- train: кусками по search_id, оставляем только выдачи с действием
    #     (остальные не дают градиента lambdarank и не входят в метрику)
    t0 = time.time()
    train = pd.read_csv(train_path)
    print("train raw:", train.shape)
    chunk = pd.factorize(train["search_id"])[0] % N_CHUNKS
    parts = []
    for k in range(N_CHUNKS):
        part = build_features(train.loc[chunk == k].copy())
        has = part.groupby("search_id")["target"].transform("max") > 0
        part = part[has].copy()
        part["y"] = part["target"].map(TARGET_MAP).astype("int8")
        parts.append(slim(part, ID_COLS + ["target", "y"]))
        del part
        gc.collect()
        print(f"  chunk {k+1}/{N_CHUNKS} готов, {time.time()-t0:.0f}s")
    del train
    gc.collect()
    d = pd.concat(parts, ignore_index=True)
    d.to_pickle(cache / "train_action.pkl")
    print(f"train (только выдачи с действием): {d.shape}, "
          f"выдач: {d['search_id'].nunique()}, {time.time()-t0:.0f}s")


# --------------------------------------------------------------------------- обучение
def make_ds(df: pd.DataFrame, reference=None):
    d = df.sort_values("search_id", kind="mergesort").reset_index(drop=True)
    groups = d.groupby("search_id", sort=False).size().to_numpy()
    ds = lgb.Dataset(d[FEATURES], label=d["y"], group=groups,
                     categorical_feature=CAT, reference=reference, free_raw_data=False)
    return ds, d


def stage_val(a):
    cache = Path(a.cache_dir)
    df = pd.read_pickle(cache / "train_action.pkl")
    tr, va = df[df["day"] < 4], df[df["day"] == 4]
    print(f"train дни 0-3: {tr.shape}, val день 4: {va.shape} "
          f"(выдач в val: {va['search_id'].nunique()})")

    tr_ds, _ = make_ds(tr)
    va_ds, va_sorted = make_ds(va, reference=tr_ds)

    va_sorted["score"] = va_sorted["pctr"]
    print(f"baseline pctr: {mean_ndcg(va_sorted):.5f}  (ожидаем ~0.26356)")

    params = {**PARAMS, "num_threads": a.threads}
    t0 = time.time()
    model = lgb.train(params, tr_ds, num_boost_round=a.val_rounds,
                      valid_sets=[va_ds], valid_names=["valid"],
                      callbacks=[lgb.log_evaluation(50)])
    print(f"обучение: {time.time()-t0:.0f}s")

    best_n, best = None, -1.0
    for n in [50, 100, 150, 200, 250, 300, 400, 500, 600]:
        if n > a.val_rounds:
            break
        va_sorted["score"] = model.predict(va_sorted[FEATURES], num_iteration=n)
        s = mean_ndcg(va_sorted)
        print(f"iter={n:4d}: mean NDCG@10 = {s:.5f}")
        if s > best:
            best_n, best = n, s
    print(f"[best] iter={best_n}, NDCG@10={best:.5f}")
    json.dump({"best_iter": best_n, "ndcg": best}, open(cache / "best_iter.json", "w"))
    model.save_model(str(cache / "lgbm_val.txt"))


def stage_submit(a):
    cache = Path(a.cache_dir)
    df = pd.read_pickle(cache / "train_action.pkl")     # дни 0-4
    test = pd.read_pickle(cache / "test_feats.pkl")

    if a.rounds:
        rounds = a.rounds
    elif (cache / "best_iter.json").exists():
        rounds = int(json.load(open(cache / "best_iter.json"))["best_iter"] * 1.15)
    else:
        rounds = 230
    print(f"обучаю на всём train: {df.shape}, раундов: {rounds}, сидов: {len(a.seeds)}")

    ds, _ = make_ds(df)
    scores = np.zeros(len(test))
    for s in a.seeds:
        p = {**PARAMS, "num_threads": a.threads, "seed": s,
             "bagging_seed": s, "feature_fraction_seed": s}
        t0 = time.time()
        m = lgb.train(p, ds, num_boost_round=rounds, callbacks=[lgb.log_evaluation(50)])
        scores += m.predict(test[FEATURES])
        print(f"  seed {s}: {time.time()-t0:.0f}s")
    scores /= len(a.seeds)

    sub = test[["search_id", "item_id"]].copy()
    sub["score"] = scores
    sample_path = find_file("sample_submission.csv", required=False)
    if sample_path is not None:
        sample = pd.read_csv(sample_path, dtype=str)
    else:
        print("sample_submission.csv не найден, беру пары из test.csv")
        sample = pd.read_csv(find_file("test.csv"), dtype=str, usecols=["search_id", "item_id"])
    out = sample[["search_id", "item_id"]].merge(sub, on=["search_id", "item_id"], how="left")
    assert len(out) == len(sample), "длина не совпала с sample_submission"
    assert np.isfinite(out["score"]).all(), "в score есть NaN/inf"
    out.to_csv(BASE / "submission.csv", index=False)
    print("сохранено:", BASE / "submission.csv", out.shape)

    pack = find_file("pack_submission.py", required=False)
    test_path = find_file("test.csv")
    cmd = [sys.executable, str(pack) if pack else "pack_submission.py", "submission.csv",
           "--candidates", str(test_path), "--output", "submission-top10.txt"]
    if pack is None:
        print("pack_submission.py не найден. Запусти вручную:", " ".join(cmd))
    else:
        (BASE / "submission-top10.txt").unlink(missing_ok=True)   # pack_submission не перезаписывает файл
        try:
            subprocess.run(cmd, check=True, cwd=BASE)
            print("готово:", BASE / "submission-top10.txt")
        except Exception as e:
            print("pack_submission завершился с ошибкой:", e)
            print("запусти вручную из папки проекта:", " ".join(cmd))


# --------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?", default=DEFAULT_STAGE,
                    choices=["prep", "val", "submit", "all"])
    ap.add_argument("--cache-dir", default=str(BASE / "cache"))
    ap.add_argument("--threads", type=int, default=THREADS)
    ap.add_argument("--val-rounds", type=int, default=400)
    ap.add_argument("--rounds", type=int, default=0, help="для submit; 0 = best_iter*1.15")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    a = ap.parse_args()

    if a.stage in ("prep", "all"):
        stage_prep(a)
    if a.stage in ("val", "all"):
        stage_val(a)
    if a.stage in ("submit", "all"):
        stage_submit(a)
