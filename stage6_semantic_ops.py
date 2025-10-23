from __future__ import annotations
import os
import json
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import pandas as pd
import logging
import glob

try:
    import pymorphy2
    MORPH = pymorphy2.MorphAnalyzer()
except Exception:
    MORPH = None

from gensim.models.keyedvectors import KeyedVectors
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

_POS_TO_UPOS = {
    "NOUN": "NOUN",
    "VERB": "VERB",
    "INFN": "VERB",
    "ADJF": "ADJ",
    "ADJS": "ADJ",
    "COMP": "ADJ",
    "PRTF": "VERB",
    "PRTS": "VERB",
    "GRND": "VERB",
    "NUMR": "NUM",
    "ADVB": "ADV",
    "NPRO": "PRON",
    "PRED": "VERB",
    "CONJ": "CONJ",
    "PRCL": "PART",
    "INTJ": "INTJ",
}

def get_vocab_token(kv: KeyedVectors, raw_word: str) -> Optional[str]:
    if raw_word is None:
        return None
    cand = raw_word.strip()
    if not cand:
        return None

    low = cand.lower()
    if low in kv.key_to_index:
        return low

    lemma = None
    upos = None
    if MORPH is not None:
        try:
            p = MORPH.parse(low)[0]
            lemma = p.normal_form
            pos = getattr(p.tag, "POS", None)
            if pos:
                upos = _POS_TO_UPOS.get(pos, None)
        except Exception:
            lemma = None

    if lemma:
        if lemma in kv.key_to_index:
            return lemma
    if lemma and upos:
        candidate = f"{lemma}_{upos}"
        if candidate in kv.key_to_index:
            return candidate
        candidate2 = f"{lemma}_{upos.lower()}"
        if candidate2 in kv.key_to_index:
            return candidate2

    if lemma:
        candidate3 = f"{lemma}_{upos}".upper() if upos else None
        if candidate3 and candidate3 in kv.key_to_index:
            return candidate3

    if low in kv.key_to_index:
        return low
    if cand in kv.key_to_index:
        return cand

    return None

# ---------------------- Utilities ----------------------


def safe_makedirs(path: str):
    if not path:
        return
    os.makedirs(path, exist_ok=True)


def to_serializable(obj: Any):
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64, np.integer)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def normalize_word(word: str) -> str:
    if not isinstance(word, str):
        return word
    w = word.strip()
    if not w:
        return w
    w = w.lower()
    if MORPH is not None:
        try:
            parsed = MORPH.parse(w)
            if parsed:
                w = parsed[0].normal_form
        except Exception:
            pass
    return w


# ---------------------- Loading models ----------------------


def load_kv(path: str, binary: Optional[bool] = None) -> KeyedVectors:
    """
    Универсальная загрузка KeyedVectors / извлечение из сохранённых моделей
    """
    logging.info(f"Loading model from: {path}")

    try:
        if path.endswith(".kv") or path.endswith(".model"):
            try:
                from gensim.models import Word2Vec, FastText, Doc2Vec  # local import for safety
                try:
                    model_obj = Word2Vec.load(path)
                except Exception:
                    try:
                        model_obj = FastText.load(path)
                    except Exception:
                        try:
                            model_obj = Doc2Vec.load(path)
                        except Exception:
                            model_obj = KeyedVectors.load(path, mmap='r')
            except Exception:
                model_obj = KeyedVectors.load(path, mmap='r')
        else:
            if binary is None:
                binary = path.endswith(".bin") or path.endswith(".bin.gz")
            try:
                model_obj = KeyedVectors.load_word2vec_format(path, binary=binary, unicode_errors='ignore')
            except Exception as e_w2v:
                logging.warning(f"load_word2vec_format failed: {e_w2v}. Trying no_header=True (GloVe-like).")
                model_obj = KeyedVectors.load_word2vec_format(path, binary=False, no_header=True, unicode_errors='ignore')
    except Exception as e:
        logging.error(f"Failed to load model from {path}: {e}")
        raise

    if hasattr(model_obj, "wv"):
        kv = model_obj.wv
    elif isinstance(model_obj, KeyedVectors) or hasattr(model_obj, "key_to_index"):
        kv = model_obj
    else:
        raise ValueError(f"Loaded object from {path} has unsupported type: {type(model_obj)}")

    if not hasattr(kv, "key_to_index"):
        raise ValueError("Loaded object does not expose key_to_index. Can't proceed.")

    logging.info(f"Loaded KeyedVectors with vocab size: {len(kv)}")
    return kv



# ---------------------- 6.1 Cosine similarity & distributions ----------------------


def cosine_sim(kv: KeyedVectors, w1: str, w2: str) -> Optional[float]:
    t1 = get_vocab_token(kv, w1)
    t2 = get_vocab_token(kv, w2)
    if t1 is None or t2 is None:
        return None
    v1 = kv[t1]
    v2 = kv[t2]
    v1 = v1 / (np.linalg.norm(v1) + 1e-12)
    v2 = v2 / (np.linalg.norm(v2) + 1e-12)
    return float(np.dot(v1, v2))



def similarity_matrix(kv: KeyedVectors, words: List[str]) -> Tuple[np.ndarray, List[str]]:
    present = []
    for w in words:
        wn = normalize_word(w)
        if wn in kv.key_to_index:
            present.append(wn)
    if not present:
        return np.zeros((0, 0)), []
    X = np.vstack([kv[w] for w in present])
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    sim = cosine_similarity(X)
    return sim, present


def sample_distance_distribution(kv: KeyedVectors, words: List[str], max_pairs: int = 5000, rng_seed: int = 42) -> np.ndarray:
    present = [normalize_word(w) for w in words if normalize_word(w) in kv.key_to_index]
    present = list(dict.fromkeys(present))
    n = len(present)
    if n < 2:
        return np.array([])
    total_pairs = n * (n - 1) // 2
    if total_pairs <= max_pairs:
        pairs_idx = []
        for i in range(n):
            for j in range(i + 1, n):
                pairs_idx.append((i, j))
    else:
        rng = np.random.default_rng(rng_seed)
        pairs_idx = set()
        while len(pairs_idx) < max_pairs:
            i = int(rng.integers(0, n))
            j = int(rng.integers(0, n))
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            pairs_idx.add((a, b))
        pairs_idx = list(pairs_idx)
    sims = []
    for i, j in pairs_idx:
        a = present[i]
        b = present[j]
        s = cosine_sim(kv, a, b)
        if s is not None:
            sims.append(s)
    return np.array(sims)


def plot_similarity_heatmap(sim: np.ndarray, labels: List[str], out_path: Optional[str] = None, title: str = "Similarity heatmap"):
    if sim.size == 0:
        logging.info("Empty similarity matrix — nothing to plot.")
        return
    plt.figure(figsize=(10, 8))
    im = plt.imshow(sim, cmap="viridis", vmin=-1.0, vmax=1.0)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    ticks = np.arange(len(labels))
    plt.xticks(ticks, labels, rotation=90, fontsize=8)
    plt.yticks(ticks, labels, fontsize=8)
    plt.title(title)
    plt.tight_layout()
    if out_path:
        safe_makedirs(os.path.dirname(out_path) or ".")
        plt.savefig(out_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_hist(sim_values: np.ndarray, out_path: Optional[str] = None, title: str = "Cosine similarity distribution"):
    if sim_values.size == 0:
        logging.info("No data for histogram.")
        return
    plt.figure(figsize=(8, 5))
    plt.hist(sim_values, bins=40)
    plt.title(title)
    plt.xlabel("cosine similarity")
    plt.ylabel("count")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    if out_path:
        safe_makedirs(os.path.dirname(out_path) or ".")
        plt.savefig(out_path, dpi=150)
        plt.close()
    else:
        plt.show()


# ---------------------- 6.2 Vector arithmetic & analogies ----------------------


def vector_arithmetic(kv: KeyedVectors, positive: List[str], negative: List[str], topn: int = 10) -> List[Tuple[str, float]]:
    pos_norm = [get_vocab_token(kv, w) for w in positive]
    pos_norm = [t for t in pos_norm if t is not None]
    neg_norm = [get_vocab_token(kv, w) for w in negative]
    neg_norm = [t for t in neg_norm if t is not None]
    if not pos_norm:
        logging.warning("No positive words found in model vocabulary for arithmetic.")
        return []
    # Use gensim most_similar — it handles normalization internally
    try:
        res = kv.most_similar(positive=pos_norm, negative=neg_norm, topn=topn)
        return [(w, float(score)) for w, score in res]
    except Exception as e:
        logging.error(f"Error during vector_arithmetic: {e}")
        return []


def evaluate_custom_analogies(kv: KeyedVectors, tasks: Dict[str, List[Tuple[str, str, str, str]]], topn: int = 1) -> pd.DataFrame:
    rows = []
    for cat, quadruples in tasks.items():
        correct = 0
        total = 0
        for a, b, c, d_true in quadruples:
            an, bn, cn, dn = normalize_word(a), normalize_word(b), normalize_word(c), normalize_word(d_true)
            if any(w not in kv.key_to_index for w in (an, bn, cn, dn)):
                logging.debug(f"Skipping analogy ({a},{b},{c},{d_true}) — some words not in vocab.")
                continue
            total += 1
            try:
                preds = kv.most_similar(positive=[bn, cn], negative=[an], topn=topn)
                predicted_words = [p[0] for p in preds]
                if dn in predicted_words:
                    correct += 1
            except Exception as e:
                logging.warning(f"Analogy evaluation error for ({a},{b},{c},{d_true}): {e}")
        acc = correct / total if total > 0 else float("nan")
        rows.append({"category": cat, "total": int(total), "correct": int(correct), "accuracy_topn": acc})
    return pd.DataFrame(rows)


# ---------------------- 6.3 Semantic axes & bias ----------------------


def projection_on_axis(kv: KeyedVectors, words: List[str], axis: Tuple[str, str]) -> pd.DataFrame:
    pos, neg = axis
    posn, negn = normalize_word(pos), normalize_word(neg)
    if posn not in kv.key_to_index or negn not in kv.key_to_index:
        logging.warning(f"Axis endpoints '{pos}' or '{neg}' not in vocabulary.")
        return pd.DataFrame(columns=["word", "projection"])
    axis_vec = kv[posn] - kv[negn]
    axis_vec = axis_vec / (np.linalg.norm(axis_vec) + 1e-12)
    rows = []
    for w in words:
        wn = normalize_word(w)
        if wn in kv.key_to_index:
            vec = kv[wn]
            proj = float(np.dot(vec / (np.linalg.norm(vec) + 1e-12), axis_vec))
            rows.append({"word": wn, "projection": proj})
    df = pd.DataFrame(rows).sort_values("projection", ascending=False)
    return df


def plot_axis_projections(df_proj: pd.DataFrame, out_path: Optional[str] = None, title: str = "Projections on semantic axis", top_k: int = 20):
    if df_proj.empty:
        logging.info("No data for axis projections.")
        return
    top_df = pd.concat([df_proj.head(top_k), df_proj.tail(top_k)])
    plt.figure(figsize=(10, 7))
    colors = ["green" if x > 0 else "red" for x in top_df["projection"]]
    plt.barh(top_df["word"], top_df["projection"])
    plt.title(title)
    plt.xlabel("projection value")
    plt.tight_layout()
    if out_path:
        safe_makedirs(os.path.dirname(out_path) or ".")
        plt.savefig(out_path, dpi=150)
        plt.close()
    else:
        plt.show()


# ---------------------- 6.4 Nearest neighbors & coherence ----------------------


def nearest_neighbors(kv: KeyedVectors, query_words: List[str], topn: int = 10) -> Dict[str, List[Tuple[str, float]]]:
    result = {}
    for w in query_words:
        wn = normalize_word(w)
        if wn in kv.key_to_index:
            try:
                res = kv.most_similar(positive=[wn], topn=topn)
                result[wn] = [(r[0], float(r[1])) for r in res]
            except Exception as e:
                logging.warning(f"Error finding neighbors for '{wn}': {e}")
                result[wn] = []
        else:
            result[wn] = []
    return result


def semantic_coherence_of_neighbors(kv: KeyedVectors, neighbors: Dict[str, List[Tuple[str, float]]]) -> pd.DataFrame:
    rows = []
    for w, neigh in neighbors.items():
        if not neigh:
            rows.append({"word": w, "neighbors": 0, "coherence": float("nan")})
            continue
        words = [n[0] for n in neigh if n[0] in kv.key_to_index]
        if len(words) < 2:
            rows.append({"word": w, "neighbors": len(words), "coherence": float("nan")})
            continue
        vecs = np.vstack([kv[v] for v in words])
        vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)
        sim = cosine_similarity(vecs)
        tril = sim[np.tril_indices(len(words), k=-1)]
        rows.append({"word": w, "neighbors": len(words), "coherence": float(np.mean(tril)) if tril.size else float("nan")})
    return pd.DataFrame(rows)


# ---------------------- Default test lists ----------------------


def default_test_words_ru() -> List[str]:
    return [
        "москва", "россия", "франция", "париж", "германия", "берлин",
        "мужчина", "женщина", "король", "королева", "хороший", "лучше",
        "плохой", "хуже", "писать", "написал", "делать", "сделал",
        "инвестиции", "компания", "рынок", "технологии", "наука", "медицина"
    ]


def default_analogies_ru() -> Dict[str, List[Tuple[str, str, str, str]]]:
    return {
        "capital": [
            ("россия", "москва", "франция", "париж"),
            ("германия", "берлин", "франция", "париж"),
        ],
        "gender": [
            ("мужчина", "женщина", "король", "королева"),
        ],
        "comparative": [
            ("хороший", "лучше", "плохой", "хуже"),
        ],
        "morphology": [
            ("делать", "сделал", "писать", "написал"),
        ],
    }


def default_axes_ru() -> Dict[str, Tuple[str, str]]:
    return {
        "gender_axis": ("мужчина", "женщина"),
        "evaluation_axis": ("хороший", "плохой"),
        "power_axis": ("король", "крестьянин"),
    }


def words_coverage_report(kv: KeyedVectors, words: List[str]) -> Dict[str, Any]:
    present = []
    missing = []
    for w in words:
        wn = normalize_word(w)
        if wn in kv.key_to_index:
            present.append(wn)
        else:
            missing.append(wn)
    return {"total": len(words), "present": len(present), "missing": len(missing), "missing_words": missing, "present_words": present}


def run_stage6(
    model_path: str,
    out_dir: str = "stage6_outputs",
    words_list: Optional[List[str]] = None,
    analogies: Optional[Dict[str, List[Tuple[str, str, str, str]]]] = None,
    axes: Optional[Dict[str, Tuple[str, str]]] = None,
    hist_pairs_sample: int = 5000,
):
    safe_makedirs(out_dir)

    kv = load_kv(model_path)

    if words_list is None:
        words_list = default_test_words_ru()
    if analogies is None:
        analogies = default_analogies_ru()
    if axes is None:
        axes = default_axes_ru()

    coverage = words_coverage_report(kv, words_list)
    logging.info(f"Words coverage: {coverage['present']}/{coverage['total']} present, {coverage['missing']} missing.")
    with open(os.path.join(out_dir, "coverage_report.json"), "w", encoding="utf-8") as f:
        json.dump(coverage, f, ensure_ascii=False, indent=2)

    if coverage["present"] == 0:
        logging.error("Ни одно из тестовых слов не найдено в модели. Проверьте предобработку слов и словарь модели (lowercasing/lemmatization).")
        print("Рекомендации:\n - Попробуйте лемматизировать слова при генерации модели и при подготовке тестовых слов.\n - Убедитесь, что модель обучена на тех же токенах (lowercased / cased / lemmatized).")
        return

    sim_vals = sample_distance_distribution(kv, words_list, max_pairs=hist_pairs_sample)
    plot_hist(sim_vals, os.path.join(out_dir, "similarity_hist.png"), "Cosine similarity distribution (sample)")
    sim_mat, present = similarity_matrix(kv, words_list)
    plot_similarity_heatmap(sim_mat, present, os.path.join(out_dir, "similarity_heatmap.png"), "Similarity heatmap (test words)")
    if sim_mat.size:
        df_sim = pd.DataFrame(sim_mat, index=present, columns=present)
        df_sim.to_csv(os.path.join(out_dir, "similarity_matrix.csv"))

    arith_example = vector_arithmetic(kv, positive=["король", "женщина"], negative=["мужчина"], topn=10)
    with open(os.path.join(out_dir, "vector_arithmetic_example.json"), "w", encoding="utf-8") as f:
        json.dump({"query": "король - мужчина + женщина", "results": [[w, float(s)] for w, s in arith_example]}, f, ensure_ascii=False, indent=2)

    analogies_df = evaluate_custom_analogies(kv, analogies, topn=1)
    analogies_df.to_csv(os.path.join(out_dir, "analogies_scores.csv"), index=False)

    for axis_name, axis_pair in axes.items():
        df_proj = projection_on_axis(kv, words_list, axis_pair)
        df_proj.to_csv(os.path.join(out_dir, f"{axis_name}_projections.csv"), index=False)
        plot_axis_projections(df_proj, os.path.join(out_dir, f"{axis_name}_projections.png"), f"Projections on {axis_name}", top_k=15)

    neighbors = nearest_neighbors(kv, words_list, topn=10)
    neighbors_serializable = {w: [{"word": n[0], "score": float(n[1])} for n in neigh] for w, neigh in neighbors.items()}
    with open(os.path.join(out_dir, "nearest_neighbors.json"), "w", encoding="utf-8") as f:
        json.dump(neighbors_serializable, f, ensure_ascii=False, indent=2)

    coh_df = semantic_coherence_of_neighbors(kv, neighbors)
    coh_df.to_csv(os.path.join(out_dir, "neighbors_coherence.csv"), index=False)

    logging.info(f"Done. Results saved to: {out_dir}")
    print(f"Done. Results saved to: {out_dir}")
    summary = {
        "coverage": coverage,
        "num_similarity_samples": int(sim_vals.size),
        "analogy_eval_rows": int(len(analogies_df))
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

WORD_CSV = "word_embeddings_metrics.csv"
DOC_CSV = "doc_embeddings_metrics.csv"
TRAINED_DIR = "trained_models"

def choose_best_word_model(word_csv=WORD_CSV):
    df = pd.read_csv(word_csv)
    df_sorted = df.sort_values(["vocab_coverage", "subword_robustness", "train_time_s"],
                               ascending=[False, False, True])
    best = df_sorted.iloc[0].to_dict()
    return best

def find_model_file_for_row(row, trained_dir=TRAINED_DIR):
    model = str(row.get("model", ""))
    arch = str(row.get("arch", ""))
    dim = str(int(row.get("dim", 0))) if not pd.isna(row.get("dim")) else ""
    candidates = []
    search_pattern = f"*{model.replace(' ', '')}*{arch.replace(' ', '')}*{dim}*"
    for ext in ("*.model", "*.kv", "*.bin", "*.vec", "*.vec.gz", "*.txt"):
        candidates.extend(glob.glob(os.path.join(trained_dir, search_pattern + ext)))
    if not candidates:
        for ext in ("*.model", "*.kv", "*.bin", "*.vec", "*.vec.gz", "*.txt"):
            candidates.extend(glob.glob(os.path.join(trained_dir, f"*{model.replace(' ', '')}*{ext}")))
    return candidates[0] if candidates else None

def main():
    best = choose_best_word_model()
    print("Best word-level model (from CSV):")
    print(best)
    model_file = find_model_file_for_row(best)
    if model_file is None:
        print("Не удалось найти файл обученной модели в", TRAINED_DIR)
        return
    print("Found model file:", model_file)
    out_dir = os.path.join("stage6_outputs", os.path.splitext(os.path.basename(model_file))[0])
    run_stage6(model_path=model_file, out_dir=out_dir)
    print("Stage 6 finished for", model_file)

if __name__ == "__main__":
    main()