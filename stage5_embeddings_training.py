from __future__ import annotations
import os, time, json, gc
from typing import List, Tuple, Dict, Optional
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, accuracy_score
from sklearn.linear_model import LogisticRegression

from gensim.models import Word2Vec, FastText
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from gensim.models.keyedvectors import KeyedVectors
from gensim.utils import simple_preprocess

from gensim.scripts.glove2word2vec import glove2word2vec

def load_corpus_with_labels(filepath: str) -> Tuple[List[List[str]], List[str]]:
    texts_tok: List[List[str]] = []
    labels: List[str] = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            txt = rec.get("text_normalized", "")
            cat = rec.get("category", "unknown")
            tokens = simple_preprocess(txt, deacc=False, min_len=2)
            texts_tok.append(tokens)
            labels.append(cat)
    return texts_tok, labels

def eval_word_analogies(kv: KeyedVectors, analogies_path: str) -> float:
    res = kv.evaluate_word_analogies(analogies_path)
    if isinstance(res, (int, float)):
        return float(res)
    if isinstance(res, (tuple, list)) and len(res) >= 1:
        sections = res[0]
        if isinstance(sections, (int, float)):
            return float(sections)
        total_correct = 0
        total_count = 0
        for sec in sections:
            if isinstance(sec, (tuple, list)) and len(sec) >= 3:
                correct = sec[1]
                incorrect = sec[2]
                total_correct += len(correct)
                total_count += len(correct) + len(incorrect)
        if total_count > 0:
            return total_correct / total_count
        if len(res) > 1 and isinstance(res[1], (int, float)):
            return float(res[1])
    return 0.0

def eval_word_pairs(kv: KeyedVectors, pairs_path: str) -> Dict[str, float]:
    valid_lines = []
    with open(pairs_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            w1, w2, sc = parts[0], parts[1], parts[2]
            try:
                float(sc)
            except ValueError:
                continue
            if (w1 in kv) and (w2 in kv):
                valid_lines.append((w1, w2, sc))
    if len(valid_lines) < 2:
        return {"pearson_r": np.nan, "spearman_r": np.nan, "pairs_coverage_pct": 0.0}
    tmp_path = "_tmp_pairs.tsv"
    with open(tmp_path, "w", encoding="utf-8") as f:
        for w1, w2, sc in valid_lines:
            f.write(f"{w1}\t{w2}\t{sc}\n")
    try:
        pearson_spearman = kv.evaluate_word_pairs(tmp_path)
        result = {
            "pearson_r": float(pearson_spearman[0][0]),
            "spearman_r": float(pearson_spearman[1][0]),
            "pairs_coverage_pct": float(pearson_spearman[2]),
        }
    except (ValueError, IndexError):
        result = {"pearson_r": np.nan, "spearman_r": np.nan, "pairs_coverage_pct": 0.0}
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return result

def vocab_coverage(kv: KeyedVectors, tokens: List[List[str]]) -> float:
    total = 0
    in_vocab = 0
    for doc in tokens:
        for w in doc:
            total += 1
            if w in kv:
                in_vocab += 1
    return in_vocab / max(1, total)

def subword_robustness(kv: KeyedVectors, words: List[str]) -> float:
    sims = []
    for w in words:
        if w in kv:
            sims.append(1.0)
            continue
        best_sim = 0.0
        for cut in (2, 3, 4):
            if len(w) > cut:
                stem = w[:-cut]
                if stem in kv:
                    neighbors = kv.most_similar(stem, topn=5)
                    avg_sim = np.mean([kv.similarity(w, neigh[0]) for neigh in neighbors])
                    best_sim = max(best_sim, avg_sim)
        sims.append(best_sim)
    return float(np.mean(sims))

def doc_vectors_from_doc2vec(model: Doc2Vec, docs_tok: List[List[str]]) -> np.ndarray:
    return np.vstack([model.infer_vector(doc) for doc in docs_tok])

def clustering_ari(X: np.ndarray, true_labels: List[str], n_clusters: int) -> float:
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    pred = km.fit_predict(X)
    return float(adjusted_rand_score(true_labels, pred))

def classification_accuracy(X: np.ndarray, y: List[str], test_size=0.2) -> float:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    clf = LogisticRegression(max_iter=200)
    clf.fit(X_train, y_train)
    return float(accuracy_score(y_test, clf.predict(X_test)))

def train_w2v(sentences: List[List[str]], vector_size: int, window: int, min_count: int, sg: int) -> Word2Vec:
    return Word2Vec(sentences=sentences, vector_size=vector_size, window=window,
                    min_count=min_count, sg=sg, workers=os.cpu_count() or 4, epochs=10,
                    negative=10, seed=42)

def train_fasttext_gensim(sentences: List[List[str]], vector_size: int, window: int, min_count: int, sg: int) -> FastText:
    return FastText(sentences=sentences, vector_size=vector_size, window=window,
                    min_count=min_count, sg=sg, workers=os.cpu_count() or 4,
                    epochs=10, min_n=3, max_n=6, bucket=2_000_000, seed=42)

def train_doc2vec(sentences: List[List[str]], vector_size: int, window: int, min_count: int, dm: int) -> Doc2Vec:
    tagged = [TaggedDocument(words=s, tags=[i]) for i, s in enumerate(sentences)]
    model = Doc2Vec(documents=tagged, vector_size=vector_size, window=window,
                    min_count=min_count, dm=dm, workers=os.cpu_count() or 4,
                    epochs=20, seed=42)
    return model

_loaded_glove_model = None

def load_glove_as_keyedvectors(glove_file: str, word2vec_file: Optional[str] = None) -> KeyedVectors:
    global _loaded_glove_model
    if _loaded_glove_model is not None:
        return _loaded_glove_model

    if word2vec_file is None:
        word2vec_file = glove_file + ".word2vec"

    if not os.path.exists(word2vec_file):
        print(f"Конвертирую {glove_file} в {word2vec_file} ...")
        glove2word2vec(glove_file, word2vec_file)
    else:
        print(f"Использую ранее конвертированную модель {word2vec_file}")

    _loaded_glove_model = KeyedVectors.load_word2vec_format(word2vec_file, binary=False)
    return _loaded_glove_model


def load_rusvectores_model(model_path: str, binary: Optional[bool] = None) -> KeyedVectors:
    """
    Загружает русскоязычную модель из RusVectores (Word2Vec/FastText формат).
    Формат определяется автоматически по расширению (.bin/.txt/.vec/.vec.gz).
    """
    from pathlib import Path

    path = Path(model_path)
    suffixes = {s.lower() for s in path.suffixes}

    if binary is None:
        if {".vec", ".txt"} & suffixes:
            binary = False
        elif ".bin" in suffixes:
            binary = True
        else:
            binary = True

    encoding = "utf-8" if not binary else None

    print(f"Загружаю модель RusVectores: {model_path}")
    kv = KeyedVectors.load_word2vec_format(model_path, binary=binary, encoding=encoding)
    print(f"Загружено {len(kv)} слов")
    return kv



def run_experiments(
    corpus_file: str,
    analogies_path: Optional[str] = None,
    word_pairs_path: Optional[str] = None,
    out_csv_word: str = "word_embeddings_metrics.csv",
    out_csv_doc: str = "doc_embeddings_metrics.csv"
):
    sentences, labels = load_corpus_with_labels(corpus_file)
    unique_labels = sorted(set(labels))
    n_classes = len(unique_labels)

    sizes = [100, 200, 300]
    windows = [5, 8, 10]
    min_counts = [5, 10]

    word_rows = []
    doc_rows = []

    probe_words = ["инвестиции", "инвестиций", "компания", "компании", "технология", "технологий"]
    my_glove_file = 'glove.6B/glove.6B.300d.txt'
    save_dir = "trained_models"
    os.makedirs(save_dir, exist_ok=True)

    for vec in sizes:
        for win in windows:
            for mc in min_counts:
                # Word2Vec
                for sg in (0, 1):  # CBOW / Skip-gram
                    t0 = time.time()
                    w2v = train_w2v(sentences, vec, win, mc, sg)
                    train_time = time.time() - t0
                    kv = w2v.wv
                    row = {
                        "model": "Word2Vec",
                        "arch": "CBOW" if sg == 0 else "SkipGram",
                        "dim": vec, "window": win, "min_count": mc,
                        "train_time_s": round(train_time, 2),
                        "vocab_size": len(kv)
                    }
                    if analogies_path and os.path.exists(analogies_path):
                        row["analogies_acc"] = eval_word_analogies(kv, analogies_path)
                    else:
                        row["analogies_acc"] = None
                    if word_pairs_path and os.path.exists(word_pairs_path):
                        pairs = eval_word_pairs(kv, word_pairs_path)
                        row.update({f"pairs_{k}": v for k, v in pairs.items()})
                    else:
                        row.update({"pairs_pearson_r": None, "pairs_spearman_r": None, "pairs_pairs_coverage_pct": None})
                    row["vocab_coverage"] = float(vocab_coverage(kv, sentences))
                    row["subword_robustness"] = 0.0
                    model_name = f"{row['model']}_{row['arch']}_dim{vec}_win{win}_mc{mc}"
                    model_path = os.path.join(save_dir, model_name)
                    if isinstance(kv, KeyedVectors):
                        kv.save(f"{model_path}.kv")
                    if hasattr(w2v, "save"):
                        w2v.save(f"{model_path}.model")
                    word_rows.append(row)
                    del w2v
                    gc.collect()
                # FastText gensim
                for sg in (0, 1):
                    t0 = time.time()
                    ft = train_fasttext_gensim(sentences, vec, win, mc, sg)
                    train_time = time.time() - t0
                    kv = ft.wv
                    row = {
                        "model": "FastText-gensim",
                        "arch": "CBOW" if sg == 0 else "SkipGram",
                        "dim": vec, "window": win, "min_count": mc,
                        "train_time_s": round(train_time, 2),
                        "vocab_size": len(kv)
                    }
                    if analogies_path and os.path.exists(analogies_path):
                        row["analogies_acc"] = eval_word_analogies(kv, analogies_path)
                    else:
                        row["analogies_acc"] = None
                    if word_pairs_path and os.path.exists(word_pairs_path):
                        pairs = eval_word_pairs(kv, word_pairs_path)
                        row.update({f"pairs_{k}": v for k, v in pairs.items()})
                    else:
                        row.update({"pairs_pearson_r": None, "pairs_spearman_r": None, "pairs_pairs_coverage_pct": None})
                    row["vocab_coverage"] = float(vocab_coverage(kv, sentences))
                    row["subword_robustness"] = float(subword_robustness(kv, probe_words))
                    model_name = f"{row['model']}_{row['arch']}_dim{vec}_win{win}_mc{mc}"
                    model_path = os.path.join(save_dir, model_name)
                    if isinstance(kv, KeyedVectors):
                        kv.save(f"{model_path}.kv")
                    if hasattr(ft, "save"):
                        ft.save(f"{model_path}.model")
                    word_rows.append(row)
                    del ft
                    gc.collect()
                # Doc2Vec
                for dm in (1, 0):  # PV-DM / PV-DBOW
                    t0 = time.time()
                    d2v = train_doc2vec(sentences, vec, win, mc, dm)
                    train_time = time.time() - t0
                    X_docs = doc_vectors_from_doc2vec(d2v, sentences)
                    rowd = {
                        "model": "Doc2Vec",
                        "arch": "PV-DM" if dm == 1 else "PV-DBOW",
                        "dim": vec, "window": win, "min_count": mc,
                        "train_time_s": round(train_time, 2),
                        "kmeans_ari": float(clustering_ari(X_docs, labels, n_classes)),
                        "logreg_acc": float(classification_accuracy(X_docs, labels))
                    }
                    model_name = f"{rowd['model']}_{rowd['arch']}_dim{vec}_win{win}_mc{mc}"
                    model_path = os.path.join(save_dir, model_name)
                    d2v.save(f"{model_path}.doc2vec")
                    doc_rows.append(rowd)
                    del d2v, X_docs
                    gc.collect()

    try:
        glove_model = load_glove_as_keyedvectors(my_glove_file)
        row = {
            "model": "GloVe",
            "arch": "pretrained",
            "dim": 300,
            "window": None,
            "min_count": None,
            "train_time_s": 0.0,
            "vocab_size": len(glove_model),
            "analogies_acc": None,
            "pairs_pearson_r": None,
            "pairs_spearman_r": None,
            "pairs_pairs_coverage_pct": None,
            "vocab_coverage": float(vocab_coverage(glove_model, sentences)),
            "subword_robustness": 0.0,
        }
        word_rows.append(row)
    except Exception as e:
        print(f"Ошибка при загрузке GloVe: {e}")

    # --- RusVectores Word2Vec ---
    try:
        rusvec_path = "ruscorpora_upos_skipgram_300_5_2018.vec.gz"
        if os.path.exists(rusvec_path):
            kv_rus = load_rusvectores_model(rusvec_path)
            row = {
                "model": "RusVectores-Word2Vec",
                "arch": "pretrained-skipgram",
                "dim": 300,
                "window": None,
                "min_count": None,
                "train_time_s": 0.0,
                "vocab_size": len(kv_rus),
                "analogies_acc": None,
                "pairs_pearson_r": None,
                "pairs_spearman_r": None,
                "pairs_pairs_coverage_pct": None,
                "vocab_coverage": float(vocab_coverage(kv_rus, sentences)),
                "subword_robustness": 0.0,
            }
            word_rows.append(row)
    except Exception as e:
        print(f"Ошибка при загрузке RusVectores: {e}")


    if word_rows:
        pd.DataFrame(word_rows).to_csv(out_csv_word, index=False)
        print(f"Word embedding results saved to {out_csv_word}")
    if doc_rows:
        pd.DataFrame(doc_rows).to_csv(out_csv_doc, index=False)
        print(f"Doc embedding results saved to {out_csv_doc}")


if __name__ == "__main__":
    CORPUS_FILE = "vedomosti_news_corpus_cleaned_normalized.jsonl"
    ANALOGIES = "questions-words.txt"
    WORD_PAIRS = "wordsim353.tsv"
    run_experiments(CORPUS_FILE, ANALOGIES, WORD_PAIRS)
    my_glove_file = 'glove.6B/glove.6B.300d.txt'
