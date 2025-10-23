import time
import sys
import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
from stage2_classical_vectorizers import load_corpus


def get_matrix_metrics(matrix: spmatrix) -> dict:
    """
    Вычисляет размерность и разреженность матрицы.
    """
    if matrix is None or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        return {"dimensionality": 0, "sparsity": 1.0}
    docs, features = matrix.shape
    sparsity = 1.0 - (matrix.nnz / (docs * features))
    return {"dimensionality": features, "sparsity": sparsity}


def get_memory_mb(obj) -> float:
    """
    Упрощенная оценка памяти объекта в мегабайтах.
    """
    return sys.getsizeof(obj) / (1024 ** 2)


def calculate_semantic_coherence(matrix: spmatrix, labels: np.ndarray, max_docs_per_label: int = 100) -> float:
    """
    Вычисляет семантическую согласованность как среднее косинусное сходство
    внутри документов одной и той же реальной категории.
    """
    unique_labels = np.unique(labels)
    coherence_scores = []
    for label in unique_labels:
        indices = np.where(labels == label)[0]
        if len(indices) > max_docs_per_label:
            indices = np.random.choice(indices, max_docs_per_label, replace=False)
        if len(indices) < 2:
            continue
        sub_matrix = matrix[indices]
        similarity_matrix = cosine_similarity(sub_matrix)
        tril_indices = np.tril_indices_from(similarity_matrix, k=-1)
        if len(tril_indices[0]) > 0:
            coherence_scores.append(np.mean(similarity_matrix[tril_indices]))
    return np.mean(coherence_scores) if coherence_scores else 0.0


def evaluate_vectorizer(vectorizer, corpus: list[str], labels: np.ndarray, method_name: str, ngram_desc: str) -> dict:
    """
    Оценивает один векторизатор по всем метрикам.
    """
    print(f"Оценка: {method_name} ({ngram_desc})...")
    start_time = time.time()
    matrix = vectorizer.fit_transform(corpus)
    end_time = time.time()

    metrics = get_matrix_metrics(matrix)
    metrics['method'] = method_name
    metrics['ngram_range'] = ngram_desc
    metrics['time_s'] = round(end_time - start_time, 4)
    metrics['memory_mb'] = round(get_memory_mb(matrix), 6)
    metrics['semantic_coherence'] = round(calculate_semantic_coherence(matrix, labels), 4)

    return metrics


def run_experiments(corpus: list[str], labels: list[str]):
    """
    Запускает полный цикл экспериментов.
    """
    results = []

    # Преобразуем текстовые категории в числовые метки
    le = LabelEncoder()
    numeric_labels = le.fit_transform(labels)
    print(f"Найдено {len(le.classes_)} уникальных категорий: {list(le.classes_)}")

    ngram_configs = {"uni": (1, 1), "uni+bi": (1, 2), "uni+bi+tri": (1, 3)}

    for ngram_desc, ngram_range in ngram_configs.items():
        # 1. One-Hot Encoding
        ohe_vectorizer = CountVectorizer(ngram_range=ngram_range, binary=True)
        results.append(evaluate_vectorizer(ohe_vectorizer, corpus, numeric_labels, "One-Hot Encoding", ngram_desc))

        # 2. Bag of Words
        bow_vectorizer = CountVectorizer(ngram_range=ngram_range, binary=False)
        results.append(evaluate_vectorizer(bow_vectorizer, corpus, numeric_labels, "Bag of Words", ngram_desc))

        # 3. TF-IDF
        tfidf_vectorizer = TfidfVectorizer(ngram_range=ngram_range, use_idf=True, smooth_idf=True)
        results.append(evaluate_vectorizer(tfidf_vectorizer, corpus, numeric_labels, "TF-IDF", ngram_desc))

    return results


def save_results_to_csv(results: list[dict], filename="vectorization_metrics.csv"):
    """
    Сохраняет результаты в CSV файл.
    """
    if not results:
        print("Нет результатов для сохранения.")
        return
    df = pd.DataFrame(results)
    ordered_columns = ['method', 'ngram_range', 'dimensionality', 'sparsity', 'semantic_coherence', 'time_s',
                       'memory_mb']
    df = df[ordered_columns]
    df.to_csv(filename, index=False)
    print(f"Результаты эксперимента успешно сохранены в файл: {filename}")


if __name__ == "__main__":
    CORPUS_FILE = "vedomosti_news_corpus_cleaned_normalized.jsonl"

    documents, text_labels = load_corpus(CORPUS_FILE)

    if documents:
        experiment_results = run_experiments(documents, text_labels)
        save_results_to_csv(experiment_results)
    else:
        print("Эксперимент не был запущен, так как корпус пуст.")

