from __future__ import annotations
from typing import Optional, Sequence, Tuple, Dict, List
import os
import numpy as np
from scipy.sparse import spmatrix, issparse
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import umap


# --- 1. Фит LSA (TruncatedSVD) и получение эмбеддингов документов ---
def fit_lsa(
        X: spmatrix,
        n_components: int,
        algorithm: str = "randomized",
        n_iter: int = 10,
        random_state: Optional[int] = 42,
) -> Tuple[TruncatedSVD, np.ndarray]:
    """
    Обучает TruncatedSVD (LSA) и возвращает модель и эмбеддинги документов.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm=algorithm,
        n_iter=n_iter,
        random_state=random_state,
    )
    doc_embeddings = svd.fit_transform(X)
    return svd, doc_embeddings


# --- 2. Подбор числа компонент по целевой доле дисперсии ---
def choose_n_components_by_variance(
        X: spmatrix,
        target_variance: float = 0.9,
        max_components: int = 512,
        random_state: Optional[int] = 42,
) -> Tuple[int, np.ndarray]:
    """
    Подбирает минимальное k, такое что sum(explained_variance_ratio_[:k]) >= target_variance.
    """
    max_components = min(max_components, X.shape[1] - 1)
    svd = TruncatedSVD(
        n_components=max_components,
        algorithm="randomized",
        n_iter=10,
        random_state=random_state,
    ).fit(X)
    evr = svd.explained_variance_ratio_
    cumsum = np.cumsum(evr)
    k = int(np.searchsorted(cumsum, target_variance) + 1)
    k = min(max_components, max(1, k))
    return k, cumsum


# --- 3. Интерпретация компонент через топ-термины ---
def interpret_components(
        svd: TruncatedSVD,
        feature_names: Sequence[str],
        top_n: int = 15,
) -> List[Dict[str, List[Tuple[str, float]]]]:
    """
    Возвращает для каждой компоненты топ-термины с наибольшими/наименьшими весами.
    """
    comps = svd.components_
    results = []
    for i in range(comps.shape[0]):
        row = comps[i]
        pos_idx = np.argsort(row)[-top_n:][::-1]
        top_pos = [(feature_names[j], float(row[j])) for j in pos_idx]
        neg_idx = np.argsort(row)[:top_n]
        top_neg = [(feature_names[j], float(row[j])) for j in neg_idx]
        results.append({"top_pos": top_pos, "top_neg": top_neg})
    return results


# --- 4. Реконструкция и метрики качества ---
def reconstruct_from_lsa(svd: TruncatedSVD, X: spmatrix) -> np.ndarray:
    """
    Выполняет X_approx = inverse_transform(transform(X)).
    """
    Z = svd.transform(X)
    X_approx = svd.inverse_transform(Z)
    return X_approx


def normalized_reconstruction_error(X: spmatrix, X_approx: np.ndarray) -> float:
    """
    Нормированная ошибка реконструкции: ||X - X_approx||_F / ||X||_F.
    """
    if issparse(X):
        diff = X - X_approx
        error_norm = np.linalg.norm(diff)
        # Норма Фробениуса для исходной разреженной матрицы
        # эффективно считается через сумму квадратов ненулевых элементов
        original_norm = np.sqrt(np.sum(X.data ** 2))
    else:
        # Стандартный случай для плотных матриц
        error_norm = np.linalg.norm(X - X_approx)
        original_norm = np.linalg.norm(X)

    return float(error_norm / (original_norm + 1e-12))


# --- 5. Визуализация 2D проекций документов ---
def visualize_2d_embeddings(
        embeddings: np.ndarray,
        labels: Optional[np.ndarray] = None,
        category_names: Optional[list[str]] = None,
        method: str = "umap",
        random_state: Optional[int] = 42,
        filename: Optional[str] = None,
        umap_kwargs: Optional[dict] = None,
        tsne_kwargs: Optional[dict] = None,
):
    """
    Проецирует embeddings в 2D методом UMAP или t-SNE и рисует с учетом labels и legend.
    """
    import matplotlib.cm as cm

    # Perform reduction here:
    if method == "umap":
        uk = dict(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=random_state)
        if umap_kwargs: uk.update(umap_kwargs)
        reducer = umap.UMAP(**uk)
        XY = reducer.fit_transform(embeddings)
    elif method == "tsne":
        tk = dict(n_components=2, perplexity=30, learning_rate="auto", init="pca", random_state=random_state)
        if tsne_kwargs: tk.update(tsne_kwargs)
        reducer = TSNE(**tk)
        XY = reducer.fit_transform(embeddings)
    else:
        raise ValueError("method должен быть 'umap' или 'tsne'")

    plt.figure(figsize=(12, 10))
    if labels is not None and category_names is not None:
        unique_labels = np.unique(labels)
        cmap = cm.get_cmap("tab10", len(unique_labels))
        for lbl in unique_labels:
            idxs = np.where(labels == lbl)[0]
            plt.scatter(XY[idxs, 0], XY[idxs, 1], s=10, alpha=0.9, c=[cmap(lbl)] * len(idxs))
        for lbl in unique_labels:
            plt.scatter([], [], color=cmap(lbl), label=category_names[lbl])
        plt.legend(fontsize=9, loc="best")
    else:
        plt.scatter(XY[:, 0], XY[:, 1], s=10, alpha=0.9, color="#1f77b4")
    plt.title(f"2D projection via {method.upper()}")
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.tight_layout()
    if filename:
        os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
        plt.savefig(filename, dpi=150)
        plt.close()
    else:
        plt.show()
    return XY


# --- 6. Кривые: дисперсия и реконструкция по числу компонент ---
def study_quality_vs_components(
        X: spmatrix,
        component_list: Sequence[int],
        random_state: Optional[int] = 42,
) -> Dict[str, List[float]]:
    """
    Возвращает метрики по списку компонент: кумулятивная дисперсия и ошибка реконструкции.
    """
    cum_var = []
    recon_err = []
    for k in component_list:
        print(f"Анализ для {k} компонент...")
        svd, _ = fit_lsa(X, n_components=int(k), random_state=random_state)
        csum = float(np.sum(svd.explained_variance_ratio_))
        X_approx = reconstruct_from_lsa(svd, X)
        err = normalized_reconstruction_error(X, X_approx)
        cum_var.append(csum)
        recon_err.append(err)
    return {"cum_var": cum_var, "recon_err": recon_err}


def plot_quality_curves(
        component_list: Sequence[int],
        cum_var: Sequence[float],
        recon_err: Sequence[float],
        filename: Optional[str] = None,
):
    """
    Рисует кривые качества и сохраняет в файл.
    """
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(component_list, cum_var, "-o", color="#2ca02c", label="Cumulative variance")
    ax1.set_xlabel("n_components")
    ax1.set_ylabel("Cumulative variance", color="#2ca02c")
    ax1.tick_params(axis='y', labelcolor="#2ca02c")
    ax1.grid(True, linestyle='--', alpha=0.6)

    ax2 = ax1.twinx()
    ax2.plot(component_list, recon_err, "-s", color="#d62728", label="Reconstruction error")
    ax2.set_ylabel("Reconstruction error", color="#d62728")
    ax2.tick_params(axis='y', labelcolor="#d62728")

    fig.suptitle("Зависимость качества LSA от числа компонент", fontsize=16)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    if filename:
        os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
        plt.savefig(filename, dpi=150)
        plt.close()
    else:
        plt.show()


# --- 7. Демонстрация ---
if __name__ == "__main__":
    import json
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import LabelEncoder

    CORPUS_FILE = "vedomosti_news_corpus_cleaned_normalized.jsonl"
    texts = []
    categories = []
    try:
        with open(CORPUS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    texts.append(rec.get("text_normalized", ""))
                    categories.append(rec.get("category", "unknown"))
    except FileNotFoundError:
        print(f"Файл {CORPUS_FILE} не найден — пропуск демо.")
        exit(0)

    print("Векторизация корпуса...")
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, smooth_idf=True, min_df=3, max_df=0.8)
    X = vec.fit_transform(texts)
    feature_names = vec.get_feature_names_out()
    print(f"Размерность TF-IDF матрицы: {X.shape}")

    # --- Категории в числовые метки ---
    le = LabelEncoder()
    label_ids = le.fit_transform(categories)
    labels_for_vis = label_ids
    category_names = list(le.classes_)
    print(f"Категорий: {len(category_names)}")

    print("\n1) Автоподбор компонент под 90% дисперсии...")
    k, cumsum = choose_n_components_by_variance(X, target_variance=0.9, max_components=300)
    print(f"Выбранное число компонент для ~90% дисперсии: {k}")

    print("\n2) Фит LSA и интерпретация тем...")
    svd, doc_emb = fit_lsa(X, n_components=k)
    topics = interpret_components(svd, feature_names, top_n=10)
    for i, t in enumerate(topics[:5], start=1):
        print(f"\n--- Компонента #{i} ---")
        print("Top +:", ", ".join([w for w, _ in t["top_pos"]]))
        print("Top -:", ", ".join([w for w, _ in t["top_neg"]]))

    print("\n3) Визуализация 2D с учётом категорий...")
    try:
        visualize_2d_embeddings(doc_emb, labels=labels_for_vis, category_names=category_names, method="umap", filename="plots/emb_umap.png")
        print("Сохранено изображение: plots/emb_umap.png")
        visualize_2d_embeddings(doc_emb, labels=labels_for_vis, category_names=category_names, method="tsne",
                                filename="plots/emb_tsne.png")
        print("Сохранено изображение: plots/emb_tsne.png")
    except Exception as e:
        print(f"UMAP недоступен ({e}), пробуем t-SNE...")

    print("\n4) Аналитика по числу компонент...")
    ks = [25, 50, 100, 150, 200, 250, 300]
    metrics = study_quality_vs_components(X, ks)
    plot_quality_curves(ks, metrics["cum_var"], metrics["recon_err"], filename="plots/quality_curves.png")
    print("Сохранен график: plots/quality_curves.png")
    print("\nГотово!")
