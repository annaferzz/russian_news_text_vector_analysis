import json
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


# --- 1. Загрузка корпуса ---
def load_corpus(filepath: str) -> tuple[list[str], list[str]]:
    """
    Загружает тексты и их категории из JSONL файла.
    """
    corpus = []
    labels = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    corpus.append(record.get('text_normalized', ''))
                    labels.append(record.get('category', 'unknown'))
    except FileNotFoundError:
        print(f"Ошибка: Файл '{filepath}' не найден.")
        return [], []
    print(f"Корпус успешно загружен. Количество документов: {len(corpus)}")
    return corpus, labels


# --- 2. Вспомогательная функция для анализа матриц ---
def analyze_matrix(name: str, matrix: spmatrix):
    """
    Вычисляет и выводит размерность и разреженность разреженной матрицы.
    """
    if matrix is None:
        return

    docs, terms = matrix.shape
    sparsity = (1 - (matrix.nnz / (docs * terms))) * 100 if (docs * terms) > 0 else 0

    print(f"\n--- Анализ для: {name} ---")
    print(f"Размерность (количество признаков): {terms}")
    print(f"Разреженность матрицы: {sparsity:.4f}%")
    print("-" * (len(name) + 18))


# --- 3. Функции векторизации ---

def vectorize_ohe(corpus: list[str], ngram_range: tuple[int, int]) -> spmatrix:
    """
    Выполняет One-Hot Encoding (бинарное представление) для корпуса.
    """
    vectorizer = CountVectorizer(ngram_range=ngram_range, binary=True)
    matrix = vectorizer.fit_transform(corpus)
    return matrix


def vectorize_bow(corpus: list[str], ngram_range: tuple[int, int]) -> spmatrix:
    """
    Выполняет векторизацию методом Bag of Words (подсчет частот).
    """
    vectorizer = CountVectorizer(ngram_range=ngram_range)
    matrix = vectorizer.fit_transform(corpus)
    return matrix


def vectorize_tfidf(
        corpus: list[str],
        ngram_range: tuple[int, int],
        sublinear_tf: bool,
        smooth_idf: bool
) -> spmatrix:
    """
    Выполняет векторизацию методом TF-IDF с заданными параметрами.
    """
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        sublinear_tf=sublinear_tf,
        smooth_idf=smooth_idf
    )
    matrix = vectorizer.fit_transform(corpus)
    return matrix


# --- 4. Основной блок выполнения ---
if __name__ == "__main__":
    CORPUS_FILE = "vedomosti_news_corpus_cleaned_normalized.jsonl"

    # Загружаем корпус текстов
    documents = load_corpus(CORPUS_FILE)

    if not documents:
        print("Выполнение прервано, так как корпус не был загружен.")
    else:
        # Диапазоны n-грамм для экспериментов
        ngram_ranges = {
            "Униграммы (1,1)": (1, 1),
            "Уни+Биграммы (1,2)": (1, 2),
            "Уни+Би+Триграммы (1,3)": (1, 3)
        }

        for name, ngrams in ngram_ranges.items():
            print(f"\n=============================================")
            print(f"Эксперименты для n-грамм: {name}")
            print(f"=============================================")

            # 1. One-Hot Encoding
            ohe_matrix = vectorize_ohe(documents, ngram_range=ngrams)
            analyze_matrix(f"One-Hot Encoding {name}", ohe_matrix)

            # 2. Bag of Words
            bow_matrix = vectorize_bow(documents, ngram_range=ngrams)
            analyze_matrix(f"Bag of Words {name}", bow_matrix)

            # 3. TF-IDF с разными параметрами
            # Стандартный TF-IDF
            tfidf_matrix_std = vectorize_tfidf(documents, ngram_range=ngrams, sublinear_tf=False, smooth_idf=True)
            analyze_matrix(f"TF-IDF (стандартный) {name}", tfidf_matrix_std)

            # TF-IDF с sublinear_tf
            tfidf_matrix_sublinear = vectorize_tfidf(documents, ngram_range=ngrams, sublinear_tf=True, smooth_idf=True)
            analyze_matrix(f"TF-IDF (sublinear_tf=True) {name}", tfidf_matrix_sublinear)

            # TF-IDF без smooth_idf
            tfidf_matrix_no_smooth = vectorize_tfidf(documents, ngram_range=ngrams, sublinear_tf=False,
                                                     smooth_idf=False)
            analyze_matrix(f"TF-IDF (smooth_idf=False) {name}", tfidf_matrix_no_smooth)
