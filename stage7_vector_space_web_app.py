"""
Веб-интерфейс для анализа векторных пространств
Этап 7: Интерактивное исследование эмбеддингов
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import glob
import os
from typing import List, Dict, Tuple
from datetime import datetime
import logging

from stage6_semantic_ops import (
    load_kv,
    cosine_sim,
    similarity_matrix,
    vector_arithmetic,
    projection_on_axis,
    nearest_neighbors,
    get_vocab_token,
    normalize_word,
    sample_distance_distribution
)

# Sklearn для визуализации
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False

logging.basicConfig(level=logging.INFO)

# ==================== КОНФИГУРАЦИЯ ====================
st.set_page_config(
    page_title="Анализ векторных пространств",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS стили (как в tokenization_web_app.py)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }

    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        border-left: 4px solid #667eea;
        margin-bottom: 1rem;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
        margin: 0.5rem 0;
    }

    .metric-label {
        font-size: 0.9rem;
        color: #718096;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f7fafc;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 500;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }

    div[data-testid="stExpander"] {
        background-color: #f8f9fa;
        border: none;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }

    .success-message {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
        padding: 1rem;
        border-radius: 4px;
        margin: 1rem 0;
    }

    .warning-message {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        border-radius: 4px;
        margin: 1rem 0;
    }

    .info-box {
        background-color: #e7f3ff;
        border-left: 4px solid #2196F3;
        padding: 1rem;
        border-radius: 4px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ==================== SESSION STATE ====================
if "loaded_model" not in st.session_state:
    st.session_state.loaded_model = None
if "model_name" not in st.session_state:
    st.session_state.model_name = ""
if "model_info" not in st.session_state:
    st.session_state.model_info = {}
if "vocab_size" not in st.session_state:
    st.session_state.vocab_size = 0

# ==================== УТИЛИТЫ ====================

def find_available_models(trained_dir: str = "trained_models") -> List[str]:
    """Поиск всех доступных моделей в директории"""
    if not os.path.exists(trained_dir):
        return []

    patterns = ["*.kv", "*.model", "*.bin", "*.vec", "*.txt"]
    models = []
    for pattern in patterns:
        models.extend(glob.glob(os.path.join(trained_dir, pattern)))

    return sorted(models)


def parse_model_name(model_path: str) -> Dict[str, str]:
    """Извлечение информации из имени модели"""
    basename = os.path.basename(model_path)
    info = {"file": basename, "path": model_path}

    # Парсинг формата: Model_Arch_dim{vec}_win{win}_mc{mc}
    parts = basename.split("_")
    if len(parts) >= 2:
        info["model"] = parts[0]
        info["arch"] = parts[1]

    # Извлечение параметров
    for part in parts:
        if part.startswith("dim"):
            info["dim"] = part.replace("dim", "").replace(".kv", "").replace(".model", "")
        elif part.startswith("win"):
            info["win"] = part.replace("win", "")
        elif part.startswith("mc"):
            info["mc"] = part.replace("mc", "").replace(".kv", "").replace(".model", "")

    return info


@st.cache_resource
def load_model_cached(model_path: str):
    """Кэшированная загрузка модели"""
    try:
        kv = load_kv(model_path)
        return kv
    except Exception as e:
        st.error(f"Ошибка загрузки модели: {e}")
        return None


def create_network_graph(similarities: Dict[str, List[Tuple[str, float]]],
                        threshold: float = 0.7,
                        max_nodes: int = 50) -> go.Figure:
    """Создание графа семантических связей"""

    # Собираем уникальные узлы
    nodes = set()
    edges = []

    for word, neighbors in similarities.items():
        nodes.add(word)
        for neighbor, score in neighbors:
            if score >= threshold:
                nodes.add(neighbor)
                edges.append((word, neighbor, score))

    if len(nodes) > max_nodes:
        # Ограничиваем количество узлов
        nodes = list(nodes)[:max_nodes]

    nodes = list(nodes)
    node_indices = {node: i for i, node in enumerate(nodes)}

    # Создаем layout (простая круговая раскладка)
    angles = np.linspace(0, 2*np.pi, len(nodes), endpoint=False)
    x_nodes = np.cos(angles)
    y_nodes = np.sin(angles)

    # Рёбра
    edge_trace = []
    for source, target, weight in edges:
        if source in node_indices and target in node_indices:
            x0, y0 = x_nodes[node_indices[source]], y_nodes[node_indices[source]]
            x1, y1 = x_nodes[node_indices[target]], y_nodes[node_indices[target]]

            edge_trace.append(go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode='lines',
                line=dict(width=weight*2, color='#ccc'),
                hoverinfo='none',
                showlegend=False
            ))

    # Узлы
    node_trace = go.Scatter(
        x=x_nodes,
        y=y_nodes,
        mode='markers+text',
        text=nodes,
        textposition="top center",
        marker=dict(
            size=15,
            color='#667eea',
            line=dict(width=2, color='white')
        ),
        hoverinfo='text',
        hovertext=nodes
    )

    fig = go.Figure(data=edge_trace + [node_trace])
    fig.update_layout(
        title="Граф семантических связей",
        showlegend=False,
        hovermode='closest',
        margin=dict(b=0, l=0, r=0, t=40),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor='white',
        height=600
    )

    return fig


def create_2d_projection(kv, words: List[str], method: str = "PCA",
                        highlight_words: List[str] = None) -> go.Figure:
    """2D визуализация векторного пространства"""

    # Получаем векторы
    valid_words = []
    vectors = []

    for word in words:
        token = get_vocab_token(kv, word)
        if token is not None:
            valid_words.append(word)
            vectors.append(kv[token])

    if len(valid_words) < 2:
        return None

    vectors = np.array(vectors)

    # Редукция размерности
    if method == "PCA":
        reducer = PCA(n_components=2, random_state=42)
        coords = reducer.fit_transform(vectors)
    elif method == "t-SNE":
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(vectors)-1))
        coords = reducer.fit_transform(vectors)
    elif method == "UMAP" and UMAP_AVAILABLE:
        reducer = umap.UMAP(n_components=2, random_state=42)
        coords = reducer.fit_transform(vectors)
    else:
        return None

    # Определяем цвета
    colors = []
    for word in valid_words:
        if highlight_words and word in highlight_words:
            colors.append('red')
        else:
            colors.append('#667eea')

    # Создаём график
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=coords[:, 0],
        y=coords[:, 1],
        mode='markers+text',
        text=valid_words,
        textposition="top center",
        marker=dict(
            size=10,
            color=colors,
            line=dict(width=1, color='white')
        ),
        hovertext=valid_words,
        hoverinfo='text'
    ))

    fig.update_layout(
        title=f"2D проекция ({method})",
        xaxis_title=f"{method} Component 1",
        yaxis_title=f"{method} Component 2",
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(size=12, family='Inter, sans-serif'),
        height=600,
        hovermode='closest'
    )

    fig.update_xaxes(showgrid=True, gridcolor='#f0f0f0')
    fig.update_yaxes(showgrid=True, gridcolor='#f0f0f0')

    return fig


def generate_html_report_stage7(results: Dict) -> str:
    """Генерация HTML отчёта"""

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Отчёт: Анализ векторных пространств</title>
        <style>
            body {{
                font-family: 'Inter', sans-serif;
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
                background-color: #f7fafc;
            }}
            .header {{
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 30px;
                border-radius: 10px;
                margin-bottom: 30px;
            }}
            .section {{
                background: white;
                padding: 20px;
                margin-bottom: 20px;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                margin: 10px 0;
            }}
            th, td {{
                padding: 12px;
                text-align: left;
                border-bottom: 1px solid #e2e8f0;
            }}
            th {{
                background-color: #667eea;
                color: white;
            }}
            .metric {{
                display: inline-block;
                padding: 10px 20px;
                margin: 10px;
                background: #e7f3ff;
                border-radius: 8px;
                border-left: 4px solid #2196F3;
            }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🧠 Отчёт: Анализ векторных пространств</h1>
            <p><strong>Дата:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p><strong>Модель:</strong> {results.get('model_name', 'N/A')}</p>
        </div>

        <div class="section">
            <h2>📊 Информация о модели</h2>
            <div class="metric">
                <strong>Размер словаря:</strong> {results.get('vocab_size', 0):,}
            </div>
            <div class="metric">
                <strong>Размерность:</strong> {results.get('vector_dim', 'N/A')}
            </div>
        </div>

        <div class="section">
            <h2>🔢 Векторная арифметика</h2>
            <p><strong>Запрос:</strong> {results.get('arithmetic_query', 'N/A')}</p>
            <table>
                <tr>
                    <th>Ранг</th>
                    <th>Слово</th>
                    <th>Сходство</th>
                </tr>
    """

    for i, (word, score) in enumerate(results.get('arithmetic_results', [])[:10], 1):
        html += f"""
                <tr>
                    <td>{i}</td>
                    <td>{word}</td>
                    <td>{score:.4f}</td>
                </tr>
        """

    html += """
            </table>
        </div>

        <div class="section">
            <h2>📏 Семантические сходства</h2>
            <table>
                <tr>
                    <th>Слово 1</th>
                    <th>Слово 2</th>
                    <th>Косинусное расстояние</th>
                </tr>
    """

    for w1, w2, score in results.get('similarity_pairs', []):
        html += f"""
                <tr>
                    <td>{w1}</td>
                    <td>{w2}</td>
                    <td>{score:.4f}</td>
                </tr>
        """

    html += """
            </table>
        </div>

        <footer style="text-align: center; margin-top: 40px; color: #718096;">
            <p>Учебная работа по NLP | Этап 7: Анализ векторных пространств</p>
        </footer>
    </body>
    </html>
    """

    return html


# ==================== ГЛАВНЫЙ ИНТЕРФЕЙС ====================

def main():
    # Заголовок
    st.markdown("""
        <div class="main-header">
            <h1>🧠 Анализ векторных пространств</h1>
            <p style="font-size: 1.1rem; margin-top: 1rem;">
                Интерактивное исследование эмбеддингов слов и семантических отношений
            </p>
        </div>
    """, unsafe_allow_html=True)

    # ==================== SIDEBAR ====================
    with st.sidebar:
        st.header("⚙️ Настройки")

        # Выбор модели
        st.subheader("1. Выбор модели")

        trained_dir = st.text_input("Директория с моделями:", value="trained_models")
        available_models = find_available_models(trained_dir)

        if not available_models:
            st.warning(f"⚠️ Модели не найдены в директории '{trained_dir}'")
            st.info("Убедитесь, что модели обучены и сохранены в указанной директории.")
            return

        # Отображаем имена моделей
        model_names = [parse_model_name(m)["file"] for m in available_models]
        selected_idx = st.selectbox(
            "Доступные модели:",
            range(len(model_names)),
            format_func=lambda i: model_names[i]
        )

        selected_model_path = available_models[selected_idx]
        model_info = parse_model_name(selected_model_path)

        # Отображение информации о модели
        with st.expander("ℹ️ Информация о модели", expanded=True):
            st.write(f"**Модель:** {model_info.get('model', 'N/A')}")
            st.write(f"**Архитектура:** {model_info.get('arch', 'N/A')}")
            st.write(f"**Размерность:** {model_info.get('dim', 'N/A')}")
            st.write(f"**Окно:** {model_info.get('win', 'N/A')}")

        # Кнопка загрузки
        if st.button("🚀 Загрузить модель", type="primary", use_container_width=True):
            with st.spinner("Загрузка модели..."):
                kv = load_model_cached(selected_model_path)
                if kv is not None:
                    st.session_state.loaded_model = kv
                    st.session_state.model_name = model_info["file"]
                    st.session_state.model_info = model_info
                    st.session_state.vocab_size = len(kv)
                    st.success("✅ Модель успешно загружена!")

        st.divider()

        # Настройки визуализации
        st.subheader("2. Параметры визуализации")
        topn_neighbors = st.slider("Количество соседей:", 5, 50, 10)
        similarity_threshold = st.slider("Порог сходства для графа:", 0.0, 1.0, 0.7, 0.05)
        projection_method = st.selectbox("Метод редукции:", ["PCA", "t-SNE", "UMAP"] if UMAP_AVAILABLE else ["PCA", "t-SNE"])

    # ==================== ОСНОВНОЙ КОНТЕНТ ====================

    if st.session_state.loaded_model is None:
        st.info("👈 Выберите и загрузите модель в боковой панели для начала работы")
        return

    kv = st.session_state.loaded_model

    # Метрики модели
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Размер словаря</div>
                <div class="metric-value">{st.session_state.vocab_size:,}</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        vector_dim = kv.vector_size if hasattr(kv, 'vector_size') else len(kv[list(kv.key_to_index.keys())[0]])
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Размерность векторов</div>
                <div class="metric-value">{vector_dim}</div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Модель</div>
                <div class="metric-value" style="font-size: 1.2rem;">{st.session_state.model_info.get('model', 'N/A')}</div>
            </div>
        """, unsafe_allow_html=True)

    st.divider()

    # ==================== ВКЛАДКИ ====================

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔢 Векторная арифметика",
        "📏 Семантическое сходство",
        "📊 Семантические оси",
        "🗺️ Визуализация пространства",
        "📄 Генерация отчёта"
    ])

    # ==================== ВКЛАДКА 1: Векторная арифметика ====================
    with tab1:
        st.header("🔢 Векторная арифметика")
        st.markdown("""
            <div class="info-box">
                <strong>Формат ввода:</strong> слово1 - слово2 + слово3<br>
                <strong>Пример:</strong> король - мужчина + женщина
            </div>
        """, unsafe_allow_html=True)

        # Преднастроенные примеры
        col1, col2 = st.columns([3, 1])

        with col1:
            arithmetic_input = st.text_input(
                "Введите выражение:",
                value="москва - россия + франция",
                help="Используйте операторы + и - для векторной арифметики"
            )

        with col2:
            st.write("")  # Spacing
            st.write("")
            examples = st.selectbox(
                "Примеры:",
                ["Свой запрос", "Столицы", "Гендер", "Морфология"],
                label_visibility="collapsed"
            )

        # Применение примеров
        if examples == "Столицы":
            arithmetic_input = "москва - россия + франция"
        elif examples == "Гендер":
            arithmetic_input = "король - мужчина + женщина"
        elif examples == "Морфология":
            arithmetic_input = "делать - делал + писать"

        if st.button("🔍 Вычислить", use_container_width=True):
            try:
                # Парсинг выражения
                expression = arithmetic_input.lower().replace(" ", "")
                positive_words = []
                negative_words = []

                # Простой парсинг
                current_word = ""
                current_sign = "+"

                for char in expression + "+":
                    if char in ['+', '-']:
                        if current_word:
                            if current_sign == '+':
                                positive_words.append(current_word)
                            else:
                                negative_words.append(current_word)
                        current_word = ""
                        current_sign = char
                    else:
                        current_word += char

                if positive_words or negative_words:
                    with st.spinner("Вычисление..."):
                        results = vector_arithmetic(kv, positive_words, negative_words, topn=topn_neighbors)

                    if results:
                        st.success("✅ Результаты вычислены")

                        # Визуализация промежуточных векторов
                        col1, col2 = st.columns(2)

                        with col1:
                            st.subheader("📝 Компоненты выражения")
                            st.write("**Положительные:**", ", ".join(positive_words))
                            st.write("**Отрицательные:**", ", ".join(negative_words) if negative_words else "нет")

                        with col2:
                            st.subheader("🎯 Топ-результат")
                            if results:
                                top_word, top_score = results[0]
                                st.metric("Слово", top_word, f"{top_score:.4f}")

                        # Таблица результатов
                        st.subheader("📊 Ближайшие соседи результата")
                        df_results = pd.DataFrame(results, columns=["Слово", "Сходство"])
                        df_results["Ранг"] = range(1, len(df_results) + 1)
                        df_results = df_results[["Ранг", "Слово", "Сходство"]]

                        st.dataframe(df_results, use_container_width=True, height=400)

                        # График
                        fig = px.bar(
                            df_results.head(15),
                            x="Сходство",
                            y="Слово",
                            orientation='h',
                            title="Топ-15 ближайших соседей",
                            color="Сходство",
                            color_continuous_scale=[[0, '#e0c3fc'], [0.5, '#a18cd1'], [1, '#764ba2']]
                        )
                        fig.update_layout(
                            yaxis={'categoryorder': 'total ascending'},
                            height=500,
                            plot_bgcolor='white'
                        )
                        st.plotly_chart(fig, use_container_width=True)

                    else:
                        st.warning("⚠️ Не удалось найти результаты. Проверьте, что слова есть в словаре модели.")
                else:
                    st.error("❌ Некорректное выражение")

            except Exception as e:
                st.error(f"❌ Ошибка: {e}")

    # ==================== ВКЛАДКА 2: Семантическое сходство ====================
    with tab2:
        st.header("📏 Семантическое сходство")

        tab2_1, tab2_2, tab2_3 = st.tabs([
            "Калькулятор расстояний",
            "Граф связей",
            "Распределение расстояний"
        ])

        # Подвкладка 2.1: Калькулятор
        with tab2_1:
            st.subheader("🧮 Калькулятор косинусного расстояния")

            col1, col2 = st.columns(2)

            with col1:
                word1 = st.text_input("Слово 1:", value="технология")

            with col2:
                word2 = st.text_input("Слово 2:", value="наука")

            if st.button("Вычислить сходство", use_container_width=True):
                similarity = cosine_sim(kv, word1, word2)

                if similarity is not None:
                    st.markdown(f"""
                        <div class="metric-card" style="text-align: center;">
                            <div class="metric-label">Косинусное расстояние</div>
                            <div class="metric-value">{similarity:.4f}</div>
                        </div>
                    """, unsafe_allow_html=True)

                    # Визуальный индикатор
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=similarity,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        gauge={
                            'axis': {'range': [-1, 1]},
                            'bar': {'color': "#667eea"},
                            'steps': [
                                {'range': [-1, 0], 'color': "#ffebee"},
                                {'range': [0, 0.5], 'color': "#fff9c4"},
                                {'range': [0.5, 1], 'color': "#c8e6c9"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 0.7
                            }
                        },
                        title={'text': "Сходство"}
                    ))
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)

                else:
                    st.error("❌ Одно или оба слова не найдены в словаре модели")

            st.divider()

            # Batch калькулятор
            st.subheader("📋 Множественный расчёт")

            pairs_input = st.text_area(
                "Введите пары слов (каждая пара на новой строке, через запятую):",
                value="технология, наука\nроссия, москва\nкомпания, бизнес",
                height=100
            )

            if st.button("Вычислить все пары", use_container_width=True):
                pairs = [line.strip().split(',') for line in pairs_input.strip().split('\n') if line.strip()]

                results = []
                for pair in pairs:
                    if len(pair) == 2:
                        w1, w2 = pair[0].strip(), pair[1].strip()
                        sim = cosine_sim(kv, w1, w2)
                        if sim is not None:
                            results.append((w1, w2, sim))

                if results:
                    df_sim = pd.DataFrame(results, columns=["Слово 1", "Слово 2", "Сходство"])
                    df_sim = df_sim.sort_values("Сходство", ascending=False)

                    st.dataframe(df_sim, use_container_width=True)

                    # Heatmap для пар
                    fig = px.bar(
                        df_sim,
                        x="Сходство",
                        y=[f"{row['Слово 1']} ↔ {row['Слово 2']}" for _, row in df_sim.iterrows()],
                        orientation='h',
                        title="Сходства между парами слов",
                        color="Сходство",
                        color_continuous_scale="Viridis"
                    )
                    fig.update_layout(height=max(400, len(df_sim)*30))
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("⚠️ Не удалось вычислить сходства для указанных пар")

        # Подвкладка 2.2: Граф связей
        with tab2_2:
            st.subheader("🕸️ Граф семантических связей")

            seed_words_input = st.text_area(
                "Введите начальные слова (по одному на строке):",
                value="технология\nнаука\nкомпания\nрынок\nинвестиции",
                height=100
            )

            col1, col2 = st.columns(2)
            with col1:
                graph_topn = st.slider("Соседей на слово:", 3, 10, 5, key="graph_topn")
            with col2:
                graph_threshold = st.slider("Порог сходства:", 0.0, 1.0, similarity_threshold, 0.05, key="graph_thresh")

            if st.button("Построить граф", use_container_width=True):
                seed_words = [w.strip() for w in seed_words_input.strip().split('\n') if w.strip()]

                with st.spinner("Построение графа..."):
                    # Получаем соседей для каждого слова
                    all_neighbors = nearest_neighbors(kv, seed_words, topn=graph_topn)

                    # Фильтруем по порогу
                    filtered = {}
                    for word, neighbors in all_neighbors.items():
                        filtered[word] = [(n, s) for n, s in neighbors if s >= graph_threshold]

                    if any(filtered.values()):
                        fig = create_network_graph(filtered, threshold=graph_threshold)
                        st.plotly_chart(fig, use_container_width=True)

                        # Статистика графа
                        total_nodes = len(set([word] + [n for neighbors in filtered.values() for n, _ in neighbors]))
                        total_edges = sum(len(neighbors) for neighbors in filtered.values())

                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Узлов в графе", total_nodes)
                        with col2:
                            st.metric("Рёбер в графе", total_edges)
                    else:
                        st.warning(f"⚠️ Не найдено связей с порогом сходства >= {graph_threshold}")

        # Подвкладка 2.3: Распределение расстояний
        with tab2_3:
            st.subheader("📊 Распределение косинусных расстояний")

            sample_words_input = st.text_area(
                "Введите слова для анализа (по одному на строке):",
                value="\n".join(["технология", "наука", "компания", "рынок", "инвестиции",
                                 "медицина", "образование", "культура", "спорт", "политика"]),
                height=150
            )

            max_pairs = st.slider("Максимум пар для выборки:", 1000, 10000, 5000, 500)

            if st.button("Анализировать распределение", use_container_width=True):
                sample_words = [w.strip() for w in sample_words_input.strip().split('\n') if w.strip()]

                with st.spinner("Вычисление расстояний..."):
                    distances = sample_distance_distribution(kv, sample_words, max_pairs=max_pairs)

                    if len(distances) > 0:
                        # Гистограмма
                        fig = px.histogram(
                            distances,
                            nbins=50,
                            title="Распределение косинусных расстояний",
                            labels={'value': 'Косинусное расстояние', 'count': 'Количество пар'},
                            color_discrete_sequence=['#667eea']
                        )
                        fig.update_layout(
                            plot_bgcolor='white',
                            height=400,
                            showlegend=False
                        )
                        st.plotly_chart(fig, use_container_width=True)

                        # Статистика
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Среднее", f"{np.mean(distances):.4f}")
                        with col2:
                            st.metric("Медиана", f"{np.median(distances):.4f}")
                        with col3:
                            st.metric("Мин", f"{np.min(distances):.4f}")
                        with col4:
                            st.metric("Макс", f"{np.max(distances):.4f}")

                        # Box plot
                        fig_box = go.Figure()
                        fig_box.add_trace(go.Box(y=distances, name="Расстояния", marker_color='#667eea'))
                        fig_box.update_layout(
                            title="Box plot расстояний",
                            yaxis_title="Косинусное расстояние",
                            plot_bgcolor='white',
                            height=300
                        )
                        st.plotly_chart(fig_box, use_container_width=True)
                    else:
                        st.warning("⚠️ Недостаточно данных для анализа")

    # ==================== ВКЛАДКА 3: Семантические оси ====================
    with tab3:
        st.header("📊 Семантические оси и анализ смещения")

        st.markdown("""
            <div class="info-box">
                <strong>Семантическая ось</strong> определяется парой противоположных слов.
                Проекция других слов на эту ось показывает их положение в семантическом пространстве.
            </div>
        """, unsafe_allow_html=True)

        # Предустановленные оси
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Определение оси")
            axis_preset = st.selectbox(
                "Выберите ось:",
                ["Своя ось", "Гендер (мужчина-женщина)", "Оценка (хороший-плохой)",
                 "Власть (король-крестьянин)", "Богатство (богатый-бедный)"]
            )

            if axis_preset == "Гендер (мужчина-женщина)":
                axis_pos, axis_neg = "мужчина", "женщина"
            elif axis_preset == "Оценка (хороший-плохой)":
                axis_pos, axis_neg = "хороший", "плохой"
            elif axis_preset == "Власть (король-крестьянин)":
                axis_pos, axis_neg = "король", "крестьянин"
            elif axis_preset == "Богатство (богатый-бедный)":
                axis_pos, axis_neg = "богатый", "бедный"
            else:
                axis_pos = st.text_input("Положительный полюс:", value="мужчина")
                axis_neg = st.text_input("Отрицательный полюс:", value="женщина")

        with col2:
            st.subheader("Слова для проекции")
            projection_words_input = st.text_area(
                "Введите слова (по одному на строке):",
                value="\n".join(["король", "королева", "врач", "медсестра", "инженер",
                                 "учитель", "директор", "секретарь", "программист", "дизайнер"]),
                height=200
            )

        if st.button("🔍 Проецировать на ось", use_container_width=True):
            projection_words = [w.strip() for w in projection_words_input.strip().split('\n') if w.strip()]

            with st.spinner("Вычисление проекций..."):
                df_proj = projection_on_axis(kv, projection_words, (axis_pos, axis_neg))

                if not df_proj.empty:
                    st.success("✅ Проекции вычислены")

                    # Визуализация
                    fig = px.bar(
                        df_proj.head(20),
                        x="projection",
                        y="word",
                        orientation='h',
                        title=f"Проекции на ось '{axis_pos} ↔ {axis_neg}'",
                        color="projection",
                        color_continuous_scale=["#f5576c", "#ffffff", "#4fd1c5"],
                        color_continuous_midpoint=0
                    )
                    fig.update_layout(
                        yaxis={'categoryorder': 'total ascending'},
                        height=max(400, len(df_proj)*25),
                        plot_bgcolor='white'
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Таблица
                    st.subheader("📋 Результаты проекции")
                    df_proj_display = df_proj.copy()
                    df_proj_display["projection"] = df_proj_display["projection"].round(4)
                    st.dataframe(df_proj_display, use_container_width=True, height=300)

                    # Анализ смещения
                    st.subheader("⚖️ Анализ смещения (bias)")

                    mean_proj = df_proj["projection"].mean()
                    std_proj = df_proj["projection"].std()

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Среднее смещение", f"{mean_proj:.4f}")
                    with col2:
                        st.metric("Станд. отклонение", f"{std_proj:.4f}")
                    with col3:
                        bias_interpretation = "Нейтрально" if abs(mean_proj) < 0.1 else f"Смещено к '{axis_pos}'" if mean_proj > 0 else f"Смещено к '{axis_neg}'"
                        st.metric("Интерпретация", bias_interpretation)

                    if abs(mean_proj) > 0.2:
                        st.markdown(f"""
                            <div class="warning-message">
                                <strong>⚠️ Обнаружено значительное смещение!</strong><br>
                                Модель демонстрирует смещение в сторону '{axis_pos if mean_proj > 0 else axis_neg}' 
                                для данного набора слов.
                            </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                            <div class="success-message">
                                <strong>✅ Смещение незначительно</strong><br>
                                Модель демонстрирует относительно сбалансированное распределение.
                            </div>
                        """, unsafe_allow_html=True)

                else:
                    st.error("❌ Не удалось вычислить проекции. Проверьте слова оси и словарь модели.")

    # ==================== ВКЛАДКА 4: Визуализация пространства ====================
    with tab4:
        st.header("🗺️ Визуализация векторного пространства")

        tab4_1, tab4_2 = st.tabs(["2D Проекция", "Кластерный анализ"])

        # Подвкладка 4.1: 2D проекция
        with tab4_1:
            st.subheader("Редукция размерности и визуализация")

            viz_words_input = st.text_area(
                "Введите слова для визуализации (по одному на строке):",
                value="\n".join([
                    "технология", "наука", "компания", "бизнес", "рынок",
                    "медицина", "здоровье", "лечение", "больница", "врач",
                    "политика", "правительство", "закон", "власть", "выборы",
                    "спорт", "футбол", "команда", "победа", "тренер"
                ]),
                height=200,
                key="viz_words"
            )

            highlight_input = st.text_input(
                "Слова для выделения (через запятую, опционально):",
                value="технология, медицина, политика, спорт"
            )

            col1, col2 = st.columns(2)
            with col1:
                viz_method = st.selectbox("Метод редукции:", ["PCA", "t-SNE", "UMAP"] if UMAP_AVAILABLE else ["PCA", "t-SNE"], key="viz_method")
            with col2:
                st.write("")  # spacing

            if st.button("🎨 Визуализировать", use_container_width=True):
                viz_words = [w.strip() for w in viz_words_input.strip().split('\n') if w.strip()]
                highlight_words = [w.strip() for w in highlight_input.split(',') if w.strip()] if highlight_input else None

                with st.spinner(f"Применение {viz_method}..."):
                    fig = create_2d_projection(kv, viz_words, method=viz_method, highlight_words=highlight_words)

                    if fig:
                        st.plotly_chart(fig, use_container_width=True)

                        st.markdown("""
                            <div class="info-box">
                                <strong>Интерпретация:</strong> Близко расположенные слова имеют схожие векторные представления.
                                Слова, выделенные красным, заданы в поле "Слова для выделения".
                            </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.error("❌ Не удалось создать визуализацию. Проверьте слова и метод редукции.")

        # Подвкладка 4.2: Кластерный анализ
        with tab4_2:
            st.subheader("🔍 Кластеры семантически близких слов")

            cluster_words_input = st.text_area(
                "Введите слова для кластеризации:",
                value="\n".join([
                    "компания", "бизнес", "корпорация", "предприятие",
                    "врач", "медсестра", "хирург", "терапевт",
                    "технология", "инновация", "разработка", "программирование",
                    "закон", "право", "юрист", "судья"
                ]),
                height=200,
                key="cluster_words"
            )

            if st.button("Построить кластеры", use_container_width=True):
                cluster_words = [w.strip() for w in cluster_words_input.strip().split('\n') if w.strip()]

                with st.spinner("Кластеризация..."):
                    # Получаем матрицу сходства
                    sim_matrix, present_words = similarity_matrix(kv, cluster_words)

                    if len(present_words) > 1:
                        # Heatmap
                        fig_heatmap = px.imshow(
                            sim_matrix,
                            x=present_words,
                            y=present_words,
                            color_continuous_scale="Viridis",
                            title="Матрица семантических сходств",
                            labels=dict(x="Слово", y="Слово", color="Сходство"),
                            aspect="auto"
                        )
                        fig_heatmap.update_layout(height=600)
                        st.plotly_chart(fig_heatmap, use_container_width=True)

                        # Простая кластеризация через threshold
                        threshold = st.slider("Порог сходства для кластеров:", 0.0, 1.0, 0.6, 0.05, key="cluster_thresh")

                        # Находим пары с высоким сходством
                        clusters = []
                        used = set()

                        for i in range(len(present_words)):
                            if present_words[i] not in used:
                                cluster = [present_words[i]]
                                for j in range(len(present_words)):
                                    if i != j and sim_matrix[i, j] >= threshold and present_words[j] not in used:
                                        cluster.append(present_words[j])
                                        used.add(present_words[j])
                                used.add(present_words[i])
                                if len(cluster) > 1:
                                    clusters.append(cluster)

                        if clusters:
                            st.subheader(f"Обнаружено кластеров: {len(clusters)}")
                            for i, cluster in enumerate(clusters, 1):
                                with st.expander(f"Кластер {i} ({len(cluster)} слов)"):
                                    st.write(", ".join(cluster))
                        else:
                            st.info(f"При пороге {threshold} кластеры не обнаружены. Попробуйте снизить порог.")
                    else:
                        st.warning("⚠️ Недостаточно слов из словаря для кластеризации")

    # ==================== ВКЛАДКА 5: Генерация отчёта ====================
    with tab5:
        st.header("📄 Генерация динамического отчёта")

        st.markdown("""
            <div class="info-box">
                Соберите результаты экспериментов и экспортируйте в HTML-отчёт.
            </div>
        """, unsafe_allow_html=True)

        st.subheader("📋 Настройки отчёта")

        # Секция: векторная арифметика для отчёта
        with st.expander("🔢 Векторная арифметика", expanded=True):
            report_arithmetic = st.text_input("Выражение:", value="москва - россия + франция", key="report_arith")

        # Секция: пары для сходства
        with st.expander("📏 Семантические сходства", expanded=True):
            report_pairs = st.text_area(
                "Пары слов (каждая на новой строке, через запятую):",
                value="технология, наука\nроссия, москва\nврач, медицина",
                key="report_pairs"
            )

        # Секция: слова для heatmap
        with st.expander("🗺️ Heatmap слов", expanded=True):
            report_heatmap_words = st.text_area(
                "Слова для heatmap:",
                value="технология\nнаука\nмедицина\nполитика\nспорт",
                key="report_heatmap"
            )

        if st.button("📥 Сгенерировать и скачать отчёт", type="primary", use_container_width=True):
            with st.spinner("Генерация отчёта..."):
                # Собираем данные
                report_data = {
                    'model_name': st.session_state.model_name,
                    'vocab_size': st.session_state.vocab_size,
                    'vector_dim': kv.vector_size if hasattr(kv, 'vector_size') else 'N/A',
                    'arithmetic_query': report_arithmetic,
                    'arithmetic_results': [],
                    'similarity_pairs': []
                }

                # Векторная арифметика
                try:
                    expression = report_arithmetic.lower().replace(" ", "")
                    positive_words = []
                    negative_words = []

                    current_word = ""
                    current_sign = "+"

                    for char in expression + "+":
                        if char in ['+', '-']:
                            if current_word:
                                if current_sign == '+':
                                    positive_words.append(current_word)
                                else:
                                    negative_words.append(current_word)
                            current_word = ""
                            current_sign = char
                        else:
                            current_word += char

                    results = vector_arithmetic(kv, positive_words, negative_words, topn=10)
                    report_data['arithmetic_results'] = results
                except:
                    pass

                # Сходства пар
                try:
                    pairs = [line.strip().split(',') for line in report_pairs.strip().split('\n') if line.strip()]
                    for pair in pairs:
                        if len(pair) == 2:
                            w1, w2 = pair[0].strip(), pair[1].strip()
                            sim = cosine_sim(kv, w1, w2)
                            if sim is not None:
                                report_data['similarity_pairs'].append((w1, w2, sim))
                except:
                    pass

                # Генерируем HTML
                html_report = generate_html_report_stage7(report_data)

                # Предпросмотр
                st.success("✅ Отчёт сгенерирован!")

                # Скачивание
                st.download_button(
                    label="💾 Скачать HTML отчёт",
                    data=html_report,
                    file_name=f"vector_space_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                    mime="text/html",
                    use_container_width=True
                )

                # Дополнительно: показываем preview
                with st.expander("👁️ Предпросмотр отчёта"):
                    st.markdown(html_report, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
