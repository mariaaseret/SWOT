from __future__ import annotations


from pathlib import Path
import hashlib
import io

import nltk
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

from swot_analysis import (
    AnalysisConfig,
    SWOT_DIMENSIONS,
    SWOT_PLURAL,
    analyze_swot_dataframe,
    apply_edited_labels,
    build_excel_bytes,
    infer_column_mapping,
)


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
APP_DIR = Path(__file__).resolve().parent
SAMPLE_FILE = APP_DIR / "exemplo_matriz_swot.xlsx"


st.set_page_config(
    page_title="Análise Semântica da Matriz SWOT",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


@st.cache_resource(show_spinner=False)
def prepare_nltk() -> bool:
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
        except Exception:
            return False
    return True


@st.cache_data(show_spinner=False)
def read_excel_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    suffix = Path(filename).suffix.casefold()
    engine = "xlrd" if suffix == ".xls" else "openpyxl"
    return pd.read_excel(io.BytesIO(file_bytes), engine=engine)


def safe_default_index(options: list, value) -> int:
    try:
        return options.index(value)
    except ValueError:
        return 0


def show_intro() -> None:
    st.title("Análise Semântica da Matriz SWOT")
    st.markdown(
        "Envie um Excel com colunas de **Forças**, **Fraquezas**, **Oportunidades** e "
        "**Ameaças**. A aplicação agrupa palavras, frases e parágrafos semanticamente "
        "semelhantes e consolida cada dimensão em **no máximo 15 conceitos**."
    )
    with st.expander("Formato esperado do arquivo"):
        st.markdown(
            "A primeira linha deve conter os nomes das colunas. Os nomes podem estar no "
            "singular ou plural e com ou sem acentos. Cada célula pode conter uma palavra, "
            "uma frase ou um parágrafo. Células vazias são ignoradas."
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Forças": ["Equipe qualificada", "Boa reputação no mercado"],
                    "Fraquezas": ["Processos pouco documentados", "Dependência de poucos clientes"],
                    "Oportunidades": ["Expansão para novos mercados", "Uso de inteligência artificial"],
                    "Ameaças": ["Entrada de novos concorrentes", "Mudanças regulatórias"],
                }
            ),
            hide_index=True,
            use_container_width=True,
        )

        if SAMPLE_FILE.exists():
            st.download_button(
                "Baixar arquivo de exemplo",
                data=SAMPLE_FILE.read_bytes(),
                file_name=SAMPLE_FILE.name,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )


def render_results() -> None:
    analysis = st.session_state.get("swot_analysis")
    if not analysis:
        return

    original_mapping = analysis["mapping"]
    original_summary = analysis["summary"]
    configs = analysis["configs"]
    filename = analysis["filename"]

    st.divider()
    st.subheader("Conceitos consolidados")
    st.info(
        "Revise a coluna **Conceito agrupado**. Ela é editável e os nomes revisados serão "
        "usados no Excel final. As demais colunas ficam bloqueadas para preservar o agrupamento."
    )

    edited_summary = st.data_editor(
        original_summary,
        key="concept_editor",
        hide_index=True,
        use_container_width=True,
        disabled=["Dimensão", "Grupo ID", "Quantidade", "Exemplos"],
        column_config={
            "Dimensão": st.column_config.TextColumn(width="small"),
            "Grupo ID": st.column_config.NumberColumn(format="%d", width="small"),
            "Conceito agrupado": st.column_config.TextColumn(required=True, width="medium"),
            "Quantidade": st.column_config.NumberColumn(format="%d", width="small"),
            "Exemplos": st.column_config.TextColumn(width="large"),
        },
    )

    edited_mapping = apply_edited_labels(original_mapping, edited_summary)

    total_records = len(edited_mapping)
    total_concepts = len(edited_summary)
    metric_columns = st.columns(6)
    metric_columns[0].metric("Registros analisados", total_records)
    metric_columns[1].metric("Conceitos totais", total_concepts)
    for index, dimension in enumerate(SWOT_DIMENSIONS, start=2):
        metric_columns[index].metric(
            SWOT_PLURAL[dimension],
            int((edited_summary["Dimensão"] == dimension).sum()),
        )

    tabs = st.tabs([SWOT_PLURAL[dimension] for dimension in SWOT_DIMENSIONS])
    for tab, dimension in zip(tabs, SWOT_DIMENSIONS):
        with tab:
            summary_subset = (
                edited_summary[edited_summary["Dimensão"] == dimension]
                .sort_values(["Quantidade", "Grupo ID"], ascending=[False, True], kind="stable")
                .reset_index(drop=True)
            )
            mapping_subset = (
                edited_mapping[edited_mapping["Dimensão"] == dimension]
                .sort_values(["Grupo ID", "Linha original"], kind="stable")
                .reset_index(drop=True)
            )

            left, right = st.columns([1, 1.4])
            with left:
                st.markdown("#### Frequência dos conceitos")
                if summary_subset.empty:
                    st.warning("Nenhum dado válido foi encontrado nesta dimensão.")
                else:
                    chart_data = summary_subset.set_index("Conceito agrupado")[["Quantidade"]]
                    st.bar_chart(chart_data, horizontal=True)
            with right:
                st.markdown("#### Resumo")
                st.dataframe(summary_subset, hide_index=True, use_container_width=True)

            st.markdown("#### Dado bruto e conceito correspondente")
            st.dataframe(
                mapping_subset[["Linha original", "Dado bruto", "Grupo ID", "Conceito agrupado"]],
                hide_index=True,
                use_container_width=True,
            )

    excel_bytes = build_excel_bytes(
        edited_mapping,
        edited_summary,
        config_by_dimension=configs,
        source_filename=filename,
    )
    st.download_button(
        "Baixar análise completa em Excel",
        data=excel_bytes,
        file_name="analise_matriz_swot.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
        use_container_width=True,
    )


show_intro()
prepare_nltk()

uploaded_file = st.file_uploader(
    "Envie o arquivo Excel",
    type=["xlsx", "xls"],
    accept_multiple_files=False,
)

if uploaded_file is not None:
    uploaded_bytes = uploaded_file.getvalue()
    file_signature = hashlib.sha256(uploaded_bytes).hexdigest()
    previous_analysis = st.session_state.get("swot_analysis")
    if previous_analysis and previous_analysis.get("file_signature") != file_signature:
        st.session_state.pop("swot_analysis", None)
        st.session_state.pop("concept_editor", None)

    try:
        dataframe = read_excel_file(uploaded_bytes, uploaded_file.name)
    except Exception as error:
        st.error(f"Não foi possível ler o arquivo: {error}")
        st.stop()

    if dataframe.empty:
        st.error("O arquivo não contém dados.")
        st.stop()

    st.success(f"Arquivo carregado: {uploaded_file.name}")
    st.markdown("#### Prévia dos dados")
    st.dataframe(dataframe.head(20), hide_index=True, use_container_width=True)

    inferred_mapping = infer_column_mapping(dataframe.columns)
    available_columns = ["Não selecionar"] + list(dataframe.columns)

    st.sidebar.header("Configuração")
    st.sidebar.caption(
        "A similaridade controla o quanto os textos precisam estar próximos para formar um grupo."
    )
    similarity_threshold = st.sidebar.slider(
        "Limiar de similaridade",
        min_value=0.50,
        max_value=0.90,
        value=0.72,
        step=0.01,
        help="Valores maiores criam grupos mais específicos; valores menores consolidam mais textos.",
    )

    st.sidebar.markdown("##### Máximo de conceitos por dimensão")
    max_concepts = {
        dimension: st.sidebar.number_input(
            SWOT_PLURAL[dimension],
            min_value=1,
            max_value=15,
            value=15,
            step=1,
            key=f"max_{dimension}",
        )
        for dimension in SWOT_DIMENSIONS
    }

    st.markdown("#### Associação das colunas")
    st.caption("Confira se cada dimensão SWOT está associada à coluna correta do seu Excel.")
    mapping_columns = st.columns(4)
    selected_mapping = {}
    for container, dimension in zip(mapping_columns, SWOT_DIMENSIONS):
        inferred = inferred_mapping.get(dimension)
        default_value = inferred if inferred in dataframe.columns else "Não selecionar"
        with container:
            selected = st.selectbox(
                SWOT_PLURAL[dimension],
                options=available_columns,
                index=safe_default_index(available_columns, default_value),
                key=f"column_{dimension}_{uploaded_file.name}",
            )
            selected_mapping[dimension] = None if selected == "Não selecionar" else selected

    selected_columns = [column for column in selected_mapping.values() if column is not None]
    duplicate_columns = len(selected_columns) != len(set(selected_columns))
    missing_dimensions = [dimension for dimension, column in selected_mapping.items() if column is None]

    if duplicate_columns:
        st.error("Cada dimensão SWOT deve usar uma coluna diferente.")
    if missing_dimensions:
        st.warning(
            "Selecione as quatro colunas antes de iniciar: "
            + ", ".join(SWOT_PLURAL[dimension] for dimension in missing_dimensions)
            + "."
        )

    analyze_button = st.button(
        "Analisar matriz SWOT",
        type="primary",
        disabled=duplicate_columns or bool(missing_dimensions),
        use_container_width=True,
    )

    if analyze_button:
        configs = {
            dimension: AnalysisConfig(
                similarity_threshold=similarity_threshold,
                max_concepts=int(max_concepts[dimension]),
                model_name=MODEL_NAME,
            )
            for dimension in SWOT_DIMENSIONS
        }

        try:
            with st.spinner(
                "Carregando o modelo semântico e agrupando os dados. Na primeira execução, "
                "o modelo será baixado para o servidor."
            ):
                model = load_model(MODEL_NAME)
                mapping_df, summary_df = analyze_swot_dataframe(
                    dataframe,
                    selected_mapping,
                    model,
                    configs,
                )
        except Exception as error:
            st.exception(error)
            st.stop()

        if mapping_df.empty:
            st.error("Não foram encontrados textos válidos nas colunas selecionadas.")
        else:
            st.session_state["swot_analysis"] = {
                "mapping": mapping_df,
                "summary": summary_df,
                "configs": configs,
                "filename": uploaded_file.name,
                "file_signature": file_signature,
            }
            # Reinicia o editor para não reutilizar dados de uma análise anterior.
            st.session_state.pop("concept_editor", None)
            st.rerun()

render_results()
