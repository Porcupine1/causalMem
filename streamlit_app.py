"""Read-only CausalMem graph workbench."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parent
MEMORY_STORE_PATH = ROOT / ".cache" / "causalmem" / "memories.sqlite"
EXPERIMENT_RESULTS_PATH = ROOT / "results"
VISIBLE_EXPERIMENT_RESULTS_PATH = EXPERIMENT_RESULTS_PATH / "fresh_ablation_gpt54_20260511T0505Z"
# Allow `streamlit run streamlit_app.py` from a checkout before the package is
# installed in editable mode.
sys.path.insert(0, str(ROOT / "src"))

from causalmem.amabench import format_trajectory, load_episode
from causalmem.baselines import BASELINE_MODES
from causalmem.chunker import count_tokens
from causalmem.dataset_processor import (
    download_dataset,
    matching_episode_count,
    process_dataset_batch,
)
from causalmem.dataset_registry import DatasetInfo, discover_datasets
from causalmem.embedding_engine import DEFAULT_EMBEDDING_MODEL, OPENAI_EMBEDDING_MODELS
from causalmem.evaluation import (
    aggregate_rows as evaluation_aggregate_rows,
    evaluation_key,
    manual_retrieve,
    run_evaluation,
    summarize_records,
)
from causalmem.graph_export import edge_table_rows, event_table_rows, export_graph, trace_table_rows
from causalmem.llm_client import CachedOpenAIClient, DEFAULT_OPENAI_MODEL, OPENAI_CHAT_MODELS
from causalmem.memory_store import MemoryStore
from causalmem.method import CausalMemMethod
from causalmem.retriever import RetrievalIndex, retrieve_details


SAMPLE_TRACE = """Turn 1
Action: collect wood
Observation: Inventory changed: wood 0 -> 3.

Turn 2
Action: inspect recipe
Observation: A workbench requires wood.

Turn 3
Action: craft workbench
Observation: The agent used wood to craft a workbench.
"""


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="CausalMem Workbench", layout="wide")
    _inject_styles(st)
    st.caption("Causal memory research workbench")
    st.title("CausalMem Workbench")
    st.write("Build persistent causal memories from datasets, inspect graphs, and compare retrieval modes against benchmark references.")

    build_tab, results_tab, experiments_tab, debug_tab = st.tabs(["Workspace", "Evaluation", "Experiments", "Manual Debug"])
    with build_tab:
        _render_memory_graph_tab(st)
    with results_tab:
        _render_results_tab(st)
    with experiments_tab:
        _render_experiments_tab(st)
    with debug_tab:
        _render_manual_debug_tab(st)


def _render_memory_graph_tab(st: Any) -> None:
    _render_memory_store_section(st)
    st.divider()
    setup = _render_experiment_setup(st)

    # Keep the latest constructed memory in session state so changing tabs or
    # graph filters does not rebuild the trajectory on every Streamlit rerun.
    if setup["build"] or "memory" not in st.session_state:
        with st.spinner("Constructing causal memory..."):
            method = CausalMemMethod(
                use_llm=setup["use_llm"],
                model=setup["model"],
                embedding_model=setup["embedding_model"],
                chunk_size=setup["chunk_size"],
                chunk_overlap=setup["chunk_overlap"],
            )
            st.session_state.memory = method.memory_construction(setup["trajectory"], task=setup["task"])
            st.session_state.default_question = setup["default_question"]

    memory = st.session_state.memory
    default_question = st.session_state.get("default_question", setup["default_question"])
    if memory.metadata.get("extractor") == "heuristic_fallback":
        st.warning(f"OpenAI extraction fell back to the local heuristic extractor: {memory.metadata.get('llm_error', 'unknown error')}")

    _render_memory_summary(st, memory)

    analysis_tabs = st.tabs(["Graph", "Construction", "Retrieval", "Evidence Tables"])
    with analysis_tabs[0]:
        _render_graph_workspace(st, memory)
    with analysis_tabs[1]:
        _render_construction_analysis(st, memory)
    with analysis_tabs[2]:
        _render_retrieval(st, memory, default_question)
    with analysis_tabs[3]:
        _render_evidence_tables(st, memory)


def _render_memory_store_section(st: Any) -> None:
    _section_header(st, "Memory Store", "Select, download, process, and resume dataset memory construction.")
    store = _memory_store()
    dataset = _dataset_selector(st, "workspace_dataset")
    if dataset.exists:
        store.register_dataset(dataset.to_record())

    status_total = dataset.row_count if dataset.exists else 0
    status = store.processing_status(dataset.id, status_total) if dataset.exists else {"status": dataset.status, "processed": 0, "total": 0, "remaining": 0, "errors": 0}
    _render_stat_strip(
        st,
        [
            ("Dataset status", status["status"]),
            ("Rows", dataset.row_count),
            ("Processed", status["processed"]),
            ("Remaining", status["remaining"]),
            ("Errors", status["errors"]),
        ],
    )
    if status.get("last_error"):
        _render_processing_error(st, status["last_error"])

    if not dataset.exists:
        if dataset.download_url:
            if st.button("Download dataset", type="primary", key="download_dataset"):
                with st.spinner(f"Downloading {dataset.display_name}..."):
                    downloaded = download_dataset(dataset)
                    store.register_dataset(downloaded.to_record())
                    st.success(f"Downloaded {downloaded.display_name}.")
                    st.rerun()
        else:
            st.info("This local dataset path is not present and has no download URL.")
        return

    controls = st.columns([0.14, 0.15, 0.10, 0.12, 0.22, 0.27], gap="large")
    space_options = ["All"] + list(dataset.spaces or store.list_spaces(dataset.id) or ["all"])
    space_id = controls[0].selectbox("Space", space_options, key="workspace_space")
    task_options = ["All"] + list(dataset.task_types or store.list_task_types(dataset.id, space_id))
    task_type = controls[1].selectbox("Task type", task_options, key="workspace_task_type")
    batch_size = int(controls[2].number_input("Batch size", min_value=1, max_value=200, value=5, step=1))
    use_llm = controls[3].toggle("LLM build", value=True, help="Uses backend credentials.")
    model = _openai_chat_model_selector(controls[4], key="workspace_openai_model")
    embedding_model = _embedding_model_selector(controls[5])

    matching_total = matching_episode_count(dataset, None if space_id == "All" else space_id, None if task_type == "All" else task_type)
    filtered_status = store.processing_status(dataset.id, matching_total, space_id, task_type)
    if matching_total:
        progress_value = min(filtered_status["processed"] / matching_total, 1.0)
        st.progress(progress_value, text=f"{filtered_status['processed']} of {matching_total} selected episodes processed")
    else:
        st.info("No episodes match the current filters.")

    action_cols = st.columns(4)
    process_next = action_cols[0].button("Process next batch", type="primary", key="process_next_batch")
    process_all = action_cols[1].button("Process all remaining", key="process_all_remaining")
    pause_one = action_cols[2].button("Pause after current episode", key="pause_after_current")
    rebuild = action_cols[3].button("Rebuild selected space", key="rebuild_selected_space")

    if process_next or process_all or pause_one or rebuild:
        progress_box = st.empty()

        def on_progress(update: Dict[str, Any]) -> None:
            label = f"{update.get('status')} episode {update.get('episode_id')} | {update.get('space_id')} | {update.get('task_type')}"
            progress_box.info(label)

        with st.spinner("Processing dataset memories..."):
            result = process_dataset_batch(
                store=store,
                dataset=dataset,
                batch_size=None if process_all or rebuild else 1 if pause_one else batch_size,
                space_id=None if space_id == "All" else space_id,
                task_type=None if task_type == "All" else task_type,
                rebuild=rebuild,
                use_llm=use_llm,
                model=model,
                embedding_model=embedding_model,
                progress_callback=on_progress,
            )
        # Processing state is already persisted in SQLite; rerun just refreshes
        # the dataset controls and progress indicators.
        st.success(
            f"Processed {result['processed']} episodes, skipped {result['skipped']}, errors {result['errors']}."
        )
        st.rerun()


def _memory_store() -> MemoryStore:
    return MemoryStore(MEMORY_STORE_PATH)


def _openai_chat_model_selector(container: Any, key: str, label: str = "OpenAI model") -> str:
    options = [model["id"] for model in OPENAI_CHAT_MODELS]
    labels = {model["id"]: model["label"] for model in OPENAI_CHAT_MODELS}
    default_index = options.index(DEFAULT_OPENAI_MODEL) if DEFAULT_OPENAI_MODEL in options else 0
    return str(
        container.selectbox(
            label,
            options,
            index=default_index,
            format_func=lambda model_id: labels.get(str(model_id), str(model_id)),
            key=key,
        )
    )


def _embedding_model_selector(container: Any, key: str = "workspace_embedding_model") -> str:
    options = [model["id"] for model in OPENAI_EMBEDDING_MODELS]
    default_index = options.index(DEFAULT_EMBEDDING_MODEL) if DEFAULT_EMBEDDING_MODEL in options else 0
    return str(
        container.selectbox(
            "Embedding model",
            options,
            index=default_index,
            key=key,
        )
    )


def _render_processing_error(st: Any, error: Dict[str, Any]) -> None:
    episode = error.get("episode_id") or error.get("episode_index")
    message = str(error.get("error", ""))
    if _is_token_limit_error(message):
        st.info(
            f"Episode {episode} previously exceeded the OpenAI request token limit. "
            "Current builds cap the LLM extraction input automatically; process the next batch to retry it."
        )
        with st.expander("Previous error details", expanded=False):
            st.code(message)
        return
    st.warning(f"Last processing error for episode {episode}: {message}")


def _is_token_limit_error(message: str) -> bool:
    text = str(message).lower()
    return (
        "max_tokens_per_request" in text
        or "maximum context length" in text
        or ("requested" in text and "tokens" in text and "max" in text)
    )


def _available_datasets() -> List[DatasetInfo]:
    return discover_datasets(ROOT)


def _dataset_selector(st: Any, key: str) -> DatasetInfo:
    datasets = _available_datasets()
    labels = [f"{dataset.display_name} ({dataset.status})" for dataset in datasets]
    selected = st.selectbox("Dataset", list(range(len(datasets))), format_func=lambda idx: labels[idx], key=key)
    return datasets[int(selected)]


def _render_experiment_setup(st: Any) -> Dict[str, Any]:
    expanded = "memory" not in st.session_state
    with st.expander("Experiment setup", expanded=expanded):
        source_col, settings_col = st.columns([0.55, 0.45], gap="large")
        default_question = "Why could the agent craft a workbench?"

        with source_col:
            _section_header(st, "Trace Source", "Trajectory and task under study.")
            data_source = st.radio("Data source", ["Sample / paste", "AMA-Bench JSONL"], horizontal=True)
            if data_source == "AMA-Bench JSONL":
                dataset_path = Path(st.text_input("Dataset path", value="data/test/open_end_qa_set.jsonl"))
                index_cols = st.columns(2)
                episode_index = index_cols[0].number_input("Episode", min_value=0, value=0, step=1)
                qa_index = index_cols[1].number_input("QA pair", min_value=0, value=0, step=1)
                if dataset_path.exists():
                    episode = load_episode(dataset_path, int(episode_index))
                    qa_pairs = episode.get("qa_pairs", [])
                    qa = qa_pairs[int(qa_index)] if isinstance(qa_pairs, list) and int(qa_index) < len(qa_pairs) else {}
                    task = str(episode.get("task", ""))
                    trajectory = format_trajectory(episode.get("trajectory", ""))
                    default_question = str(qa.get("question", default_question))
                    _render_episode_meta(st, episode, qa)
                    if qa.get("answer"):
                        with st.expander("Reference answer", expanded=False):
                            st.write(qa.get("answer"))
                else:
                    st.warning(f"File not found: {dataset_path}")
                    task = "Craft a workbench"
                    trajectory = SAMPLE_TRACE
                trajectory = st.text_area("Trajectory", value=trajectory, height=260)
            else:
                task = st.text_input("Task", value="Craft a workbench")
                trajectory = st.text_area("Trajectory", value=SAMPLE_TRACE, height=300)

        with settings_col:
            _section_header(st, "Construction", "Compression, extraction, and chunking settings.")
            use_llm = st.toggle(
                "Use OpenAI extraction",
                value=False,
                help="Uses the backend OpenAI configuration. When off, the deterministic local extractor is used.",
            )
            model = DEFAULT_OPENAI_MODEL
            if use_llm:
                model = _openai_chat_model_selector(st, key="experiment_openai_model")
                st.caption("Credentials are loaded by the backend configuration.")
            embedding_model = _embedding_model_selector(st, key="experiment_embedding_model")
            chunk_cols = st.columns(2)
            chunk_size = int(
                chunk_cols[0].number_input(
                    "Chunk size tokens",
                    min_value=32,
                    max_value=8000,
                    value=800,
                    step=32,
                )
            )
            chunk_overlap = int(
                chunk_cols[1].number_input(
                    "Overlap tokens",
                    min_value=0,
                    max_value=max(chunk_size - 1, 0),
                    value=min(80, max(chunk_size - 1, 0)),
                    step=16,
                )
            )
            _render_stat_strip(
                st,
                [
                    ("Trace tokens", count_tokens(trajectory)),
                    ("Chunk budget", chunk_size),
                    ("Overlap", chunk_overlap),
                ],
            )
            build = st.button("Build memory", type="primary", width="stretch")

    return {
        "task": task,
        "trajectory": trajectory,
        "default_question": default_question,
        "use_llm": use_llm,
        "model": model,
        "embedding_model": embedding_model,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "build": build,
    }


def _render_memory_summary(st: Any, memory: Any) -> None:
    _section_header(st, "Run Summary", "Constructed memory state for the current trajectory.")
    counts = memory.edge_counts()
    metric_cols = st.columns(6, gap="medium")
    _metric_card(metric_cols[0], "Events", len(memory.events), "parsed turns")
    _metric_card(metric_cols[1], "Chunks", len(memory.chunks), "token windows")
    _metric_card(metric_cols[2], "State Records", len(memory.state_records), "compressed facts")
    _metric_card(metric_cols[3], "Embeddings", len(memory.embeddings), "index entries")
    _metric_card(metric_cols[4], "High", counts.get("high", 0), "verified edges")
    _metric_card(metric_cols[5], "Rejected", counts.get("rejected", 0), "failed checks")


def _render_graph_workspace(st: Any, memory: Any) -> None:
    control_col, graph_col = st.columns([0.28, 0.72], gap="large")
    with control_col:
        _section_header(st, "Graph Filters", "Visible edge set.")
        hide_rejected = st.checkbox("Hide rejected", value=True)
        verified_only = st.checkbox("Verified only", value=False)
        confidences = st.multiselect(
            "Confidence bands",
            ["high", "medium", "low", "rejected", "unscored"],
            default=["high", "medium", "low"],
        )
        relation_types = st.multiselect(
            "Relation types",
            ["causes", "enables", "prevents", "overrides", "updates", "depends_on", "temporal"],
            default=["causes", "enables", "prevents", "overrides", "updates", "depends_on"],
        )
        include_temporal = "temporal" in relation_types
        _render_graph_legend(st)

    graph = export_graph(
        memory,
        hide_rejected=hide_rejected,
        verified_only=verified_only,
        confidences=confidences,
        relation_types=relation_types,
        include_temporal=include_temporal,
    )
    with graph_col:
        _section_header(st, "Final Causal Graph", "Hover nodes and edges for event, evidence, and verifier detail.")
        selected_graph_item = _render_interactive_memory_graph(st, memory, graph)
        _render_graph_selection_detail(st, memory, selected_graph_item)
        _render_stat_strip(
            st,
            [
                ("Visible nodes", graph["summary"]["node_count"]),
                ("Visible edges", graph["summary"]["edge_count"]),
                ("All edges", graph["summary"]["all_edge_count"]),
            ],
        )


def _render_construction_analysis(st: Any, memory: Any) -> None:
    left, right = st.columns([0.48, 0.52], gap="large")
    with left:
        _section_header(st, "Construction Trace", "Pipeline events recorded during memory construction.")
        st.dataframe(trace_table_rows(memory), width="stretch", hide_index=True, height=360)
    with right:
        _section_header(st, "Structured State", "State records parsed from compressed chunks.")
        st.dataframe(_state_rows(memory), width="stretch", hide_index=True, height=360)

    st.divider()
    _section_header(st, "Token Chunks", "Chunk windows and compressed state text.")
    st.dataframe(_chunk_rows(memory), width="stretch", hide_index=True)
    for chunk in memory.chunks:
        with st.expander(f"{chunk.id}: turns {chunk.turn_start}-{chunk.turn_end} | {chunk.metadata.get('token_count', count_tokens(chunk.text))} tokens"):
            cols = st.columns(2, gap="large")
            cols[0].text_area("Chunk text", chunk.text, height=220, disabled=True, key=f"chunk_text_{chunk.id}")
            cols[1].text_area("Compressed state", chunk.compressed_state, height=220, disabled=True, key=f"chunk_state_{chunk.id}")


def _render_evidence_tables(st: Any, memory: Any) -> None:
    table_tabs = st.tabs(["Events", "Edges", "Verifier Flags", "Evidence", "Trace"])
    with table_tabs[0]:
        _section_header(st, "Events", "Parsed action-observation units.")
        st.dataframe(event_table_rows(memory), width="stretch", hide_index=True)
    with table_tabs[1]:
        _section_header(st, "Edges", "Candidate links with verification labels.")
        st.dataframe(edge_table_rows(memory), width="stretch", hide_index=True)
    with table_tabs[2]:
        _section_header(st, "Verifier Flags", "Per-edge verification diagnostics.")
        _render_flag_table(st, memory)
    with table_tabs[3]:
        _section_header(st, "Evidence Inspector", "One edge at a time.")
        _render_evidence(st, memory)
    with table_tabs[4]:
        _section_header(st, "Raw Trace", "Construction provenance rows.")
        st.dataframe(trace_table_rows(memory), width="stretch", hide_index=True)


def _render_episode_meta(st: Any, episode: Dict[str, Any], qa: Dict[str, Any]) -> None:
    cols = st.columns(5)
    cols[0].metric("Episode", episode.get("episode_id", ""))
    cols[1].metric("Domain", episode.get("domain", ""))
    cols[2].metric("Task", episode.get("task_type", ""))
    cols[3].metric("Turns", episode.get("num_turns", ""))
    cols[4].metric("QA", qa.get("type", ""))


def _render_stat_strip(st: Any, stats: List[tuple[str, Any]]) -> None:
    cols = st.columns(max(len(stats), 1))
    for col, (label, value) in zip(cols, stats):
        col.metric(label, value)


def _render_graph_legend(st: Any) -> None:
    st.caption("Legend")
    st.markdown(
        """
        <ul class="cm-legend-list" aria-label="Graph edge confidence legend">
          <li><span class="cm-legend-line cm-legend-high"></span><span>High</span></li>
          <li><span class="cm-legend-line cm-legend-medium"></span><span>Medium</span></li>
          <li><span class="cm-legend-line cm-legend-low"></span><span>Low</span></li>
          <li><span class="cm-legend-line cm-legend-rejected"></span><span>Rejected</span></li>
        </ul>
        """,
        unsafe_allow_html=True,
    )


def _render_interactive_memory_graph(st: Any, memory: Any, graph: Dict[str, Any]) -> Optional[Any]:
    elements = _final_graph_elements(memory, graph)
    if not elements["nodes"]:
        st.info("No graph nodes match the current filters.")
        return None

    import streamlit.components.v1 as components

    components.html(_vis_network_graph_html(elements), height=540)
    return None


def _vis_network_graph_html(elements: Dict[str, List[Dict[str, Any]]]) -> str:
    payload = {
        "nodes": [
            {
                "id": node["id"],
                "label": node["label"],
                "value": node["size"],
                "color": {
                    "background": "#6ea5cf",
                    "border": "#2f6f9f",
                    "highlight": {"background": "#88c4ee", "border": "#1f5f8f"},
                },
                "font": {"color": "#172033", "size": 14, "face": "Inter, system-ui, sans-serif"},
                "shape": "dot",
                "tooltip": node["title"],
            }
            for node in elements["nodes"]
        ],
        "edges": [
            {
                "id": edge["id"],
                "from": edge["source"],
                "to": edge["target"],
                "label": edge["label"],
                "color": {"color": edge["color"], "highlight": edge["color"], "hover": edge["color"]},
                "dashes": edge["dashes"],
                "width": edge["width"],
                "arrows": {"to": {"enabled": True, "scaleFactor": 0.75}},
                "smooth": {"enabled": True, "type": "dynamic", "roundness": 0.45},
                "font": {"color": "#27364b", "size": 12, "strokeWidth": 4, "strokeColor": "#f8fbff"},
                "tooltip": edge["title"],
            }
            for edge in elements["edges"]
        ],
    }
    data_json = _json_for_html(payload)
    return f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <script src="https://cdn.jsdelivr.net/npm/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
  <style>
    html, body {{
      height: 100%;
      margin: 0;
      overflow: hidden;
      background: transparent;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    .cm-graph-shell {{
      position: relative;
      height: 520px;
      overflow: hidden;
      border: 1px solid rgba(56, 189, 248, 0.48);
      border-radius: 18px;
      background:
        radial-gradient(circle at 18% 12%, rgba(14, 165, 233, 0.13), transparent 30%),
        radial-gradient(circle at 82% 24%, rgba(99, 102, 241, 0.10), transparent 34%),
        linear-gradient(135deg, #f8fbff 0%, #edf6fb 50%, #f7fbff 100%);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.88), 0 18px 45px rgba(15, 23, 42, 0.10);
    }}
    #cm-vis-graph {{
      width: 100%;
      height: 100%;
    }}
    .cm-tooltip {{
      position: absolute;
      z-index: 20;
      display: none;
      width: min(430px, calc(100% - 36px));
      max-height: 315px;
      overflow-y: auto;
      overscroll-behavior: contain;
      padding: 14px 15px 16px;
      border: 1px solid rgba(148, 163, 184, 0.34);
      border-radius: 16px;
      background: rgba(255, 255, 255, 0.95);
      color: #172033;
      box-shadow: 0 24px 65px rgba(15, 23, 42, 0.24), 0 0 0 1px rgba(255, 255, 255, 0.64) inset;
      backdrop-filter: blur(16px) saturate(1.25);
      scrollbar-width: thin;
      scrollbar-color: rgba(59, 130, 246, 0.45) transparent;
    }}
    .cm-tooltip.visible {{
      display: block;
      animation: cmTooltipIn 120ms ease-out;
    }}
    .cm-tooltip::-webkit-scrollbar {{
      width: 8px;
    }}
    .cm-tooltip::-webkit-scrollbar-thumb {{
      border-radius: 999px;
      background: rgba(59, 130, 246, 0.42);
    }}
    .cm-tooltip h3 {{
      margin: 0 0 10px;
      color: #0f172a;
      font-size: 14px;
      font-weight: 800;
      letter-spacing: -0.01em;
    }}
    .cm-tooltip-row {{
      display: grid;
      gap: 4px;
      padding: 9px 0;
      border-top: 1px solid rgba(226, 232, 240, 0.9);
    }}
    .cm-tooltip-key {{
      color: #64748b;
      font-size: 10px;
      font-weight: 800;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }}
    .cm-tooltip-value {{
      color: #1e293b;
      font-size: 12px;
      line-height: 1.45;
      white-space: pre-wrap;
    }}
    .cm-load-error {{
      display: none;
      position: absolute;
      inset: 18px;
      place-items: center;
      padding: 24px;
      border: 1px dashed rgba(148, 163, 184, 0.7);
      border-radius: 16px;
      color: #475569;
      background: rgba(255, 255, 255, 0.68);
      text-align: center;
      font-size: 13px;
      line-height: 1.5;
    }}
    @keyframes cmTooltipIn {{
      from {{ opacity: 0; transform: translateY(4px) scale(0.985); }}
      to {{ opacity: 1; transform: translateY(0) scale(1); }}
    }}
  </style>
</head>
<body>
  <div class="cm-graph-shell">
    <div id="cm-vis-graph"></div>
    <div id="cm-tooltip" class="cm-tooltip" role="status" aria-live="polite"></div>
    <div id="cm-load-error" class="cm-load-error">
      Could not load Vis Network. Check network access to jsDelivr or install a local Vis Network bundle.
    </div>
  </div>
  <script id="cm-graph-data" type="application/json">{data_json}</script>
  <script>
    (() => {{
      const data = JSON.parse(document.getElementById("cm-graph-data").textContent);
      const container = document.getElementById("cm-vis-graph");
      const shell = document.querySelector(".cm-graph-shell");
      const tooltip = document.getElementById("cm-tooltip");
      const loadError = document.getElementById("cm-load-error");
      let hideTimer = null;
      let lastPointer = {{ x: 24, y: 24 }};

      if (!window.vis || !window.vis.Network) {{
        loadError.style.display = "grid";
        return;
      }}

      function esc(value) {{
        return String(value ?? "").replace(/[&<>"']/g, (char) => ({{
          "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
        }}[char]));
      }}

      function tooltipMarkup(title) {{
        const lines = String(title || "").split("\\n");
        const heading = esc(lines.shift() || "Details");
        const rows = lines.map((line) => {{
          const splitAt = line.indexOf(":");
          if (splitAt === -1) {{
            return `<div class="cm-tooltip-row"><div class="cm-tooltip-value">${{esc(line)}}</div></div>`;
          }}
          const key = esc(line.slice(0, splitAt));
          const value = esc(line.slice(splitAt + 1).trim());
          return `<div class="cm-tooltip-row"><div class="cm-tooltip-key">${{key}}</div><div class="cm-tooltip-value">${{value}}</div></div>`;
        }}).join("");
        return `<h3>${{heading}}</h3>${{rows}}`;
      }}

      function positionTooltip(clientX, clientY) {{
        const rect = shell.getBoundingClientRect();
        tooltip.style.left = "0px";
        tooltip.style.top = "0px";
        const tipRect = tooltip.getBoundingClientRect();
        let x = clientX - rect.left + 18;
        let y = clientY - rect.top + 18;
        if (x + tipRect.width > rect.width - 12) x = rect.width - tipRect.width - 12;
        if (y + tipRect.height > rect.height - 12) y = rect.height - tipRect.height - 12;
        tooltip.style.left = `${{Math.max(12, x)}}px`;
        tooltip.style.top = `${{Math.max(12, y)}}px`;
      }}

      function showTooltip(title) {{
        clearTimeout(hideTimer);
        tooltip.innerHTML = tooltipMarkup(title);
        tooltip.classList.add("visible");
        positionTooltip(lastPointer.x, lastPointer.y);
      }}

      function scheduleHide() {{
        clearTimeout(hideTimer);
        hideTimer = setTimeout(() => tooltip.classList.remove("visible"), 620);
      }}

      shell.addEventListener("mousemove", (event) => {{
        lastPointer = {{ x: event.clientX, y: event.clientY }};
      }});
      tooltip.addEventListener("mouseenter", () => clearTimeout(hideTimer));
      tooltip.addEventListener("mouseleave", scheduleHide);

      const nodes = new vis.DataSet(data.nodes);
      const edges = new vis.DataSet(data.edges);
      const network = new vis.Network(container, {{ nodes, edges }}, {{
        autoResize: true,
        layout: {{ improvedLayout: true, randomSeed: 7 }},
        interaction: {{
          hover: true,
          hoverConnectedEdges: true,
          navigationButtons: true,
          keyboard: true,
          tooltipDelay: 999999
        }},
        physics: {{
          enabled: true,
          solver: "forceAtlas2Based",
          forceAtlas2Based: {{
            gravitationalConstant: -70,
            centralGravity: 0.015,
            springLength: 145,
            springConstant: 0.075,
            damping: 0.55,
            avoidOverlap: 0.82
          }},
          stabilization: {{ enabled: true, iterations: 280, fit: true }}
        }},
        nodes: {{
          borderWidth: 1.5,
          borderWidthSelected: 2.5,
          scaling: {{ min: 22, max: 34 }},
          shadow: {{ enabled: true, color: "rgba(37, 99, 235, 0.18)", size: 18, x: 0, y: 8 }}
        }},
        edges: {{
          selectionWidth: 1.4,
          hoverWidth: 1.2,
          shadow: {{ enabled: true, color: "rgba(15, 23, 42, 0.13)", size: 5, x: 0, y: 2 }}
        }}
      }});

      network.on("hoverNode", (params) => showTooltip(nodes.get(params.node)?.tooltip));
      network.on("hoverEdge", (params) => showTooltip(edges.get(params.edge)?.tooltip));
      network.on("blurNode", scheduleHide);
      network.on("blurEdge", scheduleHide);
      network.on("dragStart", () => tooltip.classList.remove("visible"));
      network.once("stabilizationIterationsDone", () => {{
        network.setOptions({{ physics: {{ enabled: false }} }});
        network.fit({{ animation: {{ duration: 280, easingFunction: "easeInOutQuad" }} }});
      }});
    }})();
  </script>
</body>
</html>
"""


def _json_for_html(value: Any) -> str:
    return json.dumps(value).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _final_graph_elements(memory: Any, graph: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    event_map = {event.id: event for event in memory.events}
    visible_node_ids = {node["id"] for node in graph.get("nodes", [])}
    # Match the export filters exactly. Multiple edges can share endpoints, so
    # relation, confidence, and score are part of the visibility key.
    visible_edge_pairs = {
        (edge["source"], edge["target"], edge["relation"], edge["confidence"], edge["score"])
        for edge in graph.get("edges", [])
    }

    nodes = []
    for node in graph.get("nodes", []):
        event = event_map.get(node["id"])
        turn = node.get("turn_index", "")
        if event is not None:
            turn = event.metadata.get("turn_number", event.turn_index)
        nodes.append(
            {
                "id": node["id"],
                "label": f"{node['id']}\nturn {turn}",
                "color": "#6ea5cf",
                "size": 26,
                "title": _event_hover_title(event, node),
            }
        )

    edges = []
    for edge in memory.edges:
        key = (edge.source, edge.target, edge.relation, edge.confidence, edge.score)
        if edge.source not in visible_node_ids or edge.target not in visible_node_ids:
            continue
        if key not in visible_edge_pairs:
            continue
        edges.append(
            {
                "id": f"{edge.source}->{edge.target}:{edge.relation}:{edge.confidence}:{edge.score}",
                "source": edge.source,
                "target": edge.target,
                "label": f"{edge.relation}\n{edge.confidence}:{edge.score}",
                "color": _confidence_color(edge.confidence),
                "dashes": edge.confidence == "rejected",
                "width": 3 if edge.confidence == "high" else 2,
                "title": _edge_hover_title(edge, event_map),
            }
        )
    return {"nodes": nodes, "edges": edges}


def _render_graph_selection_detail(st: Any, memory: Any, selected_graph_item: Optional[Any]) -> None:
    selection_id = _selection_id(selected_graph_item)
    detail = _final_selection_detail(memory, selection_id) if selection_id else None
    if not detail:
        return
    with st.expander("Selected graph item", expanded=True):
        st.markdown(f"**{detail['title']}**")
        if detail.get("text"):
            st.text_area("Detail", detail["text"], height=150, disabled=True, key=f"graph_detail_{detail['id']}")
        st.json(detail.get("metadata", {}))


def _event_hover_title(event: Any, node: Dict[str, Any]) -> str:
    if event is None:
        return _tooltip_text("Event", {"id": node.get("id", ""), "text": node.get("text", "")})
    return _tooltip_text(
        f"Event {event.id}",
        {
            "turn": event.metadata.get("turn_number", event.turn_index),
            "turn index": event.turn_index,
            "action": event.action or "(none)",
            "observation": event.observation or "(none)",
            "text": event.text,
            "source span": event.source_span,
        },
    )


def _edge_hover_title(edge: Any, event_map: Optional[Dict[str, Any]] = None) -> str:
    flags = ", ".join(f"{key}={value}" for key, value in edge.verifier_flags.items())
    event_map = event_map or {}
    source = event_map.get(edge.source)
    target = event_map.get(edge.target)
    metadata = ", ".join(f"{key}={value}" for key, value in edge.metadata.items())
    return _tooltip_text(
        f"{edge.source} -> {edge.target}",
        {
            "relation": edge.relation,
            "confidence": edge.confidence,
            "score": edge.score,
            "rationale": edge.rationale or "(none)",
            "evidence": edge.evidence or "(none)",
            "source event": source.text if source is not None else edge.source,
            "target event": target.text if target is not None else edge.target,
            "verifier flags": flags or "(none)",
            "metadata": metadata or "(none)",
        },
    )


def _tooltip_text(title: str, fields: Dict[str, Any]) -> str:
    rows = [str(title)]
    for key, value in fields.items():
        rows.append(f"{key}: {value}")
    return "\n".join(rows)


def _confidence_color(confidence: str) -> str:
    colors = {
        "high": "#1f9d55",
        "medium": "#d97706",
        "low": "#6b7280",
        "rejected": "#dc2626",
        "unscored": "#64748b",
    }
    return colors.get(confidence, colors["unscored"])


def _selection_id(value: Optional[Any]) -> Optional[str]:
    # streamlit-agraph has returned different selection shapes across versions;
    # normalize the few forms this app needs to support.
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("id", "node", "source", "target"):
            if value.get(key):
                return str(value[key])
    if isinstance(value, list) and value:
        return _selection_id(value[0])
    return None


def _final_selection_detail(memory: Any, selection_id: str) -> Optional[Dict[str, Any]]:
    event_map = {event.id: event for event in memory.events}
    if selection_id in event_map:
        event = event_map[selection_id]
        return {
            "id": selection_id,
            "title": f"Event {event.id}",
            "text": event.source_span,
            "metadata": {
                "turn_index": event.turn_index,
                "action": event.action,
                "observation": event.observation,
                **dict(event.metadata),
            },
        }
    for edge in memory.edges:
        if selection_id.startswith(f"{edge.source}->{edge.target}:{edge.relation}"):
            return {
                "id": selection_id,
                "title": f"{edge.source} -> {edge.target} ({edge.relation})",
                "text": edge.evidence,
                "metadata": {
                    "confidence": edge.confidence,
                    "score": edge.score,
                    "rationale": edge.rationale,
                    "source_event": event_map.get(edge.source).text if event_map.get(edge.source) else edge.source,
                    "target_event": event_map.get(edge.target).text if event_map.get(edge.target) else edge.target,
                    "verifier_flags": edge.verifier_flags,
                    **dict(edge.metadata),
                },
            }
    return None


def _chunk_rows(memory: Any) -> List[Dict[str, Any]]:
    return [
        {
            "chunk": chunk.id,
            "turns": f"{chunk.turn_start}-{chunk.turn_end}",
            "events": ", ".join(chunk.event_ids),
            "tokens": chunk.metadata.get("token_count", count_tokens(chunk.text)),
            "compressed_chars": len(chunk.compressed_state),
            "state_preview": _preview(chunk.compressed_state),
        }
        for chunk in memory.chunks
    ]


def _state_rows(memory: Any) -> List[Dict[str, Any]]:
    return [
        {
            "id": record.id,
            "chunk": record.chunk_id,
            "entity": record.entity,
            "turns": f"{record.turn_start}-{record.turn_end}",
            "exact_time": record.exact_time or "",
            "state": record.state,
        }
        for record in memory.state_records
    ]


def _edge_flow_rows(memory: Any) -> List[Dict[str, Any]]:
    return [
        {
            "source": edge.source,
            "relation": edge.relation,
            "target": edge.target,
            "confidence": edge.confidence,
            "score": edge.score,
            "temporal_kind": edge.metadata.get("temporal_kind", ""),
            "proposer": edge.metadata.get("proposer", ""),
        }
        for edge in memory.edges
    ]


def _embedding_rows(memory: Any) -> List[Dict[str, Any]]:
    return [
        {
            "id": record.id,
            "kind": record.kind,
            "dimension": len(record.vector),
            "text_preview": _preview(record.text),
        }
        for record in memory.embeddings
    ]


def _render_flag_table(st: Any, memory: Any) -> None:
    rows = []
    for edge in memory.edges:
        for flag, value in edge.verifier_flags.items():
            rows.append(
                {
                    "source": edge.source,
                    "target": edge.target,
                    "relation": edge.relation,
                    "confidence": edge.confidence,
                    "flag": flag,
                    "value": value,
                }
            )
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True)
    else:
        st.info("No verifier flags were emitted for this memory graph.")


def _render_evidence(st: Any, memory: Any) -> None:
    if not memory.edges:
        st.info("No edges to inspect.")
        return
    labels = [
        f"{idx + 1}. {edge.source} -> {edge.target} | {edge.relation} | {edge.confidence}"
        for idx, edge in enumerate(memory.edges)
    ]
    selected = st.selectbox("Edge", labels)
    idx = labels.index(selected)
    edge = memory.edges[idx]
    detail_cols = st.columns([0.2, 0.8])
    detail_cols[0].metric("Score", edge.score)
    detail_cols[1].markdown(f"**Rationale**  \n{edge.rationale or '(none)'}")
    st.text_area("Evidence", edge.evidence, height=180, disabled=True)
    st.json(edge.verifier_flags)


def _render_retrieval(st: Any, memory: Any, default_question: str) -> None:
    _section_header(st, "Retrieval Comparison", "Same question, same memory, three retrieval modes.")
    question = st.text_input("Question", value=default_question)
    retrieval_cols = st.columns([0.24, 0.76], gap="large")
    top_k = retrieval_cols[0].slider("Top K events", min_value=1, max_value=10, value=5)
    include_medium = retrieval_cols[1].checkbox("Include medium-confidence edges in verified retrieval", value=True)
    if not question:
        return

    index = RetrievalIndex(memory)
    mode_details = {
        mode: retrieve_details(
            memory,
            question,
            mode=mode,
            top_k=top_k,
            include_medium=include_medium,
            index=index,
        )
        for mode in BASELINE_MODES
    }
    st.dataframe(_retrieval_summary_rows(mode_details), width="stretch", hide_index=True)

    mode_tabs = st.tabs([_format_mode(mode) for mode in BASELINE_MODES])
    for tab, mode in zip(mode_tabs, BASELINE_MODES):
        details = mode_details[mode]
        with tab:
            _render_stat_strip(
                st,
                [
                    ("Context chars", details["context_length"]),
                    ("Retrieved edges", len(details["edges"])),
                    ("Filtered edges", len(details["filtered_edges"])),
                ],
            )
            st.text_area("Context", details["context"], height=360, key=f"context_{mode}")
            edge_cols = st.columns(2, gap="large")
            with edge_cols[0]:
                st.markdown("**Retrieved edges**")
                st.dataframe(details["edges"], width="stretch", hide_index=True)
            with edge_cols[1]:
                st.markdown("**Filtered edges**")
                st.dataframe(details["filtered_edges"], width="stretch", hide_index=True)


def _retrieval_summary_rows(mode_details: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "mode": _format_mode(mode),
            "context_chars": details["context_length"],
            "retrieved_edges": len(details["edges"]),
            "filtered_edges": len(details["filtered_edges"]),
        }
        for mode, details in mode_details.items()
    ]


def _render_results_tab(st: Any) -> None:
    _section_header(st, "Evaluation", "Select a processed dataset space and compare retrieval modes.")
    _render_saved_full_eval_section(st)
    st.divider()
    store = _memory_store()
    dataset = _dataset_selector(st, "eval_dataset")
    if not dataset.exists:
        st.info("Download this dataset from the Workspace tab before evaluating it.")
        return
    if not dataset.has_qa:
        st.info("This dataset can be processed into memories, but no supported QA pairs were detected for evaluation.")
        return

    spaces = store.list_spaces(dataset.id)
    if not spaces:
        st.info("No processed memories found for this dataset. Process it from the Workspace tab first.")
        return

    controls = st.columns([0.18, 0.18, 0.14, 0.14, 0.14, 0.22], gap="large")
    space_id = controls[0].selectbox("Space", ["All"] + spaces, key="eval_space")
    task_options = ["All"] + store.list_task_types(dataset.id, space_id)
    task_type = controls[1].selectbox("Task type", task_options, key="eval_task_type")
    question_options = ["All"] + store.list_question_types(dataset.id, space_id)
    question_type = controls[2].selectbox("Question type", question_options, key="eval_question_type")
    eval_limit = int(controls[3].number_input("Examples", min_value=1, max_value=5000, value=25, step=5))
    top_k_events = int(controls[4].number_input("Top K events", min_value=1, max_value=20, value=5, step=1))
    generate_answers = controls[5].toggle("Generate answers", value=False)
    include_medium = st.checkbox("Include medium-confidence edges in verified retrieval", value=True, key="eval_include_medium")

    # Mirror evaluation.run_evaluation settings exactly so this optimistic cache
    # lookup hits the same key the backend will write.
    settings = {
        "dataset_id": dataset.id,
        "space_id": space_id,
        "task_type": task_type,
        "question_type": question_type,
        "limit": eval_limit,
        "generate_answers": bool(generate_answers),
        "top_k_events": top_k_events,
        "include_medium": include_medium,
        "max_context_chars": None,
        "memory_build_signature": store.build_signature(dataset.id, space_id, task_type),
        "modes": list(BASELINE_MODES),
    }
    key = evaluation_key(settings)
    records = store.load_evaluation_records(key)
    if records:
        st.success("Showing cached evaluation results for the selected dataset and filters.")
    else:
        st.info("No cached evaluation exists for the selected dataset and filters.")
        if st.button("Run evaluation", type="primary", key="run_evaluation"):
            with st.spinner("Running retrieval evaluation..."):
                _, records = run_evaluation(
                    store=store,
                    dataset_id=dataset.id,
                    space_id=space_id,
                    task_type=task_type,
                    question_type=question_type,
                    limit=eval_limit,
                    generate_answers=generate_answers,
                    top_k_events=top_k_events,
                    include_medium=include_medium,
                )
            st.success(f"Cached {len(records)} evaluation records.")

    if records:
        _render_evaluation_records(st, store, records)


def _render_saved_full_eval_section(st: Any) -> None:
    _section_header(
        st,
        "Saved Full Evaluations",
        "Browse full-dataset evaluation runs with persisted construction status and benchmark-style score breakdowns.",
    )
    runs = _discover_full_eval_runs()
    if not runs:
        st.info("No saved full evaluation runs were found under results/full_eval/.")
        return
    selected_run_index = st.selectbox(
        "Saved evaluation run",
        list(range(len(runs))),
        format_func=lambda idx: _full_eval_run_label(runs[idx]),
        key="full_eval_run_select",
    )
    run = runs[selected_run_index]
    summary = run["summary"]
    config = run["config"]
    st.caption(f"Saved at `{run['path']}`")
    _render_full_eval_status(st, summary, config)
    _render_full_eval_score_breakdown(st, summary)
    condition_rows = _full_eval_condition_rows(summary)
    if condition_rows:
        st.markdown("**Per-mode comparison**")
        st.dataframe(condition_rows, width="stretch", hide_index=True)
    construction_rows = _experiment_construction_rows(summary)
    if construction_rows:
        st.markdown("**Construction timing**")
        st.dataframe(construction_rows, width="stretch", hide_index=True)
    with st.expander("Saved evaluation report", expanded=False):
        report = _read_optional_text(run["path"] / "summary.md")
        st.markdown(report or "No summary.md file found.")
    with st.expander("Run config JSON", expanded=False):
        st.json(config)
    records_path = run["path"] / "records.jsonl"
    if records_path.exists():
        records = list(_read_jsonl(records_path))
        if records:
            _render_full_eval_examples(st, records, run["path"].name)


def _discover_full_eval_runs() -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    root = EXPERIMENT_RESULTS_PATH / "full_eval"
    if not root.exists():
        return []
    for summary_path in sorted(root.glob("*/summary.json")):
        run_dir = summary_path.parent
        summary = _read_json_file(summary_path)
        config = _read_json_file(run_dir / "run_config.json")
        if not summary:
            continue
        runs.append(
            {
                "run_id": str(config.get("run_id") or run_dir.name),
                "created_at": str(config.get("created_at") or run_dir.name),
                "path": run_dir,
                "summary": summary,
                "config": config,
            }
        )
    runs.sort(key=lambda run: str(run.get("created_at", "")), reverse=True)
    return runs


def _full_eval_run_label(run: Dict[str, Any]) -> str:
    summary = run.get("summary", {})
    config = run.get("config", {})
    examples = summary.get("examples", 0)
    model = config.get("llm_model", "")
    return f"{run.get('run_id')} | {examples} QA pairs | {model}"


def _render_full_eval_status(st: Any, summary: Dict[str, Any], config: Dict[str, Any]) -> None:
    status = summary.get("processing_status", {})
    total = int(config.get("total_episodes") or 0)
    processed = int(status.get("processed") or 0)
    errors = int(status.get("errors") or 0)
    remaining = int(status.get("remaining", max(total - processed - errors, 0)) or 0)
    _render_stat_strip(
        st,
        [
            ("Episode status", "Complete" if total and remaining == 0 else "In progress"),
            ("Processed", processed),
            ("Errors", errors),
            ("Remaining", remaining),
            ("Total episodes", total),
        ],
    )
    if total:
        st.progress(min((processed + errors) / total, 1.0), text=f"{processed + errors} of {total} episodes accounted for")
    slow = status.get("slowest_episodes", [])
    if isinstance(slow, list) and slow:
        with st.expander("Slow/error episode diagnostics", expanded=False):
            st.dataframe(slow, width="stretch", hide_index=True)


def _render_full_eval_score_breakdown(st: Any, summary: Dict[str, Any]) -> None:
    score_breakdown = summary.get("score_breakdown", {})
    overall = score_breakdown.get("overall", {})
    conditions = overall.get("conditions", {})
    best_mode = overall.get("best_mode", "")
    best = conditions.get(best_mode, {}) if isinstance(conditions, dict) else {}
    labels = best.get("judge_labels", {}) if isinstance(best, dict) else {}
    _render_stat_strip(
        st,
        [
            ("Primary score", best.get("avg_judge_score", 0.0)),
            ("Best mode", _format_mode(best_mode)),
            ("Fact coverage", best.get("avg_fact_coverage", 0.0)),
            ("Correct", labels.get("correct", 0)),
            ("Partial", labels.get("partial", 0)),
            ("Incorrect", labels.get("incorrect", 0)),
        ],
    )
    tabs = st.tabs(["Category", "Question Type", "Category x Type"])
    with tabs[0]:
        st.dataframe(_full_eval_group_rows(score_breakdown.get("by_category", [])), width="stretch", hide_index=True)
    with tabs[1]:
        st.dataframe(_full_eval_group_rows(score_breakdown.get("by_question_type", [])), width="stretch", hide_index=True)
    with tabs[2]:
        st.dataframe(_full_eval_group_rows(score_breakdown.get("by_category_question_type", [])), width="stretch", hide_index=True)


def _full_eval_group_rows(groups: Any) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not isinstance(groups, list):
        return rows
    for group in groups:
        if not isinstance(group, dict):
            continue
        best_mode = str(group.get("best_mode") or "")
        values = group.get("conditions", {}).get(best_mode, {}) if isinstance(group.get("conditions"), dict) else {}
        labels = values.get("judge_labels", {}) if isinstance(values, dict) else {}
        rows.append(
            {
                "group": group.get("group", ""),
                "examples": group.get("examples", 0),
                "best_mode": _format_mode(best_mode),
                "judge_score": values.get("avg_judge_score", 0.0),
                "fact_coverage": values.get("avg_fact_coverage", 0.0),
                "correct": labels.get("correct", 0),
                "partial": labels.get("partial", 0),
                "incorrect": labels.get("incorrect", 0),
                "context_f1": values.get("avg_context_f1", 0.0),
                "context_recall": values.get("avg_context_recall", 0.0),
            }
        )
    return rows


def _render_full_eval_examples(st: Any, records: List[Dict[str, Any]], run_key: str) -> None:
    _section_header(st, "Full Evaluation Examples", "Inspect generated answers by correctness label.")
    labels = sorted(
        {
            str(detail.get("judge", {}).get("label") or "")
            for record in records
            for detail in record.get("conditions", {}).values()
            if isinstance(detail, dict)
        }
    )
    selected_label = st.selectbox("Judge label", ["All"] + [label for label in labels if label], key=f"full_eval_label_{run_key}")
    filtered_records = [
        record
        for record in records
        if selected_label == "All"
        or any(
            detail.get("judge", {}).get("label") == selected_label
            for detail in record.get("conditions", {}).values()
            if isinstance(detail, dict)
        )
    ]
    if not filtered_records:
        st.info("No examples match the selected label.")
        return
    selected_index = st.selectbox(
        "Example",
        list(range(len(filtered_records))),
        format_func=lambda idx: _experiment_record_label(filtered_records[idx], idx),
        key=f"full_eval_record_{run_key}",
    )
    record = filtered_records[selected_index]
    st.markdown("**Question**")
    st.write(record.get("question", ""))
    st.markdown("**Reference answer**")
    st.write(record.get("reference_answer", ""))
    st.dataframe(_experiment_record_condition_rows(record), width="stretch", hide_index=True)
    condition_tabs = st.tabs([_format_mode(condition) for condition in record.get("conditions", {}).keys()])
    for tab, (condition, detail) in zip(condition_tabs, record.get("conditions", {}).items()):
        with tab:
            judge = detail.get("judge", {})
            judge_cols = st.columns(3)
            judge_cols[0].metric("Judge label", judge.get("label", ""))
            judge_cols[1].metric("Judge score", judge.get("score", 0.0))
            judge_cols[2].metric("Retrieval ms", detail.get("retrieval_ms", 0.0))
            if judge.get("rationale"):
                st.caption(judge.get("rationale"))
            st.text_area("Generated answer", detail.get("answer", ""), height=140, key=f"full_eval_answer_{run_key}_{selected_index}_{condition}")
            st.text_area("Retrieved context", detail.get("context", ""), height=260, key=f"full_eval_context_{run_key}_{selected_index}_{condition}")


def _render_evaluation_records(st: Any, store: MemoryStore, records: List[Dict[str, Any]]) -> None:
    summary = summarize_records(records)
    cols = st.columns(5, gap="medium")
    _metric_card(cols[0], "Examples", summary["examples"], "evaluated QA pairs")
    _metric_card(cols[1], "Best context F1", summary["best_context_f1"], "highest average context score")
    _metric_card(cols[2], "Best answer F1", summary["best_answer_f1"], "requires generated answers")
    _metric_card(cols[3], "Verified vs lexical", _comparison_label(summary["verified_vs_lexical"]), "context F1 win/tie/loss")
    _metric_card(cols[4], "Changed retrieval", f"{summary['verification_changed_pct']:.0%}", "verification changed unverified graph output")

    _section_header(st, "Grouped Results", "Average scores grouped by available dataset metadata.")
    st.dataframe(evaluation_aggregate_rows(records), width="stretch", hide_index=True)

    _section_header(
        st,
        "Side-by-Side Comparison",
        "Quality, runtime, and verifier filtering tradeoffs for the selected evaluation.",
    )
    comparison_rows = _evaluation_side_by_side_rows(summary)
    st.dataframe(comparison_rows, width="stretch", hide_index=True)

    _section_header(st, "Example Inspector", "Inspect one QA pair and compare all retrieval modes.")
    selected_index = st.selectbox(
        "Example",
        list(range(len(records))),
        format_func=lambda idx: _result_label(records[idx], idx),
        key="eval_record_select",
    )
    record = records[selected_index]
    st.markdown("**Question**")
    st.write(record.get("question", ""))
    st.markdown("**Reference answer**")
    st.write(record.get("reference_answer", ""))

    if st.button("Load this memory in Workspace", key="load_eval_memory"):
        st.session_state.memory = store.load_memory(str(record["dataset_id"]), int(record["episode_index"]))
        st.session_state.default_question = str(record.get("question", ""))
        st.success("Loaded memory into the Workspace graph inspector.")

    metrics_rows = []
    for mode in BASELINE_MODES:
        context_metrics = record.get("context_reference_metrics", {}).get(mode, {})
        answer_metrics = record.get("answer_reference_metrics", {}).get(mode, {})
        metrics_rows.append(
            {
                "mode": _format_mode(mode),
                "context_f1": context_metrics.get("f1", 0.0),
                "context_recall": context_metrics.get("recall", 0.0),
                "answer_f1": answer_metrics.get("f1", 0.0),
                "answer_recall": answer_metrics.get("recall", 0.0),
                "context_chars": record.get("retrieved_context_chars", {}).get(mode, 0),
                "retrieval_ms": record.get("retrieval_timings_ms", {}).get(mode, 0.0),
                "retrieved_edges": record.get("retrieval_edge_counts", {}).get(mode, 0),
                "filtered_edges": record.get("filtered_edge_counts", {}).get(mode, 0),
            }
        )
    st.dataframe(metrics_rows, width="stretch", hide_index=True)

    mode_tabs = st.tabs([_format_mode(mode) for mode in BASELINE_MODES])
    for tab, mode in zip(mode_tabs, BASELINE_MODES):
        with tab:
            details = record.get("retrieval_details", {}).get(mode, {})
            st.text_area("Context", record.get("contexts", {}).get(mode, ""), height=280, key=f"eval_context_{selected_index}_{mode}")
            if record.get("answers"):
                st.text_area("Generated answer", record.get("answers", {}).get(mode, ""), height=140, key=f"eval_answer_{selected_index}_{mode}")
            edge_cols = st.columns(2)
            edge_cols[0].dataframe(details.get("edges", []), width="stretch", hide_index=True)
            edge_cols[1].dataframe(details.get("filtered_edges", []), width="stretch", hide_index=True)
            _render_rejected_edge_inspector(
                st,
                details.get("filtered_edges", []),
                key_prefix=f"eval_rejected_{selected_index}_{mode}",
            )


def _comparison_label(value: Dict[str, int]) -> str:
    return f"{value.get('win', 0)} / {value.get('tie', 0)} / {value.get('loss', 0)}"


def _evaluation_side_by_side_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    baseline_ms = float(summary.get("retrieval_ms", {}).get("verified_graph", 0.0) or 0.0)
    baseline_context = float(summary.get("context_f1", {}).get("verified_graph", 0.0) or 0.0)
    baseline_answer = float(summary.get("answer_f1", {}).get("verified_graph", 0.0) or 0.0)
    for mode in BASELINE_MODES:
        retrieval_ms = float(summary.get("retrieval_ms", {}).get(mode, 0.0) or 0.0)
        context_f1 = float(summary.get("context_f1", {}).get(mode, 0.0) or 0.0)
        answer_f1 = float(summary.get("answer_f1", {}).get(mode, 0.0) or 0.0)
        rows.append(
            {
                "variant": _format_mode(mode),
                "context_f1": context_f1,
                "delta_context_f1": round(context_f1 - baseline_context, 4),
                "answer_f1": answer_f1,
                "delta_answer_f1": round(answer_f1 - baseline_answer, 4),
                "retrieval_ms": retrieval_ms,
                "delta_retrieval_ms": round(retrieval_ms - baseline_ms, 3),
                "speedup_vs_verified": round(baseline_ms / retrieval_ms, 3) if baseline_ms and retrieval_ms else 0.0,
                "context_chars": summary.get("context_chars", {}).get(mode, 0.0),
                "retrieved_edges": summary.get("retrieved_edges", {}).get(mode, 0.0),
                "filtered_edges": summary.get("filtered_edges", {}).get(mode, 0.0),
            }
        )
    rows.append(
        {
            "variant": "Verifier rejection rate",
            "context_f1": "",
            "delta_context_f1": "",
            "answer_f1": "",
            "delta_answer_f1": "",
            "retrieval_ms": "",
            "delta_retrieval_ms": "",
            "speedup_vs_verified": "",
            "context_chars": "",
            "retrieved_edges": "",
            "filtered_edges": summary.get("verifier_rejection_rate", 0.0),
        }
    )
    return rows


def _render_rejected_edge_inspector(st: Any, edges: Any, key_prefix: str) -> None:
    if not isinstance(edges, list) or not edges:
        st.caption("No rejected or verifier-filtered edges for this view.")
        return
    rows = [_rejected_edge_row(edge) for edge in edges if isinstance(edge, dict)]
    if not rows:
        return
    with st.expander("Rejected edge inspector", expanded=False):
        st.dataframe(rows, width="stretch", hide_index=True)
        selected = st.selectbox(
            "Rejected edge",
            list(range(len(rows))),
            format_func=lambda idx: rows[idx]["edge"],
            key=f"{key_prefix}_select",
        )
        edge = edges[selected]
        st.markdown("**Evidence**")
        st.text_area(
            "Rejected evidence",
            str(edge.get("evidence", "")),
            height=120,
            key=f"{key_prefix}_evidence_{selected}",
            label_visibility="collapsed",
        )
        metadata = edge.get("metadata", {}) if isinstance(edge.get("metadata", {}), dict) else {}
        flags = edge.get("verifier_flags", {}) if isinstance(edge.get("verifier_flags", {}), dict) else {}
        detail_cols = st.columns(2)
        with detail_cols[0]:
            st.markdown("**Verifier decision**")
            st.json(_verifier_decision_payload(metadata, edge))
        with detail_cols[1]:
            st.markdown("**Flags**")
            st.json(flags)


def _rejected_edge_row(edge: Dict[str, Any]) -> Dict[str, Any]:
    metadata = edge.get("metadata", {}) if isinstance(edge.get("metadata", {}), dict) else {}
    decision = metadata.get("verifier_decision", {}) if isinstance(metadata.get("verifier_decision", {}), dict) else {}
    return {
        "edge": f"{edge.get('source', '')} -> {edge.get('target', '')}",
        "relation": edge.get("relation", ""),
        "confidence": edge.get("confidence", ""),
        "score": edge.get("score", 0),
        "verifier": metadata.get("verifier_name") or decision.get("name") or "",
        "rejected_by": metadata.get("rejected_by_verifier") or decision.get("name") or metadata.get("verifier_name", ""),
        "reason": metadata.get("rejection_reason") or decision.get("rejection_reason", ""),
        "rationale": _preview(str(decision.get("rationale") or edge.get("rationale", "")), 180),
        "evidence_gaps": _format_list(decision.get("evidence_gaps")),
        "other_decisions": _format_verifier_decisions(metadata.get("verifier_decisions")),
    }


def _verifier_decision_payload(metadata: Dict[str, Any], edge: Dict[str, Any]) -> Dict[str, Any]:
    payload = {
        "source": edge.get("source"),
        "target": edge.get("target"),
        "relation": edge.get("relation"),
        "confidence": edge.get("confidence"),
        "score": edge.get("score"),
        "rejected_by": metadata.get("rejected_by_verifier"),
        "rejection_reason": metadata.get("rejection_reason"),
    }
    if isinstance(metadata.get("verifier_decision"), dict):
        payload["current_decision"] = metadata["verifier_decision"]
    if isinstance(metadata.get("verifier_decisions"), list):
        payload["all_decisions"] = metadata["verifier_decisions"]
    return payload


def _format_verifier_decisions(value: Any) -> str:
    if not isinstance(value, list):
        return ""
    labels = []
    for item in value:
        if not isinstance(item, dict):
            continue
        status = item.get("label") or item.get("confidence") or ""
        rejected = "rejected" if item.get("rejected") else "accepted"
        labels.append(f"{item.get('name', 'unknown')}:{status}:{rejected}")
    return ", ".join(labels)


def _format_list(value: Any) -> str:
    if isinstance(value, list):
        return "; ".join(str(item) for item in value if str(item).strip())
    if isinstance(value, str):
        return value
    return ""


def _render_verifier_side_by_side(st: Any, record: Dict[str, Any], key_prefix: str) -> None:
    conditions = record.get("conditions", {})
    if not isinstance(conditions, dict):
        return
    available = [
        condition
        for condition in ("cheap_deterministic", "deterministic_improved", "semantic_support")
        if isinstance(conditions.get(condition), dict)
    ]
    if len(available) < 2:
        return
    _section_header(
        st,
        "Verifier Side-By-Side",
        "Compare deterministic production verification with the GPT semantic verifier for this example.",
    )
    cols = st.columns(len(available), gap="large")
    for col, condition in zip(cols, available):
        detail = conditions[condition]
        with col:
            st.markdown(f"**{_format_mode(condition)}**")
            st.caption(_condition_description(condition))
            metrics = detail.get("edge_reference_metrics", {})
            st.dataframe(
                [
                    {
                        "retrieved_edges": detail.get("edge_count", 0),
                        "retrieval_filtered": detail.get("filtered_edge_count", 0),
                        "all_edges": detail.get("all_edge_count", 0),
                        "all_rejected": detail.get("all_rejected_edge_count", 0),
                        "verification_ms": detail.get("verification_ms", 0.0),
                        "semantic_false_accepts": metrics.get("false_accept", ""),
                        "semantic_false_rejects": metrics.get("false_reject", ""),
                    }
                ],
                width="stretch",
                hide_index=True,
            )
            _render_verifier_edge_graph(
                st,
                detail,
                key_prefix=f"{key_prefix}_{condition}",
                default_scope="all",
            )
            _render_rejected_edge_inspector(
                st,
                detail.get("all_rejected_edges", detail.get("filtered_edges", [])),
                key_prefix=f"{key_prefix}_{condition}_rejected",
            )


def _render_verifier_edge_graph(
    st: Any,
    detail: Dict[str, Any],
    key_prefix: str,
    default_scope: str = "retrieved",
) -> None:
    if not isinstance(detail, dict):
        return
    has_all_edges = isinstance(detail.get("all_accepted_edges"), list) or isinstance(detail.get("all_rejected_edges"), list)
    scope = default_scope
    if has_all_edges:
        scope = st.radio(
            "Graph scope",
            ["retrieved", "all"],
            index=1 if default_scope == "all" else 0,
            horizontal=True,
            key=f"{key_prefix}_scope",
            help="Retrieved shows the question-specific traversal; all shows every edge judged by this verifier.",
        )
    if scope == "all":
        accepted_edges = detail.get("all_accepted_edges", [])
        filtered_edges = detail.get("all_rejected_edges", [])
    else:
        accepted_edges = detail.get("edges", [])
        filtered_edges = detail.get("filtered_edges", detail.get("rejected_edges", []))
    if not accepted_edges and not filtered_edges:
        st.caption("No graph edges were recorded for this verifier condition.")
        return
    include_rejected = st.checkbox("Show rejected/filtered edges in graph", value=True, key=f"{key_prefix}_include_rejected")
    elements = _verifier_graph_elements(
        accepted_edges if isinstance(accepted_edges, list) else [],
        filtered_edges if include_rejected and isinstance(filtered_edges, list) else [],
    )
    if not elements["nodes"]:
        st.caption("No graph nodes available for this verifier condition.")
        return
    _render_vis_network_elements(st, elements, height=420)


def _render_vis_network_elements(st: Any, elements: Dict[str, List[Dict[str, Any]]], height: int = 540) -> None:
    import streamlit.components.v1 as components

    components.html(_vis_network_graph_html(elements), height=height)


def _verifier_graph_elements(
    accepted_edges: List[Dict[str, Any]],
    rejected_edges: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    node_ids: set[str] = set()
    for edge in accepted_edges + rejected_edges:
        if not isinstance(edge, dict):
            continue
        source = str(edge.get("source", "")).strip()
        target = str(edge.get("target", "")).strip()
        if source:
            node_ids.add(source)
        if target:
            node_ids.add(target)

    nodes = [
        {
            "id": node_id,
            "label": node_id,
            "size": 24,
            "title": _tooltip_text("Verifier node", {"id": node_id}),
        }
        for node_id in sorted(node_ids)
    ]

    edges: List[Dict[str, Any]] = []
    for idx, edge in enumerate(accepted_edges):
        if isinstance(edge, dict):
            graph_edge = _verifier_graph_edge(edge, idx, rejected=False)
            if graph_edge:
                edges.append(graph_edge)
    offset = len(edges)
    for idx, edge in enumerate(rejected_edges):
        if isinstance(edge, dict):
            graph_edge = _verifier_graph_edge(edge, offset + idx, rejected=True)
            if graph_edge:
                edges.append(graph_edge)
    return {"nodes": nodes, "edges": edges}


def _verifier_graph_edge(edge: Dict[str, Any], idx: int, rejected: bool) -> Optional[Dict[str, Any]]:
    source = str(edge.get("source", "")).strip()
    target = str(edge.get("target", "")).strip()
    if not source or not target:
        return None
    confidence = str(edge.get("confidence", "rejected" if rejected else "unscored"))
    relation = str(edge.get("relation", ""))
    score = edge.get("score", 0)
    metadata = edge.get("metadata", {}) if isinstance(edge.get("metadata", {}), dict) else {}
    decision = metadata.get("verifier_decision", {}) if isinstance(metadata.get("verifier_decision", {}), dict) else {}
    rejected_by = metadata.get("rejected_by_verifier") or decision.get("name") or metadata.get("verifier_name", "")
    reason = metadata.get("rejection_reason") or decision.get("rejection_reason", "")
    flags = edge.get("verifier_flags", {}) if isinstance(edge.get("verifier_flags", {}), dict) else {}
    return {
        "id": f"verifier:{idx}:{source}->{target}:{relation}:{confidence}",
        "source": source,
        "target": target,
        "label": f"{relation}\n{confidence}:{score}",
        "color": "#dc2626" if rejected or confidence == "rejected" else _confidence_color(confidence),
        "dashes": rejected or confidence == "rejected",
        "width": 3 if confidence == "high" else 2,
        "title": _tooltip_text(
            f"{source} -> {target}",
            {
                "relation": relation,
                "confidence": confidence,
                "score": score,
                "verifier": metadata.get("verifier_name") or decision.get("name") or "(unknown)",
                "rejected by": rejected_by or "(not rejected)",
                "rejection reason": reason or "(none)",
                "rationale": decision.get("rationale") or edge.get("rationale", "") or "(none)",
                "evidence gaps": _format_list(decision.get("evidence_gaps")) or "(none)",
                "evidence": edge.get("evidence", "") or "(none)",
                "verifier flags": _format_counts(flags) or "(none)",
                "all decisions": _format_verifier_decisions(metadata.get("verifier_decisions")) or "(none)",
            },
        ),
    }


def _render_experiments_tab(st: Any) -> None:
    _section_header(
        st,
        "Run Experiments",
        "Browse saved retrieval experiments, their setup, metrics, and per-question outputs.",
    )
    runs = _discover_experiment_runs()
    if not runs:
        st.info("No saved experiment runs were found under results/.")
        return

    experiment_types = ["All"] + sorted({run["experiment_type"] for run in runs})
    selected_type = st.selectbox("Experiment type", experiment_types, key="experiment_type_filter")
    visible_runs = [
        run for run in runs
        if selected_type == "All" or run["experiment_type"] == selected_type
    ]
    selected_run_index = st.selectbox(
        "Saved run",
        list(range(len(visible_runs))),
        format_func=lambda idx: _experiment_run_label(visible_runs[idx]),
        key="experiment_run_select",
    )
    run = visible_runs[selected_run_index]
    summary = run["summary"]
    config = run["config"]

    st.info(_experiment_description(run["experiment_type"]))
    st.caption(f"Saved at `{run['path']}`")
    _render_stat_strip(
        st,
        [
            ("Examples", summary.get("examples", 0)),
            ("Elapsed", f"{summary.get('elapsed_seconds', 0)}s"),
            ("Conditions", len(summary.get("conditions", {}))),
            ("LLM model", config.get("llm_model", config.get("model", ""))),
            ("Input", Path(str(config.get("input", ""))).name if config.get("input") else ""),
        ],
    )
    _section_header(st, "What This Run Tested", "")
    st.markdown(_experiment_methodology_markdown(run["experiment_type"]))
    _render_experiment_config_summary(st, config)

    _section_header(st, "Aggregate Metrics", "Average scores across all examples in the selected run.")
    condition_rows = _experiment_condition_rows(summary)
    st.dataframe(condition_rows, width="stretch", hide_index=True)
    construction_rows = _experiment_construction_rows(summary)
    if construction_rows:
        st.markdown("**Construction timing**")
        st.dataframe(construction_rows, width="stretch", hide_index=True)

    vs_baseline = summary.get("vs_baseline")
    if isinstance(vs_baseline, dict) and vs_baseline:
        st.markdown("**Compared with full-node BM25 baseline**")
        st.dataframe(
            [
                {
                    "condition": _format_mode(condition),
                    "better": values.get("better", 0),
                    "tie": values.get("tie", 0),
                    "worse": values.get("worse", 0),
                }
                for condition, values in vs_baseline.items()
            ],
            width="stretch",
            hide_index=True,
        )

    with st.expander("Saved Markdown report", expanded=False):
        report = _read_optional_text(run["path"] / "summary.md")
        st.markdown(report or "No summary.md file found.")
    with st.expander("Run config JSON", expanded=False):
        st.json(config)

    records_path = run["path"] / "records.jsonl"
    if not records_path.exists():
        return
    records = list(_read_jsonl(records_path))
    if not records:
        return

    _section_header(st, "Example Inspector", "Inspect one QA example across experiment conditions.")
    selected_record_index = st.selectbox(
        "Example",
        list(range(len(records))),
        format_func=lambda idx: _experiment_record_label(records[idx], idx),
        key=f"experiment_record_select_{run['path'].name}",
    )
    record = records[selected_record_index]
    st.markdown("**Question**")
    st.write(record.get("question", ""))
    st.markdown("**Reference answer**")
    st.write(record.get("reference_answer", ""))

    record_rows = _experiment_record_condition_rows(record)
    if record_rows:
        st.dataframe(record_rows, width="stretch", hide_index=True)
    if run["experiment_type"] == "verifier_comparison":
        _render_verifier_side_by_side(
            st,
            record,
            key_prefix=f"experiment_compare_{run['path'].name}_{selected_record_index}",
        )

    conditions = list(record.get("conditions", {}).keys())
    if not conditions:
        return
    condition_tabs = st.tabs([_format_mode(condition) for condition in conditions])
    for tab, condition in zip(condition_tabs, conditions):
        detail = record.get("conditions", {}).get(condition, {})
        with tab:
            st.caption(_condition_description(condition))
            st.text_area(
                "Generated answer",
                detail.get("answer", ""),
                height=140,
                key=f"experiment_answer_{run['path'].name}_{selected_record_index}_{condition}",
            )
            judge = detail.get("judge", {})
            judge_cols = st.columns(3)
            judge_cols[0].metric("Judge label", judge.get("label", ""))
            judge_cols[1].metric("Judge score", judge.get("score", 0.0))
            judge_cols[2].metric("Context chars", detail.get("context_length", 0))
            if judge.get("rationale"):
                st.caption(judge.get("rationale"))
            hit_key = "index_hits" if detail.get("index_hits") is not None else "router_hits"
            hits = detail.get(hit_key, [])
            if hits:
                st.markdown(f"**{_format_mode(hit_key)}**")
                st.dataframe(hits, width="stretch", hide_index=True)
            st.text_area(
                "Retrieved context",
                detail.get("context", ""),
                height=300,
                key=f"experiment_context_{run['path'].name}_{selected_record_index}_{condition}",
            )
            _render_verifier_edge_graph(
                st,
                detail,
                key_prefix=f"experiment_graph_{run['path'].name}_{selected_record_index}_{condition}",
            )
            _render_rejected_edge_inspector(
                st,
                detail.get("all_rejected_edges", detail.get("filtered_edges", detail.get("rejected_edges", []))),
                key_prefix=f"experiment_rejected_{run['path'].name}_{selected_record_index}_{condition}",
            )


def _render_manual_debug_tab(st: Any) -> None:
    _section_header(st, "Manual Debug", "Ask an arbitrary question against stored dataset memories.")
    store = _memory_store()
    dataset = _dataset_selector(st, "debug_dataset")
    if not dataset.exists:
        st.info("Download and process this dataset before debugging retrieval.")
        return
    spaces = store.list_spaces(dataset.id)
    if not spaces:
        st.info("No processed memories found. Process a dataset from the Workspace tab first.")
        return

    controls = st.columns([0.16, 0.16, 0.2, 0.14, 0.14, 0.14], gap="large")
    space_id = controls[0].selectbox("Space", ["All"] + spaces, key="debug_space")
    task_type = controls[1].selectbox("Task type", ["All"] + store.list_task_types(dataset.id, space_id), key="debug_task_type")
    mode = controls[2].selectbox("Retrieval mode", list(BASELINE_MODES), index=list(BASELINE_MODES).index("verified_graph"), key="debug_mode")
    top_k_memories = int(controls[3].number_input("Top memories", min_value=1, max_value=20, value=3, step=1))
    top_k_events = int(controls[4].number_input("Top events", min_value=1, max_value=20, value=5, step=1))
    include_medium = controls[5].checkbox("Medium", value=True, key="debug_include_medium")
    st.caption("Manual Debug uses deterministic BM25/graph retrieval. Vector hybrid routing is parked as experimental.")
    answer_controls = st.columns([0.18, 0.32, 0.18, 0.32], gap="large")
    generate_answer = answer_controls[0].toggle("Generate answer", value=False, key="debug_generate_answer")
    answer_model = _openai_chat_model_selector(answer_controls[1], key="debug_answer_model", label="Answer model")
    judge_answer = answer_controls[2].toggle("Judge answer", value=False, key="debug_judge_answer")
    judge_model = _openai_chat_model_selector(answer_controls[3], key="debug_judge_model", label="Judge model")
    question = st.text_area("Question", height=100, key="debug_question")
    reference = st.text_area("Optional reference answer", height=90, key="debug_reference")

    if st.button("Retrieve", type="primary", key="debug_retrieve"):
        if not question.strip():
            st.warning("Enter a question first.")
            return
        try:
            with st.spinner("Searching stored memories..."):
                answer_client = CachedOpenAIClient(model=answer_model) if generate_answer else None
                judge_client = CachedOpenAIClient(model=judge_model) if judge_answer else None
                st.session_state.debug_result = manual_retrieve(
                    store=store,
                    dataset_id=dataset.id,
                    question=question,
                    space_id=space_id,
                    task_type=task_type,
                    mode=mode,
                    top_k_memories=top_k_memories,
                    top_k_events=top_k_events,
                    include_medium=include_medium,
                    reference_answer=reference,
                    generate_answer=generate_answer,
                    answer_llm_client=answer_client,
                    judge_answer=judge_answer,
                    judge_llm_client=judge_client,
                )
        except Exception as exc:
            st.error(f"Manual retrieval failed: {exc}")

    result = st.session_state.get("debug_result")
    if not result:
        return
    hits = result.get("hits", [])
    if not hits:
        st.info("No matching stored memories were found.")
        return
    st.dataframe(
        [
            {
                "episode_id": hit.get("episode_id"),
                "space": hit.get("space_id"),
                "task_type": hit.get("task_type"),
                "score": hit.get("score"),
                "matched_item": hit.get("matched_item"),
                "kind": hit.get("kind"),
            }
            for hit in hits
        ],
        width="stretch",
        hide_index=True,
    )
    hit_tabs = st.tabs([f"{idx + 1}. {hit.get('episode_id')}" for idx, hit in enumerate(hits)])
    for idx, (tab, hit) in enumerate(zip(hit_tabs, hits)):
        with tab:
            retrieved = hit.get("retrieval", {})
            st.caption(f"Matched {hit.get('kind')} {hit.get('matched_item')} with score {hit.get('score')}")
            st.write(hit.get("text_preview", ""))
            if hit.get("reference_metrics"):
                st.caption("Context vs reference")
                st.json(hit["reference_metrics"])
            if hit.get("answer") is not None:
                st.text_area("Generated answer", hit.get("answer", ""), height=180, key=f"debug_answer_{idx}_{hit.get('episode_index')}")
            if hit.get("answer_reference_metrics"):
                st.caption("Generated answer vs reference")
                st.json(hit["answer_reference_metrics"])
            judge = hit.get("judge")
            if judge:
                judge_cols = st.columns(3)
                judge_cols[0].metric("Judge label", judge.get("label", ""))
                judge_cols[1].metric("Judge score", judge.get("score", 0.0))
                judge_cols[2].metric("Answer tokens", hit.get("answer_reference_metrics", {}).get("candidate_tokens", 0))
                if judge.get("rationale"):
                    st.caption(judge.get("rationale"))
            st.text_area("Context", retrieved.get("context", ""), height=320, key=f"debug_context_{idx}_{hit.get('episode_index')}")
            cols = st.columns(2)
            cols[0].dataframe(retrieved.get("edges", []), width="stretch", hide_index=True)
            cols[1].dataframe(retrieved.get("filtered_edges", []), width="stretch", hide_index=True)
            _render_rejected_edge_inspector(
                st,
                retrieved.get("filtered_edges", []),
                key_prefix=f"debug_rejected_{idx}_{hit.get('episode_index')}",
            )


def _result_label(record: Dict[str, Any], fallback_index: int) -> str:
    episode = record.get("episode_id", fallback_index)
    category = record.get("benchmark_category") or record.get("domain") or ""
    question = _preview(str(record.get("question", "")), 80)
    return f"{episode} | {category} | {question}"


def _discover_experiment_runs() -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    search_roots = _experiment_search_roots()
    for search_path in search_roots:
        for summary_path in sorted(search_path.glob("**/summary.json")):
            run_dir = summary_path.parent
            if not run_dir.is_dir():
                continue
            summary = _read_json_file(summary_path)
            config = _read_json_file(run_dir / "run_config.json")
            if not summary:
                continue
            created_at = str(config.get("created_at") or run_dir.name)
            runs.append(
                {
                    "experiment_type": run_dir.parent.name,
                    "run_id": str(config.get("run_id") or run_dir.name),
                    "created_at": created_at,
                    "path": run_dir,
                    "summary": summary,
                    "config": config,
                }
            )
    runs.sort(key=lambda run: str(run.get("created_at", "")), reverse=True)
    return runs


def _experiment_search_roots() -> List[Path]:
    roots: List[Path] = []
    if VISIBLE_EXPERIMENT_RESULTS_PATH.exists():
        roots.append(VISIBLE_EXPERIMENT_RESULTS_PATH)
    roots.append(EXPERIMENT_RESULTS_PATH / "verifier_comparison")
    if not roots[0].exists():
        roots = [EXPERIMENT_RESULTS_PATH]
    unique: List[Path] = []
    for root in roots:
        if root.exists() and root not in unique:
            unique.append(root)
    return unique


def _read_json_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_optional_text(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _experiment_run_label(run: Dict[str, Any]) -> str:
    experiment_type = str(run.get("experiment_type", "experiment"))
    summary = run.get("summary", {})
    examples = summary.get("examples", 0)
    return f"{_format_experiment_type(experiment_type)} | {run.get('run_id')} | {examples} examples"


def _format_experiment_type(experiment_type: str) -> str:
    labels = {
        "bm25_index_policy_experiment": "BM25 Index Policy",
        "embedding_router_experiment": "Embedding Router",
        "pipeline_optimization_ablation": "Pipeline Optimization Ablation",
        "verifier_comparison": "Verifier Comparison",
    }
    return labels.get(experiment_type, _format_mode(experiment_type))


def _experiment_description(experiment_type: str) -> str:
    descriptions = {
        "bm25_index_policy_experiment": (
            "This is the corrected ablation: each condition keeps BM25 retrieval and verified graph enrichment, "
            "but changes which artifacts BM25 is allowed to search as its initial seed index."
        ),
        "embedding_router_experiment": (
            "This earlier ablation tests vector routing: each condition embeds a different routing payload, "
            "uses cosine similarity to choose seeds, then enriches those seeds with graph/events."
        ),
        "pipeline_optimization_ablation": (
            "This ablation attributes speed and quality changes to RetrievalIndex, query-aware graph expansion, "
            "and parallel chunk compression using isolated run-local caches and stores."
        ),
        "verifier_comparison": (
            "This run compares deterministic production verification against a GPT semantic verifier baseline, including "
            "runtime, rejection behavior, and per-edge diagnostics."
        ),
    }
    return descriptions.get(experiment_type, "Saved experiment run with aggregate metrics and per-example records.")


def _experiment_methodology_markdown(experiment_type: str) -> str:
    if experiment_type == "bm25_index_policy_experiment":
        return (
            "- **Question tested:** can we search over cheaper structural artifacts, then hydrate with richer graph context?\n"
            "- **Shared retrieval logic:** BM25 selects seed items, then all variants use the same verified graph expansion.\n"
            "- **What changes:** only the searchable index surface: all nodes, current embedded artifacts, states only, cheap structured artifacts, or cheap structured plus event previews.\n"
            "- **Why it matters:** it estimates whether redundant raw event/node text can be left out of the indexed surface without hurting answer quality."
        )
    if experiment_type == "embedding_router_experiment":
        return (
            "- **Question tested:** can vector search over cheaper router records replace full vector routing?\n"
            "- **Shared retrieval logic:** vector similarity picks seeds, then graph/events are hydrated afterward.\n"
            "- **What changes:** the embedded router payload: current full records, cheap structured records, or cheap structured plus event previews.\n"
            "- **Caveat:** this did not keep BM25 fixed, so it answers a different question than the BM25 index-policy run."
        )
    if experiment_type == "pipeline_optimization_ablation":
        return (
            "- **Question tested:** how much speed and quality each optimization contributes.\n"
            "- **RetrievalIndex ablation:** compares current indexed retrieval with a recompute/edge-scan retrieval path.\n"
            "- **Query-aware ablation:** compares current question-aware traversal against fixed ancestor traversal.\n"
            "- **Parallel compression ablation:** compares sequential compression with previous-state carryover against parallel independent chunk compression.\n"
            "- **Clean artifacts:** caches and SQLite stores are isolated under the run directory."
        )
    if experiment_type == "verifier_comparison":
        return (
            "- **Question tested:** how does the deterministic production verifier compare with a stronger GPT semantic support verifier?\n"
            "- **Shared retrieval logic:** each condition uses verified graph retrieval over the same selected QA examples.\n"
            "- **What changes:** verifier decisions and edge confidence labels: fast rule-based/schema scoring versus semantic support classification with rationales.\n"
            "- **Runtime focus:** retrieval time and verifier time are shown separately, so expensive semantic verification is visible."
        )
    return "- Saved run loaded from disk."


def _render_experiment_config_summary(st: Any, config: Dict[str, Any]) -> None:
    rows = []
    for key in (
        "limit",
        "questions_per_episode",
        "max_turns",
        "max_total_tokens",
        "top_k_index",
        "top_k_router",
        "top_k_events",
        "max_edges",
        "compression_workers",
        "answer_workers",
        "llm_model",
        "embedding_model",
        "embedding_model_label",
        "embedding_mode",
        "construction_model",
        "semantic_model",
        "semantic_edge_limit",
        "no_semantic_llm",
        "answer_model",
        "judge_model",
        "verifier_version",
        "qa_limit",
    ):
        if key in config and config.get(key) is not None:
            rows.append({"setting": key, "value": config.get(key)})
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True)
    if config.get("note"):
        st.caption(str(config["note"]))


def _experiment_condition_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    if _is_verifier_comparison_summary(summary):
        return _verifier_condition_rows(summary)
    rows = []
    baseline_ms = None
    baseline_judge = None
    baseline_values = summary.get("conditions", {}).get("current_indexed_query_aware")
    if isinstance(baseline_values, dict):
        baseline_ms = float(baseline_values.get("avg_retrieval_ms", 0.0) or 0.0)
        baseline_judge = float(baseline_values.get("avg_judge_score", 0.0) or 0.0)
    for condition, values in summary.get("conditions", {}).items():
        token_value = values.get("avg_index_token_estimate", values.get("avg_router_token_estimate", 0))
        records_value = values.get("avg_index_records", values.get("avg_router_records", 0))
        chars_value = values.get("avg_index_chars", values.get("avg_router_chars", 0))
        retrieval_ms = float(values.get("avg_retrieval_ms", 0.0) or 0.0)
        speedup = round(baseline_ms / retrieval_ms, 3) if baseline_ms and retrieval_ms else 0.0
        judge_delta = (
            round(float(values.get("avg_judge_score", 0.0) or 0.0) - baseline_judge, 4)
            if baseline_judge is not None
            else 0.0
        )
        rows.append(
            {
                "condition": _format_mode(condition),
                "description": _condition_description(condition),
                "retrieval_ms": retrieval_ms,
                "speedup_vs_current": speedup,
                "judge_delta_vs_current": judge_delta,
                "judge_score": values.get("avg_judge_score", 0.0),
                "answer_f1": values.get("avg_answer_f1", 0.0),
                "answer_recall": values.get("avg_answer_recall", 0.0),
                "context_f1": values.get("avg_context_f1", 0.0),
                "context_recall": values.get("avg_context_recall", 0.0),
                "index_or_router_tokens": token_value,
                "index_or_router_records": records_value,
                "index_or_router_chars": chars_value,
                "context_chars": values.get("avg_context_length", 0.0),
                "edge_count": values.get("avg_edge_count", 0.0),
                "judge_labels": _format_counts(values.get("judge_labels", {})),
            }
        )
    return rows


def _verifier_condition_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    baseline_values = summary.get("conditions", {}).get("cheap_deterministic", {})
    baseline_ms = float(baseline_values.get("avg_retrieval_ms", 0.0) or 0.0) if isinstance(baseline_values, dict) else 0.0
    baseline_context = float(baseline_values.get("avg_context_f1", 0.0) or 0.0) if isinstance(baseline_values, dict) else 0.0
    for condition, values in summary.get("conditions", {}).items():
        retrieval_ms = float(values.get("avg_retrieval_ms", 0.0) or 0.0)
        context_f1 = float(values.get("avg_context_f1", 0.0) or 0.0)
        rows.append(
            {
                "verifier": _format_mode(condition),
                "description": _condition_description(condition),
                "context_f1": context_f1,
                "delta_context_f1": round(context_f1 - baseline_context, 4),
                "context_recall": values.get("avg_context_recall", 0.0),
                "retrieval_ms": retrieval_ms,
                "speedup_vs_cheap": round(baseline_ms / retrieval_ms, 3) if baseline_ms and retrieval_ms else 0.0,
                "verification_ms": values.get("avg_verification_ms", 0.0),
                "construction_ms": values.get("avg_construction_ms", 0.0),
                "rejection_rate": values.get("verifier_rejection_rate", 0.0),
                "edge_count": values.get("avg_edge_count", 0.0),
                "filtered_edges": values.get("avg_filtered_edge_count", 0.0),
                "confidence_counts": _format_counts(values.get("confidence_counts", {})),
                "rejected_by": _format_counts(values.get("rejected_by", {})),
                "rejection_reasons": _format_counts(values.get("rejection_reasons", {})),
            }
        )
    return rows


def _full_eval_condition_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for condition, values in summary.get("conditions", {}).items():
        labels = values.get("judge_labels", {}) if isinstance(values, dict) else {}
        rows.append(
            {
                "mode": _format_mode(condition),
                "judge_score": values.get("avg_judge_score", 0.0),
                "fact_coverage": values.get("avg_fact_coverage", 0.0),
                "correct": labels.get("correct", 0),
                "partial": labels.get("partial", 0),
                "incorrect": labels.get("incorrect", 0),
                "context_f1": values.get("avg_context_f1", 0.0),
                "context_recall": values.get("avg_context_recall", 0.0),
                "answer_f1": values.get("avg_answer_f1", 0.0),
                "answer_recall": values.get("avg_answer_recall", 0.0),
                "retrieval_ms": values.get("avg_retrieval_ms", 0.0),
                "context_chars": values.get("avg_context_length", 0.0),
                "retrieved_edges": values.get("avg_edge_count", 0.0),
                "filtered_edges": values.get("avg_filtered_edge_count", 0.0),
                "verifier_rejection_rate": values.get("verifier_rejection_rate", 0.0),
            }
        )
    return rows


def _experiment_construction_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    baseline = summary.get("construction_conditions", {}).get("compression_workers_1", {})
    baseline_ms = float(baseline.get("avg_construction_ms", 0.0) or 0.0) if isinstance(baseline, dict) else 0.0
    for condition, values in summary.get("construction_conditions", {}).items():
        construction_ms = float(values.get("avg_construction_ms", 0.0) or 0.0)
        rows.append(
            {
                "condition": _format_mode(condition),
                "description": _condition_description(condition),
                "episodes": values.get("episodes", 0),
                "construction_ms": construction_ms,
                "speedup_vs_sequential": round(baseline_ms / construction_ms, 3) if baseline_ms and construction_ms else 0.0,
                "verification_ms": values.get("avg_verification_ms", 0.0),
                "chunks": values.get("avg_chunks", 0.0),
                "state_records": values.get("avg_state_records", 0.0),
                "edges": values.get("avg_edges", 0.0),
                "embeddings": values.get("avg_embeddings", 0.0),
            }
        )
    return rows


def _experiment_record_condition_rows(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for condition, detail in record.get("conditions", {}).items():
        context_metrics = detail.get("context_reference_metrics", {})
        answer_metrics = detail.get("answer_reference_metrics", {})
        judge = detail.get("judge", {})
        verifier_summary = detail.get("verifier_edge_summary", {})
        rows.append(
            {
                "condition": _format_mode(condition),
                "judge": judge.get("label", ""),
                "retrieval_ms": detail.get("retrieval_ms", 0.0),
                "construction_ms": detail.get("construction_ms", 0.0),
                "verification_ms": detail.get("verification_ms", 0.0),
                "judge_score": judge.get("score", 0.0),
                "answer_f1": answer_metrics.get("f1", 0.0),
                "answer_recall": answer_metrics.get("recall", 0.0),
                "context_f1": context_metrics.get("f1", 0.0),
                "context_recall": context_metrics.get("recall", 0.0),
                "context_chars": detail.get("context_length", 0),
                "edges": detail.get("edge_count", 0),
                "filtered_edges": detail.get("filtered_edge_count", 0),
                "confidence_counts": _format_counts(verifier_summary.get("confidence_counts", {})),
                "rejection_reasons": _format_counts(verifier_summary.get("rejection_reasons", {})),
                "index_hits": len(detail.get("index_hits", detail.get("router_hits", []))),
            }
        )
    return rows


def _experiment_record_label(record: Dict[str, Any], idx: int) -> str:
    question = _preview(str(record.get("question", "")), 90)
    return f"{idx + 1}. episode={record.get('episode_index')} qa={record.get('qa_index')} | {question}"


def _condition_description(condition: str) -> str:
    descriptions = {
        "bm25_all_nodes_verified": "BM25 over all memory nodes, followed by verified graph enrichment.",
        "bm25_current_embedded_verified": "BM25 over currently embedded artifacts: chunks, states, deltas/patterns, and trusted edges.",
        "bm25_state_only_verified": "BM25 over state records only; enrichment can still include full events and graph payloads.",
        "bm25_cheap_structured_verified": "BM25 over cheap structural items: states, deltas, patterns, and compact trusted edge summaries.",
        "bm25_cheap_plus_events_verified": "Cheap structured BM25 index plus short event previews.",
        "bm25_verified": "Current deterministic baseline: BM25 over memory nodes plus verified graph enrichment.",
        "vector_full_current": "Vector routing over current full embedding records, then graph/event enrichment.",
        "vector_cheap_structured": "Vector routing over compact structural records, then graph/event enrichment.",
        "vector_cheap_plus_events": "Vector routing over compact structural records plus short event previews.",
        "current_indexed_query_aware": "Production retrieval: RetrievalIndex plus question-aware traversal and relation boosts.",
        "indexed_query_aware": "Explicit indexed query-aware condition; mirrors the current retrieval path.",
        "no_retrieval_index_query_aware": "Recomputes BM25 seed stats and scans edges instead of reusing RetrievalIndex structures.",
        "indexed_fixed_ancestor": "Keeps RetrievalIndex but disables query-aware traversal and relation boosts.",
        "sequential_current_indexed_query_aware": "Current indexed retrieval over memories built with sequential chunk compression.",
        "compression_workers_1": "Sequential chunk compression with previous-state carryover.",
        "compression_workers_parallel": "Parallel chunk compression with independent chunk prompts.",
        "cheap_deterministic": "Fast production verifier using deterministic gates, endpoint typing, relation cues, and evidence scoring.",
        "deterministic_improved": "Current improved deterministic verifier after evidence, continuity, identifier, and turn-plausibility tuning.",
        "semantic_support": "Optional LLM-as-judge verifier that classifies whether evidence semantically supports each edge.",
    }
    return descriptions.get(condition, "")


def _is_verifier_comparison_summary(summary: Dict[str, Any]) -> bool:
    conditions = summary.get("conditions", {})
    if not isinstance(conditions, dict):
        return False
    return "semantic_support" in conditions and (
        "cheap_deterministic" in conditions or "deterministic_improved" in conditions
    )


def _format_counts(values: Any) -> str:
    if not isinstance(values, dict):
        return ""
    return ", ".join(f"{key}={value}" for key, value in sorted(values.items()))


def _category_score_rows(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    buckets: Dict[str, Dict[str, Any]] = {}
    for record in records:
        category = str(record.get("benchmark_category") or "UNKNOWN")
        bucket = buckets.setdefault(
            category,
            {
                "examples": 0,
                "context_f1": {mode: 0.0 for mode in BASELINE_MODES},
                "context_recall": {mode: 0.0 for mode in BASELINE_MODES},
                "answer_f1": {mode: 0.0 for mode in BASELINE_MODES},
                "answer_recall": {mode: 0.0 for mode in BASELINE_MODES},
            },
        )
        bucket["examples"] += 1
        context_metrics = record.get("context_reference_metrics", {})
        answer_metrics = record.get("answer_reference_metrics", {})
        for mode in BASELINE_MODES:
            bucket["context_f1"][mode] += float(context_metrics.get(mode, {}).get("f1", 0.0))
            bucket["context_recall"][mode] += float(context_metrics.get(mode, {}).get("recall", 0.0))
            bucket["answer_f1"][mode] += float(answer_metrics.get(mode, {}).get("f1", 0.0))
            bucket["answer_recall"][mode] += float(answer_metrics.get(mode, {}).get("recall", 0.0))

    rows = []
    for category, bucket in sorted(buckets.items()):
        examples = max(int(bucket["examples"]), 1)
        row = {"category": category, "examples": bucket["examples"]}
        for mode in BASELINE_MODES:
            prefix = mode.replace("_graph", "").replace("_", " ")
            row[f"{prefix} context f1"] = round(bucket["context_f1"][mode] / examples, 4)
            row[f"{prefix} answer f1"] = round(bucket["answer_f1"][mode] / examples, 4)
        rows.append(row)
    return rows


def _inject_styles(st: Any) -> None:
    st.markdown(
        """
        <style>
        :root {
          --cm-bg: #f7f8fb;
          --cm-panel: #ffffff;
          --cm-panel-soft: #f1f5f9;
          --cm-border: #d8dee9;
          --cm-border-strong: #bcc7d6;
          --cm-muted: #667085;
          --cm-text: #172033;
          --cm-heading: #101828;
          --cm-accent: #2563eb;
          --cm-accent-soft: #dbeafe;
          --cm-teal: #0f766e;
          --cm-green: #16834a;
          --cm-amber: #b7791f;
          --cm-red: #c24132;
          --cm-shadow: 0 10px 22px rgba(16, 24, 40, 0.045);
        }
        .stApp {
          background: var(--cm-bg);
          color: var(--cm-text);
        }
        .main .block-container {
          padding-top: 1.75rem;
          padding-bottom: 4rem;
          max-width: 1480px;
        }
        .cm-page-header {
          border: 1px solid var(--cm-border);
          border-radius: 8px;
          background: var(--cm-panel);
          padding: 1.35rem 1.5rem;
          margin-bottom: 1.4rem;
          box-shadow: var(--cm-shadow);
        }
        .cm-page-header h1 {
          color: var(--cm-heading);
          font-size: 2.05rem;
          line-height: 1.1;
          margin: 0.18rem 0 0.42rem 0;
          letter-spacing: 0;
        }
        .cm-page-header p {
          color: var(--cm-muted);
          max-width: 960px;
          margin: 0;
          font-size: 1.02rem;
        }
        .cm-kicker {
          color: var(--cm-teal);
          font-size: 0.78rem;
          font-weight: 700;
          letter-spacing: 0.02em;
          text-transform: uppercase;
        }
        .cm-section {
          margin: 1.15rem 0 0.75rem 0;
        }
        .cm-section h2 {
          color: var(--cm-heading);
          font-size: 1.08rem;
          line-height: 1.25;
          margin: 0 0 0.22rem 0;
          letter-spacing: 0;
        }
        .cm-section p {
          color: var(--cm-muted);
          margin: 0;
          font-size: 0.88rem;
        }
        .cm-metric {
          border: 1px solid var(--cm-border);
          border-radius: 8px;
          background: var(--cm-panel);
          padding: 0.95rem 1rem;
          min-height: 100px;
          box-shadow: var(--cm-shadow);
        }
        .cm-metric-label {
          color: var(--cm-muted);
          font-size: 0.76rem;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.02em;
          margin-bottom: 0.35rem;
        }
        .cm-metric-value {
          color: var(--cm-heading);
          font-size: 1.58rem;
          font-weight: 720;
          line-height: 1.05;
        }
        .cm-metric-caption {
          color: var(--cm-muted);
          font-size: 0.82rem;
          margin-top: 0.35rem;
        }
        .cm-inline-meta {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem;
          margin: 0.25rem 0 0.95rem 0;
        }
        .cm-inline-meta span {
          border: 1px solid var(--cm-border);
          border-radius: 999px;
          background: var(--cm-panel-soft);
          color: var(--cm-muted);
          padding: 0.25rem 0.62rem;
          font-size: 0.78rem;
        }
        .cm-stat-strip {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
          gap: 0.6rem;
          margin: 0.8rem 0 1rem 0;
        }
        .cm-stat {
          border: 1px solid var(--cm-border);
          border-radius: 8px;
          background: var(--cm-panel);
          padding: 0.72rem 0.8rem;
        }
        .cm-stat-label {
          color: var(--cm-muted);
          font-size: 0.72rem;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.02em;
        }
        .cm-stat-value {
          color: var(--cm-heading);
          font-size: 1.05rem;
          font-weight: 720;
          margin-top: 0.18rem;
        }
        .cm-legend {
          border: 1px solid var(--cm-border);
          border-radius: 8px;
          background: var(--cm-panel);
          padding: 0.85rem 0.9rem;
          margin-top: 1rem;
          display: grid;
          gap: 0.48rem;
          color: var(--cm-muted);
          font-size: 0.86rem;
        }
        .cm-dot {
          display: inline-block;
          width: 0.62rem;
          height: 0.62rem;
          border-radius: 999px;
          margin-right: 0.45rem;
          vertical-align: middle;
        }
        .cm-dot-high { background: #1f9d55; }
        .cm-dot-medium { background: #d97706; }
        .cm-dot-low { background: #6b7280; }
        .cm-dot-rejected { background: #dc2626; }
        .cm-legend-list {
          list-style: none;
          padding: 0;
          margin: 0.35rem 0 1rem 0;
          display: grid;
          gap: 0.5rem;
        }
        .cm-legend-list li {
          display: flex;
          align-items: center;
          gap: 0.55rem;
          color: var(--cm-text);
          font-size: 0.88rem;
        }
        .cm-legend-line {
          display: inline-block;
          width: 2.25rem;
          height: 0;
          border-top: 3px solid currentColor;
          border-radius: 999px;
        }
        .cm-legend-high { color: #1f9d55; }
        .cm-legend-medium { color: #d97706; }
        .cm-legend-low { color: #6b7280; }
        .cm-legend-rejected {
          color: #dc2626;
          border-top-style: dashed;
        }
        div[data-testid="stTabs"] {
          background: transparent;
        }
        div[data-testid="stTabs"] button {
          color: var(--cm-muted);
          padding-top: 0.75rem;
          padding-bottom: 0.75rem;
        }
        div[data-testid="stTabs"] button p {
          font-weight: 650;
        }
        div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
          background-color: var(--cm-accent);
          height: 3px;
          border-radius: 999px;
        }
        div[data-testid="stTextInput"] input,
        div[data-testid="stTextArea"] textarea,
        div[data-baseweb="select"] > div,
        div[data-baseweb="base-input"] {
          background: var(--cm-panel) !important;
          border-color: var(--cm-border) !important;
          border-radius: 8px !important;
          color: var(--cm-text) !important;
          box-shadow: none !important;
        }
        div[data-testid="stTextArea"] textarea {
          font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
          font-size: 0.88rem;
          line-height: 1.45;
        }
        div[data-testid="stButton"] button {
          border-radius: 8px;
          border: 1px solid #1d4ed8;
          background: #2563eb;
          color: #ffffff;
          font-weight: 700;
          box-shadow: 0 8px 16px rgba(37, 99, 235, 0.18);
        }
        div[data-testid="stButton"] button:hover {
          border-color: #1e40af;
          background: #1d4ed8;
          color: #ffffff;
        }
        div[data-testid="stCheckbox"] label,
        div[data-testid="stRadio"] label,
        div[data-testid="stToggle"] label,
        label {
          color: var(--cm-text) !important;
        }
        span[data-baseweb="tag"] {
          background-color: var(--cm-accent-soft) !important;
          color: #1e3a8a !important;
          border: 1px solid #bfdbfe !important;
          border-radius: 999px !important;
        }
        div[data-testid="stDataFrame"],
        div[data-testid="stExpander"],
        div[data-testid="stJson"],
        div[data-testid="stGraphVizChart"] {
          border-radius: 8px;
        }
        div[data-testid="stExpander"] {
          border-color: var(--cm-border) !important;
          background: var(--cm-panel) !important;
          box-shadow: var(--cm-shadow);
          margin-bottom: 1.25rem;
        }
        div[data-testid="stCaptionContainer"] {
          color: var(--cm-muted);
        }
        hr {
          border-color: var(--cm-border);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _section_header(st: Any, title: str, caption: str) -> None:
    st.subheader(title)
    if caption:
        st.caption(caption)


def _metric_card(col: Any, label: str, value: Any, caption: str) -> None:
    with col:
        st_value = value if not isinstance(value, float) else f"{value:.1f}"
        col.metric(label, st_value, help=caption)


def _format_mode(mode: str) -> str:
    return mode.replace("_", " ").title()


def _average(records: List[Dict[str, Any]], key: str) -> float:
    if not records:
        return 0.0
    return sum(float(record.get(key, 0) or 0) for record in records) / len(records)


def _preview(value: str, limit: int = 120) -> str:
    compact = " ".join(str(value).split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def _read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _aggregate_rows(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for record in records:
        row = {
            "episode_id": record.get("episode_id"),
            "proposed_edges": record.get("proposed_edge_count", 0),
            "verification_changed_retrieval": record.get("verification_changed_retrieval", False),
        }
        row.update({f"edges_{key}": value for key, value in record.get("edge_counts", {}).items()})
        row.update({f"chars_{key}": value for key, value in record.get("retrieved_context_chars", {}).items()})
        rows.append(row)
    return rows


if __name__ == "__main__":
    main()
