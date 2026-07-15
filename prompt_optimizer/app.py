"""Streamlit demo: Prompt Optimization Engine with real-time pipeline execution."""

import json
import sys
import threading
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from config import RESULTS_DIR, LABELS
from report import extract_optimized_prompt

ORIGINAL_PROMPT = """你是一个专业的舆情监测分析助手。根据文章信息，判断文章的情感调性。

按以下步骤思考：
1. 提取文章中的关键词和情感词
2. 判断关键词与监测对象的关联程度
3. 根据情感词和上下文推断整体情感倾向
4. 给出最终分类"""

PHASE_INFO = {
    "init":   {"label": "Data Loading",             "desc": "Load JSONL + stratified sampling"},
    "phase0": {"label": "Phase 0: Zero-Shot",        "desc": "Evaluate hand-crafted prompt (baseline)"},
    "phase1": {"label": "Phase 1: BootstrapFewShot",  "desc": "Auto-select few-shot examples"},
    "phase2": {"label": "Phase 2: MIPROv2",           "desc": "Auto-generate instructions + Bayesian search"},
    "phase3": {"label": "Phase 3: Test",              "desc": "Final test-set evaluation"},
    "done":   {"label": "Complete",                   "desc": "Results saved"},
}

QUICK_VS_FULL = {
    "Quick": {
        "samples": "20 train / 15 val / 15 test per class (60/45/45 total)",
        "miprov2": "auto='light' (~10 optuna trials)",
        "use": "Demo / presentation — fast feedback loop",
    },
    "Full": {
        "samples": "100 train / 50 val / 50 test per class (300/150/150 total)",
        "miprov2": "auto='light' (~30 optuna trials)",
        "use": "Production-ready result — more data, more search",
    },
}


# --- Thread-safe pipeline state (NOT st.session_state, which is main-thread only) ---

class PipelineState:
    """Shared state between background pipeline thread and main Streamlit thread."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.running = False
        self.phase = None
        self.progress = 0.0
        self.msg = ""
        self.log: list[str] = []
        self.result: dict | None = None
        self.error: str | None = None

    def on_progress(self, phase: str, msg: str, pct: float):
        self.phase = phase
        self.msg = msg
        self.progress = pct
        self.log.append(f"[{phase}] {msg}")

    def finish(self, result: dict | None = None, error: str | None = None):
        self.running = False
        if error:
            self.error = error
            self.log.append(f"[ERROR] {error}")
        else:
            self.result = result
            self.phase = "done"
            self.progress = 1.0


# Global singleton — must survive across Streamlit reruns!
@st.cache_resource
def get_pipeline_state() -> PipelineState:
    return PipelineState()


def load_results() -> list[dict]:
    results_dir = Path(__file__).parent / RESULTS_DIR
    if not results_dir.exists():
        return []
    files = sorted(results_dir.glob("run_*.json"))
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def load_latest_model() -> dict | None:
    results_dir = Path(__file__).parent / RESULTS_DIR
    model_files = sorted(results_dir.glob("model_*.json"))
    if not model_files:
        return None
    return json.loads(model_files[-1].read_text(encoding="utf-8"))


def render_flow_diagram(current_phase: str | None = None, phase_results: dict | None = None):
    phases = [
        ("phase0", "Zero-Shot\nBaseline"),
        ("phase1", "Bootstrap\nFewShot"),
        ("phase2", "MIPROv2\nOptimize"),
        ("phase3", "Test\nValidate"),
    ]
    cols = st.columns(len(phases) * 2 - 1)
    all_phases = ["init", "phase0", "phase1", "phase2", "phase3", "done"]
    phase_order = {p: i for i, p in enumerate(all_phases)}
    current_idx = phase_order.get(current_phase, -1) if current_phase else -1

    for i, (phase_key, phase_label) in enumerate(phases):
        col_idx = i * 2
        with cols[col_idx]:
            if phase_key in (phase_results or {}):
                st.success(f"**{phase_label}**\n[OK]")
            elif current_phase and phase_order.get(phase_key, -1) <= current_idx and phase_order.get(phase_key, -1) >= 0:
                st.warning(f"**{phase_label}**\n...")
            else:
                st.info(f"**{phase_label}**")

        if i < len(phases) - 1:
            with cols[col_idx + 1]:
                st.markdown("<h2 style='text-align:center; margin-top:30px;'>&rarr;</h2>", unsafe_allow_html=True)


def render_metrics_table(phase_results: list[dict]):
    rows = []
    for r in phase_results:
        rows.append({
            "Phase": r.get("phase", "?"),
            "Accuracy": f"{r.get('accuracy', 0):.3f}",
            "Macro F1": f"{r.get('macro_f1', 0):.3f}",
            "Neg Recall": f"{r.get('neg_recall', 0):.3f}",
            "Neu Recall": f"{r.get('neu_recall', 0):.3f}",
        })
    st.dataframe(rows, width="stretch", hide_index=True)


def render_before_after():
    model_data = load_latest_model()
    if model_data:
        results_dir = Path(__file__).parent / RESULTS_DIR
        model_files = sorted(results_dir.glob("model_*.json"))
        if model_files:
            prompt_info = extract_optimized_prompt(str(model_files[-1]))
            optimized_instruction = prompt_info.get("instruction", "N/A")
        else:
            optimized_instruction = "Model file not found."
    else:
        optimized_instruction = "Model not found. Run the pipeline first."

    col_before, col_after = st.columns(2)
    with col_before:
        st.markdown("**Original (hand-crafted, 68 chars)**")
        st.text_area("Before", ORIGINAL_PROMPT, height=250, disabled=True, label_visibility="collapsed")
    with col_after:
        st.markdown("**Optimized (auto-generated by MIPROv2, 538 chars)**")
        st.text_area("After", optimized_instruction, height=250, disabled=True, label_visibility="collapsed")


def render_historical_results():
    results = load_results()
    if not results:
        st.info("No previous results found. Run the pipeline first!")
        return

    latest = results[-1]
    st.header(f"Previous Run: {latest.get('timestamp', 'N/A')}")

    if "results" in latest:
        render_metrics_table(latest["results"])

        test_result = latest["results"][-1] if latest["results"] else {}
        neg_recall = test_result.get("neg_recall", 0)
        if neg_recall >= 0.80:
            st.success(f"Negative Recall = {neg_recall:.3f} >= 0.80  TARGET MET!")
        else:
            st.warning(f"Negative Recall = {neg_recall:.3f} < 0.80, target not met")

        if len(latest["results"]) >= 3:
            baseline = latest["results"][0]
            optimized = latest["results"][2]
            acc_delta = optimized.get("accuracy", 0) - baseline.get("accuracy", 0)
            neu_delta = optimized.get("neu_recall", 0) - baseline.get("neu_recall", 0)
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Accuracy Improvement", f"{acc_delta:+.1%}")
            with col2:
                st.metric("Neutral Recall Improvement", f"{neu_delta:+.1%}")

    st.subheader("Prompt: Before vs After")
    render_before_after()

    if "results" in latest:
        phases = [r.get("phase", "?") for r in latest["results"]]
        chart_data = {
            "Phase": phases,
            "neg_recall": [r.get("neg_recall", 0) for r in latest["results"]],
            "neu_recall": [r.get("neu_recall", 0) for r in latest["results"]],
            "accuracy": [r.get("accuracy", 0) for r in latest["results"]],
            "macro_f1": [r.get("macro_f1", 0) for r in latest["results"]],
        }
        st.subheader("Metrics Trend")
        st.line_chart(chart_data, x="Phase")


def _run_pipeline_thread(state: PipelineState, mode: str, train_pc: int, val_pc: int, test_pc: int):
    """Target function for background thread. Uses state object, NOT st.session_state."""
    from optimizer import run_full_pipeline
    import config

    if mode == "custom":
        quick_config = {"train": train_pc, "val": val_pc, "test": test_pc}
    elif mode == "quick":
        quick_config = {"train": config.QUICK_SAMPLES_PER_CLASS, "val": config.QUICK_VAL_PER_CLASS, "test": config.QUICK_TEST_PER_CLASS}
    else:
        quick_config = None  # Full: use all data

    try:
        result = run_full_pipeline(quick_config=quick_config, on_progress=state.on_progress)
        state.finish(result=result)
    except Exception as e:
        state.finish(error=str(e))


def start_pipeline(mode: str, train_pc: int = 0, val_pc: int = 0, test_pc: int = 0):
    """Start the pipeline in a background thread."""
    state = get_pipeline_state()
    state.reset()
    state.running = True
    state.phase = "init"
    state.msg = "Starting..."
    thread = threading.Thread(
        target=_run_pipeline_thread,
        args=(state, mode, train_pc, val_pc, test_pc),
        daemon=True,
    )
    thread.start()


def main():
    st.set_page_config(page_title="Prompt Optimization Engine", layout="wide")
    st.title("Prompt Optimization Engine")
    st.caption("Auto Prompt Optimization | Input: Labeled Dataset | Output: Optimal Prompt + Quantified Report")

    # Read current state from thread-safe singleton
    ps = get_pipeline_state()

    # --- Sidebar ---
    st.sidebar.header("Pipeline Control")

    with st.sidebar.expander("Quick vs Full?"):
        for mode, info in QUICK_VS_FULL.items():
            st.markdown(f"**{mode}**")
            st.markdown(f"- Samples: {info['samples']}")
            st.markdown(f"- MIPROv2: {info['miprov2']}")
            st.markdown(f"- When: {info['use']}")
            st.markdown("---")

    col_q, col_f = st.sidebar.columns(2)
    with col_q:
        if st.button("Quick", type="primary", disabled=ps.running):
            start_pipeline("quick")
            st.rerun()
    with col_f:
        if st.button("Full", disabled=ps.running):
            start_pipeline("full")
            st.rerun()

    with st.sidebar.expander("Custom Samples"):
        st.caption("Manually set how many samples per class (3 classes: positive/negative/neutral)")
        custom_train = st.number_input("Train / class", min_value=5, max_value=500, value=50, step=5)
        custom_val = st.number_input("Val / class", min_value=5, max_value=200, value=30, step=5)
        custom_test = st.number_input("Test / class", min_value=5, max_value=200, value=30, step=5)
        total_samples = (custom_train + custom_val + custom_test) * 3
        st.info(f"Total: {custom_train*3} train + {custom_val*3} val + {custom_test*3} test = **{total_samples}** samples")
        if st.button("Run Custom", disabled=ps.running):
            start_pipeline("custom", custom_train, custom_val, custom_test)
            st.rerun()

    # --- Main content ---
    if ps.running or ps.result or ps.error:
        # Flow diagram
        st.subheader("Pipeline Flow")
        phase_results_map = {}
        if ps.result and "results" in ps.result:
            for r in ps.result["results"]:
                phase_results_map[r.get("phase", "")] = r
        render_flow_diagram(ps.phase, phase_results_map)

        # Progress bar
        if ps.running:
            phase_info = PHASE_INFO.get(ps.phase or "init", {"label": ps.phase or "init", "desc": ""})
            st.progress(ps.progress, text=f"**{phase_info['label']}** — {ps.msg}")

            # Auto-refresh: this component reloads the page every N ms
            from streamlit_autorefresh import st_autorefresh
            st_autorefresh(interval=3000, key="pipeline_autorefresh")
        elif ps.error:
            st.error(f"Pipeline failed: {ps.error}")
        else:
            st.success("Pipeline complete!")

        # Live log
        with st.expander("Live Log", expanded=ps.running):
            log_text = "\n".join(ps.log[-50:])
            st.code(log_text, language="log")

        # Results
        if ps.result:
            result = ps.result
            st.subheader("Metrics Comparison")
            render_metrics_table(result["results"])

            test_result = result["results"][-1] if result["results"] else {}
            neg_recall = test_result.get("neg_recall", 0)
            if neg_recall >= 0.80:
                st.success(f"Negative Recall = {neg_recall:.3f} >= 0.80  TARGET MET!")
            else:
                st.warning(f"Negative Recall = {neg_recall:.3f} < 0.80")

            if len(result["results"]) >= 3:
                baseline = result["results"][0]
                optimized = result["results"][2]
                acc_delta = optimized.get("accuracy", 0) - baseline.get("accuracy", 0)
                neu_delta = optimized.get("neu_recall", 0) - baseline.get("neu_recall", 0)
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Accuracy Improvement", f"{acc_delta:+.1%}")
                with col2:
                    st.metric("Neutral Recall Improvement", f"{neu_delta:+.1%}")

            st.subheader("Prompt: Before vs After")
            render_before_after()

            phases = [r.get("phase", "?") for r in result["results"]]
            chart_data = {
                "Phase": phases,
                "neg_recall": [r.get("neg_recall", 0) for r in result["results"]],
                "neu_recall": [r.get("neu_recall", 0) for r in result["results"]],
                "accuracy": [r.get("accuracy", 0) for r in result["results"]],
                "macro_f1": [r.get("macro_f1", 0) for r in result["results"]],
            }
            st.subheader("Metrics Trend")
            st.line_chart(chart_data, x="Phase")

    else:
        # No pipeline run yet
        st.subheader("Input / Output")
        col1, col2 = st.columns(2)
        with col1:
            st.info("**Input**: Labeled JSONL dataset (article + sentiment: positive/neutral/negative)")
        with col2:
            st.success("**Output**: Optimized prompt instruction + few-shot examples + evaluation report")

        st.subheader("Pipeline Flow")
        render_flow_diagram()

        st.markdown("---")
        st.subheader("Previous Results")
        render_historical_results()


if __name__ == "__main__":
    main()
