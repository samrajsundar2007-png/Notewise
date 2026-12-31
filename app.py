"""NoteWise Study Assistant — Gradio 6 Web UI.

Run with:
    python app.py

Tabs:
  - Chat: streaming cited answers, sources line, expandable retrieved passages, latency & cost
  - Documents: multi-PDF upload with validation, loaded docs table, remove button
  - Summary: map-reduce summary for one selected document with page range
  - Practice Questions: 5 JSON-validated practice questions with answers & page refs
  - Evaluation: latest results.csv table, summary metrics, charts, and local SQLite usage analytics
"""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
import pandas as pd

import llm
from core import analytics, rag, study_tools
from core.index import DocumentIndex
from core.loader import DocumentLoadError, load_directory, validate_and_load_pdf

APP_DIR = Path(__file__).resolve().parent
SAMPLE_DOCS_DIR = APP_DIR / "sample_docs"
EVAL_DIR = APP_DIR / "evaluation"
RESULTS_CSV = EVAL_DIR / "results.csv"
LATENCY_PNG = EVAL_DIR / "latency.png"
THRESHOLD_PNG = EVAL_DIR / "threshold_distribution.png"

# Global in-memory index pre-loaded with sample_docs/ on startup.
INDEX = DocumentIndex()


def _init_sample_docs() -> str:
    docs, errors = load_directory(SAMPLE_DOCS_DIR)
    loaded_count = 0
    messages: list[str] = []
    for doc in docs:
        try:
            chunks = INDEX.add_document(doc)
            loaded_count += 1
            messages.append(f"Loaded {doc.doc_name} ({doc.num_pages} pages, {chunks} chunks)")
        except Exception as exc:
            messages.append(f"Failed to index {doc.doc_name}: {exc}")
    for fname, err in errors:
        messages.append(f"Skipped {fname}: {err}")
    status = f"Preloaded {loaded_count} sample document(s)."
    if messages:
        status += " " + " | ".join(messages)
    print(status)
    return status


def _docs_table_rows() -> list[list]:
    return [
        [row["doc_name"], row["pages"], row["chunks"]]
        for row in INDEX.list_documents()
    ]


def _doc_choices(include_all: bool = False) -> list[str]:
    names = INDEX.get_doc_names()
    if include_all:
        return ["All documents"] + names
    return names


def _dropdown_updates():
    names = INDEX.get_doc_names()
    remove_val = names[0] if names else None
    sum_val = names[0] if names else None
    pq_choices = ["All documents"] + names if names else ["All documents"]
    pq_val = "All documents"
    return (
        gr.Dropdown(choices=names, value=remove_val),
        gr.Dropdown(choices=names, value=sum_val),
        gr.Dropdown(choices=pq_choices, value=pq_val),
    )


def _format_retrieved_markdown(retrieved) -> str:
    if not retrieved:
        return "_No passages retrieved yet._"
    parts: list[str] = []
    for i, r in enumerate(retrieved, start=1):
        parts.append(
            f"**{i}. {r.doc_name} — p. {r.page}** (similarity: `{r.score:.3f}`)\n\n"
            f"> {r.text}"
        )
    return "\n\n---\n\n".join(parts)


def _format_assistant_meta(ans: rag.RAGAnswer) -> str:
    """Format sources, flags, latency breakdown, and optional token/cost line."""
    lines: list[str] = []
    if ans.sources_line:
        lines.append(f"**{ans.sources_line}**")
    elif ans.declined:
        lines.append("_Sources: None (not found in documents)_")

    if ans.invalid_citations:
        stripped = ", ".join(ans.invalid_citations)
        lines.append(f"_[Flagged & stripped unverified citation(s): {stripped}]_")

    if ans.threshold_blocked:
        thresh = rag.get_similarity_threshold()
        lines.append(
            f"_Stopped before LLM call (best score `{ans.best_score:.3f}` < threshold `{thresh:.2f}`)._"
        )

    timing = (
        f"Latency — retrieval: `{ans.retrieval_time_s:.2f}s` | "
        f"generation: `{ans.generation_time_s:.2f}s` | "
        f"total: `{ans.total_time_s:.2f}s`"
    )
    if ans.total_tokens > 0:
        timing += f" | tokens: `{ans.total_tokens}` | approx cost: `${ans.approx_cost_usd:.6f}`"
    lines.append(f"_{timing}_")
    return "\n\n".join(lines)


def _format_api_banner() -> str:
    if llm.is_api_key_configured():
        return (
            f"**Status:** Ready | Model: `{llm.get_model_name()}` | "
            f"Threshold: `{rag.get_similarity_threshold():.2f}` | "
            f"Loaded docs: `{len(INDEX.documents)}`"
        )
    return (
        "**Warning: `GROQ_API_KEY` is not set.** "
        "Set `GROQ_API_KEY` in your environment or `.env` file to generate answers, summaries, "
        "and practice questions. Document loading and retrieval still work offline."
    )


def handle_chat(
    user_message: str,
    chat_history: list[dict],
    raw_history: list[dict],
):
    """Streaming chat handler (bonus #1) with strict per-turn retrieval."""
    clean_q = (user_message or "").strip()
    history = list(chat_history or [])
    llm_history = list(raw_history or [])

    if not clean_q:
        yield "", history, llm_history, "_Please enter a question._", _format_api_banner()
        return

    if not INDEX.chunks:
        msg = "No documents are loaded yet. Please upload at least one PDF in the **Documents** tab."
        history.append({"role": "user", "content": clean_q})
        history.append({"role": "assistant", "content": msg})
        yield "", history, llm_history, "_No passages retrieved (no documents loaded)._", _format_api_banner()
        return

    if not llm.is_api_key_configured():
        # Still run local retrieval so the student can see what would be retrieved.
        retrieved = INDEX.search(clean_q, top_k=4)
        best = retrieved[0].score if retrieved else 0.0
        if not retrieved or best < rag.get_similarity_threshold():
            msg = rag.NOT_FOUND_MESSAGE
            meta = (
                f"_Sources: None — best score `{best:.3f}` < threshold `{rag.get_similarity_threshold():.2f}` "
                "(LLM call skipped)._"
            )
        else:
            msg = (
                "Cannot generate an answer because **`GROQ_API_KEY` is not set**. "
                "Add it to your environment or `.env` file (see `.env.example`) and restart."
            )
            meta = "_Retrieval worked locally; see passages below._"
        history.append({"role": "user", "content": clean_q})
        history.append({"role": "assistant", "content": f"{msg}\n\n{meta}"})
        yield "", history, llm_history, _format_retrieved_markdown(retrieved), _format_api_banner()
        return

    history.append({"role": "user", "content": clean_q})
    history.append({"role": "assistant", "content": "Searching documents..."})
    yield "", history, llm_history, "_Retrieving passages..._", _format_api_banner()

    final_ans: rag.RAGAnswer | None = None
    for partial, ans in rag.answer_question_stream(
        clean_q,
        index=INDEX,
        history=llm_history,
        top_k=4,
    ):
        if ans is None:
            history[-1] = {"role": "assistant", "content": partial}
            yield "", history, llm_history, "_Generating answer..._", _format_api_banner()
        else:
            final_ans = ans

    if final_ans is None:
        return

    if final_ans.error:
        display_text = final_ans.answer
    else:
        meta = _format_assistant_meta(final_ans)
        display_text = f"{final_ans.answer}\n\n---\n{meta}"
        # Log to local SQLite analytics (Bonus #3).
        analytics.log_query(
            question=clean_q,
            best_score=final_ans.best_score,
            declined=final_ans.declined,
            threshold_blocked=final_ans.threshold_blocked,
            retrieval_time_s=final_ans.retrieval_time_s,
            generation_time_s=final_ans.generation_time_s,
            total_time_s=final_ans.total_time_s,
            total_tokens=final_ans.total_tokens,
            approx_cost_usd=final_ans.approx_cost_usd,
        )

    history[-1] = {"role": "assistant", "content": display_text}
    # Store clean text (without metadata footer) in raw history for follow-up rewriting.
    if not final_ans.error:
        llm_history.append({"role": "user", "content": clean_q})
        llm_history.append({"role": "assistant", "content": final_ans.answer})

    yield (
        "",
        history,
        llm_history,
        _format_retrieved_markdown(final_ans.retrieved),
        _format_api_banner(),
    )


def handle_clear_chat():
    return [], [], "_No passages retrieved yet._"


def handle_upload_files(files):
    """Validate and add uploaded PDFs without disturbing already loaded docs."""
    if not files:
        dd1, dd2, dd3 = _dropdown_updates()
        return "No files selected.", _docs_table_rows(), dd1, dd2, dd3, _format_api_banner()

    statuses: list[str] = []
    for f in files:
        file_path = f.name if hasattr(f, "name") else str(f)
        display_name = Path(file_path).name
        try:
            doc = validate_and_load_pdf(file_path, display_name=display_name)
            num_chunks = INDEX.add_document(doc)
            statuses.append(f"Added **{doc.doc_name}** ({doc.num_pages} pages, {num_chunks} chunks).")
        except DocumentLoadError as exc:
            statuses.append(f"Rejected: {exc}")
        except Exception as exc:
            statuses.append(f"Rejected '{display_name}': Unexpected error ({exc}).")

    dd1, dd2, dd3 = _dropdown_updates()
    return "\n\n".join(statuses), _docs_table_rows(), dd1, dd2, dd3, _format_api_banner()


def handle_remove_doc(doc_name: str):
    if not doc_name:
        dd1, dd2, dd3 = _dropdown_updates()
        return "Select a document to remove.", _docs_table_rows(), dd1, dd2, dd3, _format_api_banner()
    removed = INDEX.remove_document(doc_name)
    dd1, dd2, dd3 = _dropdown_updates()
    if removed:
        msg = f"Removed **{doc_name}** from the index."
    else:
        msg = f"Document '{doc_name}' was not found."
    return msg, _docs_table_rows(), dd1, dd2, dd3, _format_api_banner()


def handle_summarize(doc_name: str) -> str:
    if not doc_name:
        return "Please load and select a document first."
    if not llm.is_api_key_configured():
        return "**Error:** `GROQ_API_KEY` is not set. Add it to your environment or `.env` file."
    doc = INDEX.get_document(doc_name)
    if doc is None:
        return f"Document '{doc_name}' is no longer loaded."

    res = study_tools.summarize_document(doc)
    if res.error:
        return f"**Error:** {res.error}"

    mode = "single-pass" if res.section_count == 1 else f"map-reduce ({res.section_count} sections)"
    return (
        f"### Summary: {res.doc_name} ({res.page_range})\n\n"
        f"{res.summary}\n\n"
        f"---\n"
        f"_Method: {mode} | Latency: `{res.latency_s:.2f}s` | "
        f"Tokens: `{res.total_tokens}` | Approx cost: `${res.approx_cost_usd:.6f}`_"
    )


def handle_practice_questions(selection: str) -> str:
    if not INDEX.chunks:
        return "No documents are loaded yet. Upload at least one PDF first."
    if not llm.is_api_key_configured():
        return "**Error:** `GROQ_API_KEY` is not set. Add it to your environment or `.env` file."

    if not selection or selection == "All documents":
        chunks = INDEX.get_doc_chunks(None)
        label = "All loaded documents"
    else:
        chunks = INDEX.get_doc_chunks(selection)
        label = selection

    res = study_tools.generate_practice_questions(chunks, scope_label=label, num_questions=5)
    if res.error:
        return f"**Error:** {res.error}"

    blocks = [f"### 5 Practice Questions — {res.scope_label}\n"]
    for idx, q in enumerate(res.questions, start=1):
        blocks.append(
            f"**Q{idx}. {q.question}**\n\n"
            f"- *Model Answer:* {q.answer}\n"
            f"- *Reference:* `{q.doc_name}, p. {q.page}`"
        )
    blocks.append(
        "---\n"
        f"_JSON validated (attempts: `{res.attempts}`) | Latency: `{res.latency_s:.2f}s` | "
        f"Tokens: `{res.total_tokens}` | Approx cost: `${res.approx_cost_usd:.6f}`_"
    )
    return "\n\n".join(blocks)


def load_evaluation_view():
    """Load latest evaluation/results.csv summary + table and live SQLite analytics."""
    # Evaluation results
    if RESULTS_CSV.exists():
        df = pd.read_csv(RESULTS_CSV)
        lines = ["### Latest Evaluation Summary (`evaluation/results.csv`)\n"]
        if "question_type" in df.columns:
            summary_rows = []
            for qtype in ["direct", "multi_passage", "absent"]:
                sub = df[df["question_type"] == qtype]
                if sub.empty:
                    continue
                avg_lat = pd.to_numeric(sub.get("response_time_s", 0), errors="coerce").mean()
                if qtype == "absent":
                    decl_rate = (sub["declined_correctly"].astype(str).str.lower() == "true").mean() * 100
                    summary_rows.append(
                        f"| `{qtype}` | {len(sub)} | — | — | {decl_rate:.1f}% declined | {avg_lat:.2f}s |"
                    )
                else:
                    corr = (sub["answer_correct"].astype(str).str.lower() == "true").mean() * 100
                    src = (sub["source_accurate"].astype(str).str.lower() == "true").mean() * 100
                    summary_rows.append(
                        f"| `{qtype}` | {len(sub)} | {corr:.1f}% | {src:.1f}% | — | {avg_lat:.2f}s |"
                    )
            lines.append(
                "| Type | Count | Auto Correct | Source Accurate | Decline Rate | Avg Latency |\n"
                "| --- | --- | --- | --- | --- | --- |\n"
                + "\n".join(summary_rows)
            )
        summary_md = "\n\n".join(lines)
        eval_df = df
    else:
        summary_md = (
            "_No `evaluation/results.csv` found yet. Run `python evaluation/run_evaluation.py` "
            "(with `GROQ_API_KEY` set) and click Refresh._"
        )
        eval_df = pd.DataFrame(
            columns=["id", "question_type", "question", "response_time_s", "answer_correct", "source_accurate", "declined_correctly"]
        )

    # Usage analytics (Bonus #3)
    stats = analytics.get_summary_stats()
    analytics_md = (
        f"### Live Session Analytics (SQLite)\n\n"
        f"- **Questions asked:** `{stats['total_questions']}`\n"
        f"- **Average latency:** `{stats['avg_latency_s']:.2f}s`\n"
        f"- **Unanswered / declined share:** `{stats['unanswered_share']:.1f}%`\n"
        f"- **Total tokens used:** `{stats['total_tokens']}`\n"
        f"- **Estimated total cost:** `${stats['total_cost_usd']:.6f}`"
    )
    recent_rows = analytics.get_recent_queries(limit=10)
    lat_img = str(LATENCY_PNG) if LATENCY_PNG.exists() else None
    thresh_img = str(THRESHOLD_PNG) if THRESHOLD_PNG.exists() else None
    return summary_md, eval_df, lat_img, thresh_img, analytics_md, recent_rows


CUSTOM_CSS = """
.gradio-container { max-width: 1180px !important; }
"""


def build_app() -> gr.Blocks:
    initial_rows = _docs_table_rows()
    initial_names = INDEX.get_doc_names()
    initial_single_val = initial_names[0] if initial_names else None
    initial_pq_choices = ["All documents"] + initial_names if initial_names else ["All documents"]

    init_summary, init_eval_df, init_lat_img, init_thresh_img, init_analytics_md, init_recent = (
        load_evaluation_view()
    )

    with gr.Blocks(title="NoteWise Study Assistant") as demo:
        gr.Markdown(
            "# NoteWise Study Assistant\n"
            "AI Study & Knowledge Assistant with cited RAG answers, prompt-injection defense, "
            "map-reduce summaries, and practice questions."
        )
        status_banner = gr.Markdown(_format_api_banner())
        raw_history_state = gr.State([])

        with gr.Tabs():
            # --- Tab 1: Chat ---
            with gr.Tab("Chat"):
                chatbot = gr.Chatbot(height=450, label="Study Chat")
                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="Ask a question about your uploaded study documents...",
                        label="Your Question",
                        scale=5,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                    clear_btn = gr.Button("Clear Chat", scale=1)

                with gr.Accordion("Show retrieved passages", open=False):
                    retrieved_md = gr.Markdown("_No passages retrieved yet._")

                send_btn.click(
                    handle_chat,
                    inputs=[msg_box, chatbot, raw_history_state],
                    outputs=[msg_box, chatbot, raw_history_state, retrieved_md, status_banner],
                )
                msg_box.submit(
                    handle_chat,
                    inputs=[msg_box, chatbot, raw_history_state],
                    outputs=[msg_box, chatbot, raw_history_state, retrieved_md, status_banner],
                )
                clear_btn.click(
                    handle_clear_chat,
                    inputs=None,
                    outputs=[chatbot, raw_history_state, retrieved_md],
                )

            # --- Tab 2: Documents ---
            with gr.Tab("Documents"):
                gr.Markdown(
                    "Upload PDFs (max **20 MB** each). Non-PDF files, empty files, corrupted files, "
                    "and scanned image-only PDFs are rejected safely without affecting already loaded documents."
                )
                upload_files = gr.File(
                    label="Upload PDF Documents (multiple allowed)",
                    file_count="multiple",
                )
                upload_btn = gr.Button("Add Uploaded Files", variant="primary")
                upload_status = gr.Markdown("")

                docs_table = gr.Dataframe(
                    headers=["Document Name", "Pages", "Chunks"],
                    value=initial_rows,
                    interactive=False,
                    label="Loaded Documents",
                )
                with gr.Row():
                    remove_dropdown = gr.Dropdown(
                        choices=initial_names,
                        value=initial_single_val,
                        label="Select Document to Remove",
                        scale=4,
                    )
                    remove_btn = gr.Button("Remove Document", variant="stop", scale=1)

            # --- Tab 3: Summary ---
            with gr.Tab("Summary"):
                gr.Markdown("Generate a structured study summary (uses map-reduce for longer documents).")
                with gr.Row():
                    sum_dropdown = gr.Dropdown(
                        choices=initial_names,
                        value=initial_single_val,
                        label="Select Document",
                        scale=4,
                    )
                    sum_btn = gr.Button("Summarize", variant="primary", scale=1)
                sum_output = gr.Markdown("_Select a document and click **Summarize**._")
                sum_btn.click(handle_summarize, inputs=[sum_dropdown], outputs=[sum_output])

            # --- Tab 4: Practice Questions ---
            with gr.Tab("Practice Questions"):
                gr.Markdown(
                    "Generate **5 practice questions** with short model answers and page references "
                    "(strictly JSON-validated with one automatic retry)."
                )
                with gr.Row():
                    pq_dropdown = gr.Dropdown(
                        choices=initial_pq_choices,
                        value="All documents",
                        label="Select Document Scope",
                        scale=4,
                    )
                    pq_btn = gr.Button("Generate 5 practice questions", variant="primary", scale=1)
                pq_output = gr.Markdown("_Select a scope and click **Generate 5 practice questions**._")
                pq_btn.click(handle_practice_questions, inputs=[pq_dropdown], outputs=[pq_output])

            # --- Tab 5: Evaluation & Analytics ---
            with gr.Tab("Evaluation"):
                refresh_btn = gr.Button("Refresh Evaluation & Analytics")
                eval_summary_md = gr.Markdown(init_summary)
                eval_table = gr.Dataframe(
                    value=init_eval_df,
                    interactive=False,
                    label="evaluation/results.csv",
                    wrap=True,
                )
                with gr.Row():
                    lat_chart = gr.Image(value=init_lat_img, label="Latency Chart", type="filepath")
                    thresh_chart = gr.Image(
                        value=init_thresh_img, label="Similarity Threshold Distribution", type="filepath"
                    )
                analytics_md = gr.Markdown(init_analytics_md)
                recent_table = gr.Dataframe(
                    headers=["Timestamp", "Question", "Best Score", "Declined", "Latency (s)", "Tokens"],
                    value=init_recent,
                    interactive=False,
                    label="Recent Queries (SQLite)",
                )
                refresh_btn.click(
                    load_evaluation_view,
                    inputs=None,
                    outputs=[eval_summary_md, eval_table, lat_chart, thresh_chart, analytics_md, recent_table],
                )

        # Wire upload / remove actions after all dropdowns exist.
        upload_btn.click(
            handle_upload_files,
            inputs=[upload_files],
            outputs=[upload_status, docs_table, remove_dropdown, sum_dropdown, pq_dropdown, status_banner],
        )
        remove_btn.click(
            handle_remove_doc,
            inputs=[remove_dropdown],
            outputs=[upload_status, docs_table, remove_dropdown, sum_dropdown, pq_dropdown, status_banner],
        )

    return demo


def _get_optional_auth() -> tuple[str, str] | None:
    """Bonus #4: optional Gradio login configured via env vars."""
    user = os.getenv("APP_USERNAME", "").strip()
    pw = os.getenv("APP_PASSWORD", "").strip()
    if user and pw:
        return (user, pw)
    return None


if __name__ == "__main__":
    _init_sample_docs()
    app = build_app()
    auth = _get_optional_auth()
    if auth:
        print("Gradio password login enabled via APP_USERNAME/APP_PASSWORD.")
    app.launch(
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
        auth=auth,
    )
