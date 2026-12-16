# Future Improvements

Step-by-step roadmap for the next iteration, ordered by impact and dependencies.

## Part A: Agent Harness

1. **Align skills with real tools.** Several skills mention tools that don't exist (`z-score`, `isolation_forest`, "selected detection tool"). Rewrite them to use real tool names (`run_pyod_model`, `compare_models`, …) and give each one a clear trigger, steps, and expected output.
2. **Load skills on demand.** Stop concatenating every `.md` file into the system prompt. Add a `load_skill(name)` tool (or a router node) that gives the agent a one-line index of skills and pulls in the full text only when needed. This means fewer tokens and less confusion.
3. **Conversation memory.** Each turn currently starts from scratch. Add a LangGraph checkpointer (`MemorySaver`/`SqliteSaver`) keyed by a Streamlit `thread_id` so follow-ups like "now explain the top 5" work.
4. **Typed graph state.** Move `df`, `scored_df`, `model`, and the rest out of `st.session_state` and into a typed LangGraph state (or a keyed data store). The graph then becomes testable outside Streamlit and safe to run concurrently.
5. **Structured tool outputs.** Return compact JSON (no `str(dict)`) with explicit `error` and `hint` fields instead of truncating text blindly. Summarize large tables, e.g. return the top-k rows plus a reference to the stored data.
6. **Better guardrails.** Replace the keyword-based `run_pyod_model` guard with an intent-classification node. Validate inputs before running tools: file paths inside an allowed directory, contamination in (0, 0.5), and limits on rows and features.
7. **Planning and reflection.** Add a planner node that drafts a short plan, such as profile → model → summarize → explain, plus a reflection node that checks results before answering (e.g. "anomaly rate ≫ contamination?").
8. **Human-in-the-loop.** Use LangGraph `interrupt()` to get approval before slow or expensive steps (deep models like autoencoder and VAE, or `compare_models` on large data).
9. **Resilience.** Retry with backoff on 429/503 errors (`llm.with_retry`), use a fallback model (`with_fallbacks`), and add per-tool timeouts. Make the step budget configurable.
10. **Observability.** Turn on LangSmith (or OpenTelemetry) tracing for every run. Log tokens, latency, and tool errors, and show the tool trajectory in the Streamlit sidebar.
11. **Streaming UX.** Use `graph.stream(..., stream_mode="updates")` to show tool progress and partial answers in the UI.

## Part B: Evaluation Harness

1. **Decouple for testing.** Expose `run_agent` through a headless entry point (no Streamlit) that returns the final answer, the full message trajectory, and the final state.
2. **Scenario dataset.** Build `eval/scenarios.jsonl` with 30–100 cases: `prompt`, optional setup (DGP params or a CSV), `expected_tools` (an ordered list or set), `forbidden_tools`, and answer checks. Include negative cases, e.g. "show schema" must not run a model.
3. **Deterministic unit tests.** Use a scripted fake LLM (like the `GenericFakeChatModel` approach) to test graph routing, the guard, step limits, and error handling in `pytest`, with no API calls.
4. **Trajectory metrics.** For live LLM runs, score tool-selection precision/recall, argument correctness (e.g. right `model_name`), order adherence, number of steps, and invalid tool calls.
5. **Outcome metrics with ground truth.** `DGP` already returns `y_train`/`y_test`. Score the agent's chosen model against them with ROC-AUC, PR-AUC, and precision@k, and check whether the agent recommends the best model in `compare_models`.
6. **Answer quality.** Use rule-based checks (numbers in the answer match tool outputs; no hallucinated columns) plus an LLM-as-judge rubric (faithfulness, completeness, clarity) with a fixed judge model and prompt.
7. **Robustness and safety set.** Add paraphrases, typos, ambiguous requests, missing data, bad file paths, and prompt-injection content inside CSV cells or column names.
8. **Cost and latency.** Record tokens, wall-clock time, and LLM calls per scenario, and set budgets per scenario.
9. **Runner and reporting.** Write `eval/run_eval.py` to run all scenarios N times (to measure LLM variance), write a CSV/HTML report, and compare it with a stored baseline. Alternatively, use LangSmith datasets and evaluators.
10. **CI regression gate.** Run the deterministic tests on every commit and a small live eval subset nightly or before merging changes to prompts, skills, or tools. Fail when metrics drop below the baseline.
