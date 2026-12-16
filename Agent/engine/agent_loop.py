import os
import sys

ROOT_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.append(ROOT_DIR)

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from engine.tool_schema import build_tools


# Max LLM->tool round trips. Each round = 2 graph steps (agent + tools).
MAX_STEPS = 5

ANOMALY_TERMS = [
    "anomaly", "anomalies", "outlier", "outliers", "detect", "detection",
    "model", "hbos", "ecod", "iforest", "pca", "ocsvm", "gmm", "knn",
    "lof", "cblof", "autoencoder", "vae",
]

GUARD_MESSAGE = (
    "Your dataset is loaded and ready.\n\n"
    "You can ask me to:\n"
    "- Profile the dataset\n"
    "- Show schema\n"
    "- Analyze missing values\n"
    "- Review numeric statistics\n"
    "- Review categorical statistics\n"
    "- Run anomaly detection\n"
    "- Compare anomaly detection models"
)


def build_graph(llm, state, prompt):
    """
    LangGraph ReAct-style loop:

        START -> agent --(tool calls)--> tools -> agent ...
                   |--(run_pyod_model not requested)--> guard -> END
                   |--(final text)--> END
    """

    tools = build_tools(state)
    llm_with_tools = llm.bind_tools(tools)  # exposes tool schemas to the LLM

    # --- Node: call the LLM on the running message history ---
    def agent(graph_state: MessagesState):
        try:
            response = llm_with_tools.invoke(graph_state["messages"])
        except Exception as e:
            # Turn API failures into a final answer (ends the graph).
            err = str(e)
            # Rate limits: Gemini says RESOURCE_EXHAUSTED, OpenRouter/OpenAI use 429.
            if "RESOURCE_EXHAUSTED" in err or "429" in err:
                err = (
                    "LLM API quota exceeded.\n\n"
                    "You have reached the current rate limit "
                    "for the configured LLM provider.\n"
                    "Please try again later."
                )
            else:
                err = f"LLM request failed:\n\n{err}"
            return {"messages": [AIMessage(content=err)]}

        for call in response.tool_calls:
            print(f"[TOOL] {call['name']} Args={call['args']}")
        return {"messages": [response]}

    # --- Node: safeguard short-circuit (same behaviour as before) ---
    def guard(graph_state: MessagesState):
        return {"messages": [AIMessage(content=GUARD_MESSAGE)]}

    # --- Router: decide where to go after the agent node ---
    def route(graph_state: MessagesState):
        last = graph_state["messages"][-1]
        if not getattr(last, "tool_calls", None):
            return END
        # Block modeling unless the user actually asked for it.
        wants_model = any(t in prompt.lower() for t in ANOMALY_TERMS)
        if not wants_model and any(
            c["name"] == "run_pyod_model" for c in last.tool_calls
        ):
            return "guard"
        return "tools"

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools))  # runs tool calls, appends ToolMessages
    graph.add_node("guard", guard)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, ["tools", "guard", END])
    graph.add_edge("tools", "agent")
    graph.add_edge("guard", END)
    return graph.compile()


def run_agent(
    prompt,
    client,
    state,
    system_prompt
):
    """
    Run one user turn through the LangGraph agent.

    client: any LangChain chat model (built in app.py from LLM_MODEL).
    state:  dict-like store (Streamlit session_state) shared with tools.
    """

    app = build_graph(client, state, prompt)

    try:
        result = app.invoke(
            {"messages": [
                SystemMessage(content=system_prompt),
                HumanMessage(content=prompt),
            ]},
            # Step cap: agent+tools = 2 graph steps per round, so at most
            # MAX_STEPS LLM calls (same budget as the old for-loop).
            config={"recursion_limit": 2 * MAX_STEPS},
        )
    except GraphRecursionError:
        return (
            "Stopped after reaching the maximum "
            f"reasoning limit ({MAX_STEPS} steps)."
        )

    # Some providers return content as a list of parts; .text flattens it.
    answer = result["messages"][-1].text
    return answer or "The LLM returned no valid content."
