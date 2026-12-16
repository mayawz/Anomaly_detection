# engine/tool_schema.py
#
# LangChain tool definitions. Each tool keeps the same name, description and
# arguments as the former Gemini FunctionDeclarations; execution is still
# delegated to engine/tool_executor.execute_tool so tools/ stays unchanged.

from typing import Literal, Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from engine.tool_executor import execute_tool


MAX_TOOL_OUTPUT_CHARS = 5000

MODEL_NAMES = Literal[
    "hbos", "ecod", "iforest", "pca", "ocsvm", "gmm",
    "knn", "lof", "cblof", "autoencoder", "vae",
]


# =====================================================
# ARGUMENT SCHEMAS (Pydantic -> JSON schema sent to the LLM)
# =====================================================

class NoArgs(BaseModel):
    pass


class LoadDataArgs(BaseModel):
    file_path: str = Field(description="Path to the CSV file")


class DGPArgs(BaseModel):
    n_train: Optional[int] = Field(None, description="Number of training samples")
    n_test: Optional[int] = Field(None, description="Number of testing samples")
    n_features: Optional[int] = Field(None, description="Number of numerical features")
    contamination: Optional[float] = Field(None, description="Fraction of anomalies")


class RunModelArgs(BaseModel):
    model_name: MODEL_NAMES = Field(description="Anomaly detection model")
    contamination: Optional[float] = Field(None, description="Expected anomaly rate")


class TopAnomaliesArgs(BaseModel):
    n: Optional[int] = Field(None, description="Number of anomalies to return")


class ExplainArgs(BaseModel):
    top_n: Optional[int] = Field(None, description="Number of anomalies to explain")


class CompareArgs(BaseModel):
    contamination: Optional[float] = Field(None, description="Expected anomaly rate")


# (name, description, args_schema) — mirrors the previous declarations.
TOOL_SPECS = [
    ("load_data", "Load a CSV dataset from a file path.", LoadDataArgs),
    (
        "DGP",
        "Generate a synthetic anomaly detection dataset. "
        "Use this whenever the user asks for synthetic data, "
        "sample data, demo data, benchmark data, mock data, "
        "toy data, random data, generated data, or anomaly "
        "detection training data.",
        DGPArgs,
    ),
    ("profile_dataset", "Generate a complete dataset profile.", NoArgs),
    ("get_schema", "Return dataset schema and column types.", NoArgs),
    ("get_missingness_summary", "Return missing value statistics.", NoArgs),
    ("get_numeric_summary", "Return summary statistics for numeric columns.", NoArgs),
    ("get_categorical_summary", "Return summary statistics for categorical columns.", NoArgs),
    ("run_pyod_model", "Run an anomaly detection model using PyOD.", RunModelArgs),
    ("summarize_anomalies", "Summarize anomaly detection results.", NoArgs),
    ("get_top_anomalies", "Return the highest-scoring anomalies.", TopAnomaliesArgs),
    ("explain_anomalies", "Explain the most important anomaly drivers.", ExplainArgs),
    (
        "compare_models",
        "Compare anomaly detection models and return anomaly counts and rates.",
        CompareArgs,
    ),
]


def _make_tool(name, description, args_schema, state):
    """Wrap execute_tool as a LangChain tool bound to the session state."""

    def _run(**kwargs):
        # Drop unset optional args so the tool functions' own defaults apply.
        args = {k: v for k, v in kwargs.items() if v is not None}
        try:
            result = str(execute_tool(name, args, state))
        except Exception as e:
            # Return errors to the LLM as text so it can recover/explain.
            result = str({"tool": name, "error": str(e)})
        if len(result) > MAX_TOOL_OUTPUT_CHARS:
            result = result[:MAX_TOOL_OUTPUT_CHARS] + "\n...[TRUNCATED]..."
        return result

    return StructuredTool.from_function(
        func=_run, name=name, description=description, args_schema=args_schema
    )


def build_tools(state):
    """Create the tool list. `state` (e.g. st.session_state) holds df/models
    across calls, exactly as before."""
    return [_make_tool(n, d, s, state) for n, d, s in TOOL_SPECS]
