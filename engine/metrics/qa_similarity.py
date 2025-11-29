# engine/metrics/qa_similarity.py

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, List
import json
import os

import numpy as np
import pandas as pd
import requests
import boto3

from ..base_metric import BaseMetric, MetricResult

# -------------------------------------------------
# Globals / provider + model config
# -------------------------------------------------

# "azure" or "bedrock"
_EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "azure").lower()

# Common logical model name (for metadata)
_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL_NAME", "external-embedding-model")

# Azure-specific
_AZURE_API_URL: str = os.getenv("EMBEDDING_API_URL", "")  # full HTTPS URL for embeddings endpoint
_AZURE_API_KEY: str = os.getenv("EMBEDDING_API_KEY", "")

# Bedrock-specific
_BEDROCK_MODEL_ID: str = os.getenv("BEDROCK_MODEL_ID", "")  # e.g. "amazon.titan-embed-text-v2:0"
_BEDROCK_REGION: str = os.getenv("BEDROCK_REGION", "us-east-1")

# Cached embedding dimension (determined lazily)
_EMB_DIM: Optional[int] = None


# -------------------------------------------------
# Provider-specific embedding helpers
# -------------------------------------------------


def _embed_azure(texts: List[str]) -> np.ndarray:
    """
    Call Azure OpenAI embedding endpoint.

    Assumes:
      - _AZURE_API_URL points directly to the embeddings endpoint
      - _AZURE_API_KEY is a valid API key
      - Response shape: { "data": [ { "embedding": [...] }, ... ] }
    """
    if not _AZURE_API_URL:
        raise RuntimeError("AZURE EMBEDDING_API_URL is not set.")
    if not _AZURE_API_KEY:
        raise RuntimeError("AZURE EMBEDDING_API_KEY is not set.")

    payload = {
        "input": texts,
        # model / deployment is usually encoded in the URL for Azure;
        # if needed you can also send "model": _MODEL_NAME
    }

    headers = {
        "api-key": _AZURE_API_KEY,
        "Content-Type": "application/json",
    }

    resp = requests.post(
        _AZURE_API_URL,
        json=payload,
        headers=headers,
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()

    # Azure embeddings: data -> list of { embedding: [...] }
    data_items = data.get("data")
    if not isinstance(data_items, list):
        raise RuntimeError("Azure embedding response missing or invalid 'data' field.")

    embeddings = [item["embedding"] for item in data_items]
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim != 2:
        raise RuntimeError(
            f"Expected embeddings with shape [n, d] from Azure, got {arr.shape}."
        )
    return arr


def _embed_bedrock(texts: List[str]) -> np.ndarray:
    """
    Call AWS Bedrock text embedding model.

    Assumes:
      - BEDROCK_MODEL_ID is set, e.g. "amazon.titan-embed-text-v2:0"
      - AWS credentials + region are configured (env vars or IAM role)
      - Response shape contains a top-level "embeddings" list-of-lists.
        (You may need to tweak parsing depending on the exact model.)
    """
    if not _BEDROCK_MODEL_ID:
        raise RuntimeError("BEDROCK_MODEL_ID is not set.")

    client = boto3.client("bedrock-runtime", region_name=_BEDROCK_REGION)

    # Typical Bedrock embedding request: wrap inputs in JSON payload
    body = json.dumps({"inputText": texts})

    resp = client.invoke_model(
        modelId=_BEDROCK_MODEL_ID,
        body=body,
        contentType="application/json",
        accept="application/json",
    )

    resp_body = json.loads(resp["body"].read().decode("utf-8"))

    # Adjust this according to your actual model's response schema.
    # Example expected:
    #   { "embeddings": [ [...], [...], ... ] }
    embeddings = resp_body.get("embeddings")
    if embeddings is None:
        raise RuntimeError("Bedrock embedding response missing 'embeddings' field.")

    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim != 2:
        raise RuntimeError(
            f"Expected embeddings with shape [n, d] from Bedrock, got {arr.shape}."
        )
    return arr


def _embed_via_api(texts: List[str]) -> np.ndarray:
    """
    Dispatch to the correct provider (Azure or Bedrock) based on EMBEDDING_PROVIDER.
    """
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    if _EMBEDDING_PROVIDER == "azure":
        return _embed_azure(texts)
    elif _EMBEDDING_PROVIDER == "bedrock":
        return _embed_bedrock(texts)
    else:
        raise RuntimeError(
            f"Unsupported EMBEDDING_PROVIDER '{_EMBEDDING_PROVIDER}'. "
            "Expected 'azure' or 'bedrock'."
        )


def _get_embedding_dim() -> int:
    """
    Lazily determine embedding dimension by calling the API once
    with a probe string.
    """
    global _EMB_DIM

    if _EMB_DIM is not None:
        return _EMB_DIM

    probe_vecs = _embed_via_api(["probe"])
    if probe_vecs.size == 0 or probe_vecs.ndim != 2:
        raise RuntimeError(
            f"Embedding API returned invalid probe embedding with shape {probe_vecs.shape}."
        )

    _EMB_DIM = int(probe_vecs.shape[1])
    return _EMB_DIM


# -------------------------
# Text + embedding helpers
# -------------------------


def normalize_text(series: pd.Series) -> pd.Series:
    """
    Safely normalize a text Series:
    - fill NaN to avoid literal 'nan'
    - cast to str
    - strip leading/trailing whitespace
    - collapse internal whitespace/newlines to a single space
    """
    series = series.fillna("").astype(str)
    series = series.str.strip()
    series = series.str.replace(r"\s+", " ", regex=True)
    return series


def _l2_normalize(arr: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalization with epsilon guard."""
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.clip(norms, eps, None)
    return arr / norms


def embed_batch(texts: List[str], batch_size: int = 64) -> np.ndarray:
    """
    Encode texts into L2-normalized embeddings via external API; returns shape [n, d].
    """
    if not texts:
        emb_dim = _get_embedding_dim()
        return np.empty((0, emb_dim), dtype=np.float32)

    vecs: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        emb = _embed_via_api(batch)
        emb = _l2_normalize(emb)
        vecs.append(emb.astype(np.float32, copy=False))

    if not vecs:
        emb_dim = _get_embedding_dim()
        return np.empty((0, emb_dim), dtype=np.float32)

    return np.vstack(vecs)


def qa_similarity_for_frame(
    df: pd.DataFrame,
    q_col: str,
    a_col: str,
    batch_size: int = 64,
) -> pd.Series:
    """
    Compute cosine similarity between question and answer embeddings
    for each row in df.

    Returns:
        pd.Series of floats (index aligned with df.index), NaN where
        either question or answer is missing/empty.
    """
    # Normalize text columns (NaN-safe)
    qs = normalize_text(df[q_col])
    ans = normalize_text(df[a_col])

    # Valid when both sides are non-empty after stripping
    valid_mask = (qs.str.len() > 0) & (ans.str.len() > 0)
    tmp = df.loc[valid_mask, [q_col, a_col]]
    out = pd.Series(np.nan, index=df.index, dtype=float)

    if tmp.empty:
        return out

    q_emb = embed_batch(tmp[q_col].tolist(), batch_size=batch_size)
    a_emb = embed_batch(tmp[a_col].tolist(), batch_size=batch_size)

    if q_emb.shape != a_emb.shape:
        # Safety guard: if something weird happens, leave NaNs
        return out

    # Cosine similarity of L2-normalized vectors = dot product
    sims = np.sum(q_emb * a_emb, axis=1).astype(float)
    out.loc[tmp.index] = sims
    return out


# ----------------------
# Metric implementation
# ----------------------


class QASimilarityMetric(BaseMetric):
    """
    Q–A Embedding Similarity Metric

    For each row, computes the cosine similarity between embeddings of:
      - question text
      - bot reply text

    Aggregates into:
      - qa_similarity_avg          (main KPI, returned as `value`)
      - qa_similarity_std          (metadata)
      - qa_similarity_sample_size  (metadata)
    """

    metric_name: str = "qa_similarity_avg"
    description: str = (
        "Average embedding cosine similarity between question and bot reply, "
        f"using external embedding provider '{_EMBEDDING_PROVIDER}' "
        f"and model '{_MODEL_NAME}'."
    )

    # We resolve columns case-insensitively, so we don't use BaseMetric.validate_input.
    required_columns: list[str] = []

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        """
        Optional config keys:
          - q_col: logical question column name (default: 'question')
          - a_col: logical answer column name (default: 'bot_reply')
          - batch_size: embedding batch size (default: 64)
        """
        super().__init__(config=config)

        self._q_col_logical = str(self.config.get("q_col", "question")).lower()
        self._a_col_logical = str(self.config.get("a_col", "bot_reply")).lower()
        self._batch_size = int(self.config.get("batch_size", 64))

    @staticmethod
    def _resolve_column_case_insensitive(
        df: pd.DataFrame,
        logical_name: str,
    ) -> Optional[str]:
        """
        Return the actual DataFrame column name that matches `logical_name`
        in a case-insensitive way, or None if not found.
        """
        cols_lower: Dict[str, str] = {c.lower(): c for c in df.columns}
        return cols_lower.get(logical_name)

    def calculate(self, df: pd.DataFrame) -> MetricResult:
        """
        Single-dataset version of the Q–A embedding similarity metric.
        """
        q_col_actual = self._resolve_column_case_insensitive(df, self._q_col_logical)
        a_col_actual = self._resolve_column_case_insensitive(df, self._a_col_logical)

        missing = []
        if q_col_actual is None:
            missing.append(self._q_col_logical)
        if a_col_actual is None:
            missing.append(self._a_col_logical)

        if missing:
            # Graceful failure: NaN + explanation
            return MetricResult(
                name=self.name(),
                value=float("nan"),
                metadata={
                    "reason": "missing_required_columns",
                    "missing_columns": missing,
                    "available_columns": list(df.columns),
                },
            )

        # Work on a copy; normalize column names to lowercase for internal use
        tmp = df.copy()
        tmp = tmp.rename(columns={c: c.lower() for c in tmp.columns})

        q_col_canonical = self._q_col_logical
        a_col_canonical = self._a_col_logical

        # Per-row similarity
        tmp["qa_sim"] = qa_similarity_for_frame(
            tmp,
            q_col=q_col_canonical,
            a_col=a_col_canonical,
            batch_size=self._batch_size,
        )

        sims = tmp["qa_sim"].dropna()
        n = int(sims.shape[0])

        if n == 0:
            mean_sim = float("nan")
            std_sim = float("nan")
        elif n == 1:
            mean_sim = float(sims.iloc[0])
            std_sim = float("nan")
        else:
            mean_sim = float(sims.mean())
            std_sim = float(sims.std(ddof=1))

        emb_dim = _get_embedding_dim()

        return MetricResult(
            name=self.name(),
            value=mean_sim,
            metadata={
                "qa_similarity_std": std_sim,
                "qa_similarity_sample_size": n,
                "question_column": q_col_actual,
                "answer_column": a_col_actual,
                "model_name": _MODEL_NAME,
                "embedding_dim": emb_dim,
                "batch_size": self._batch_size,
                "provider": _EMBEDDING_PROVIDER,
            },
        )
