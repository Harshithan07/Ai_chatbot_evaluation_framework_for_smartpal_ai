# engine/metrics/repeat_query_rate.py

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional
import json
import os

import numpy as np
import pandas as pd
import requests
import boto3

from ..base_metric import BaseMetric, MetricResult

# -----------------------------
# Provider + model configuration
# -----------------------------

# "azure" or "bedrock"
_EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "azure").lower()

# Logical model name (for metadata)
_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL_NAME", "external-embedding-model")

# Azure-specific
_AZURE_API_URL: str = os.getenv("EMBEDDING_API_URL", "")  # full HTTPS URL
_AZURE_API_KEY: str = os.getenv("EMBEDDING_API_KEY", "")

# Bedrock-specific
_BEDROCK_MODEL_ID: str = os.getenv("BEDROCK_MODEL_ID", "")  # e.g. "amazon.titan-embed-text-v2:0"
_BEDROCK_REGION: str = os.getenv("BEDROCK_REGION", "us-east-1")

# Cached embedding dimension (determined lazily via probe call)
_EMB_DIM: Optional[int] = None


# -----------------------------
# Provider-specific helpers
# -----------------------------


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
        # model / deployment typically encoded in URL; add "model": _MODEL_NAME if needed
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
      - AWS credentials + region are configured
      - Response shape contains a top-level "embeddings" list-of-lists
        (adjust parsing for your actual model).
    """
    if not _BEDROCK_MODEL_ID:
        raise RuntimeError("BEDROCK_MODEL_ID is not set.")

    # Lazy import so Azure-only deployments don't require boto3 installed.
    import boto3  # type: ignore

    client = boto3.client("bedrock-runtime", region_name=_BEDROCK_REGION)

    body = json.dumps({"inputText": texts})

    resp = client.invoke_model(
        modelId=_BEDROCK_MODEL_ID,
        body=body,
        contentType="application/json",
        accept="application/json",
    )

    resp_body = json.loads(resp["body"].read().decode("utf-8"))

    # Expected: { "embeddings": [ [...], [...], ... ] }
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


# -----------------------------
# Text + embedding utilities
# -----------------------------


def norm_series(s: pd.Series) -> pd.Series:
    """Normalize text: NaN-safe and trimmed."""
    return s.fillna("").astype(str).str.strip()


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


# -------------------------
# Metric implementation
# -------------------------


class RepeatQueryRateMetric(BaseMetric):
    """
    Semantic Repeat Query Rate (%), per user.

    For each user:
      - embed all questions
      - compute cosine similarity matrix
      - count question pairs with similarity > threshold

    Metric:
        repeat_query_rate_pct = (total_repeated_pairs / total_pairs) * 100
    """

    metric_name: str = "repeat_query_rate_pct"
    description: str = (
        "Semantic repeat query rate per user, based on similarity between "
        f"question embeddings using external provider '{_EMBEDDING_PROVIDER}' "
        f"and model '{_MODEL_NAME}'."
    )

    required_columns: list[str] = []  # we resolve via case-insensitive lookup

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        """
        Optional config keys:
          - user_col: logical user column name (default: 'user_id')
          - question_col: logical question column name (default: 'question')
          - threshold: cosine similarity threshold for 'repeat' (default: 0.90)
          - batch_size: embedding batch size (default: 64)
        """
        super().__init__(config=config)

        self._user_col_logical = str(self.config.get("user_col", "user_id")).lower()
        self._question_col_logical = str(
            self.config.get("question_col", "question")
        ).lower()
        self._threshold = float(self.config.get("threshold", 0.90))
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
        Mirrors the logic of `compute_repeat_query_rate`:

        - Case-insensitive column resolution for user + question.
        - Normalizes question text.
        - For each user:
            * embeds their questions
            * computes pairwise cosine similarities
            * counts pairs > threshold
        - Aggregates across all users into a single percentage.
        """
        user_col_actual = self._resolve_column_case_insensitive(
            df, self._user_col_logical
        )
        question_col_actual = self._resolve_column_case_insensitive(
            df, self._question_col_logical
        )

        missing = []
        if user_col_actual is None:
            missing.append(self._user_col_logical)
        if question_col_actual is None:
            missing.append(self._question_col_logical)

        if missing:
            return MetricResult(
                name=self.name(),
                value=float("nan"),
                metadata={
                    "reason": "missing_required_columns",
                    "missing_columns": missing,
                    "available_columns": list(df.columns),
                },
            )

        tmp = df.copy()

        repeats = 0
        total_pairs = 0

        # Group by user, compute semantic similarity over their questions
        for _, g in tmp.groupby(user_col_actual):
            qs = norm_series(g[question_col_actual]).tolist()
            if len(qs) < 2:
                continue

            emb = embed_batch(qs, batch_size=self._batch_size)
            n = emb.shape[0]
            if n < 2:
                continue

            # Cosine similarity of normalized embeddings = dot product
            sims = emb @ emb.T

            # Use upper triangle (i < j) to avoid double counting / self pairs
            tri_i, tri_j = np.triu_indices(n, k=1)
            pair_vals = sims[tri_i, tri_j]

            total_pairs += int(pair_vals.size)
            repeats += int((pair_vals > self._threshold).sum())

        if total_pairs == 0:
            value = float("nan")
        else:
            value = float(repeats / total_pairs * 100.0)

        emb_dim = _get_embedding_dim()

        return MetricResult(
            name=self.name(),
            value=value,
            metadata={
                "total_pairs": int(total_pairs),
                "num_repeat_pairs": int(repeats),
                "threshold": self._threshold,
                "user_column": user_col_actual,
                "question_column": question_col_actual,
                "model_name": _MODEL_NAME,
                "embedding_dim": emb_dim,
                "batch_size": self._batch_size,
                "provider": _EMBEDDING_PROVIDER,
            },
        )
