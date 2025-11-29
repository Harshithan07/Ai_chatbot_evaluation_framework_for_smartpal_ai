# engine/metrics/__init__.py

"""
Concrete metric implementations.

Each class inherits from BaseMetric and can be registered
with SmartMetricsEngine.
"""

from .active_user_ratio import ActiveUserRatioMetric
from .response_length import ResponseLengthMetric
from .qa_similarity import QASimilarityMetric
from .error_rate import ErrorRateMetric
from .fallback_rate import FallbackRateMetric
from .repeat_query_rate import RepeatQueryRateMetric
from .session_length import SessionLengthMetric

# Optional: a small registry local to this subpackage
METRIC_REGISTRY = {
    cls.name(): cls
    for cls in [
        ActiveUserRatioMetric,
        ResponseLengthMetric,
        QASimilarityMetric,
        ErrorRateMetric,
        FallbackRateMetric,
        RepeatQueryRateMetric,
        SessionLengthMetric,
    ]
}

__all__ = [
    "ActiveUserRatioMetric",
    "ResponseLengthMetric",
    "QASimilarityMetric",
    "ErrorRateMetric",
    "FallbackRateMetric",
    "RepeatQueryRateMetric",
    "SessionLengthMetric",
    "METRIC_REGISTRY",
]
