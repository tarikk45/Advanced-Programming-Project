"""
my_python_lib: A custom Machine Learning and Data Preprocessing library.
"""

from .core import (
    LinearRegression,
    LeastSquaresStrategy,
    GradientDescentStrategy,
    KNNClassifier,
    EuclideanDistance,
    ManhattanDistance,
    evaluate_model,
)

from .data import (
    DataPipeline,
    DataProcessor,
    CSVCreator,
    JSONCreator,
    MeanImputer,
    MedianImputer,
    ModeImputer,
    UnknownImputer,
    LabelEncoder,
    OneHotEncoder,
    TargetEncoder,
)

from .utils import (
    calculate_missing_values,
    predict_stats,
    predict_success_summary,
    calculate_accuracy,
    shuffle_data,
    series_to_ndarray,
    list_to_ndarray,
    dimension_control,
    data_summary,
    log_operation,
    apply_pipeline,
    is_categorical,
    NotCategoricalError,
    is_multiple_mode,
    ColumnNotFoundError,
    numeric_check
)

__all__ = [
    # Core Algorithms & Metrics
    "LinearRegression",
    "LeastSquaresStrategy",
    "GradientDescentStrategy",
    "KNNClassifier",
    "EuclideanDistance",
    "ManhattanDistance",
    "evaluate_model",

    # Data Pipeline & Processing
    "DataPipeline",
    "DataProcessor",
    "CSVCreator",
    "JSONCreator",
    "MeanImputer",
    "MedianImputer",
    "ModeImputer",
    "UnknownImputer",
    "LabelEncoder",
    "OneHotEncoder",
    "TargetEncoder",

    # Utilities
    "calculate_missing_values",
    "predict_stats",
    "predict_success_summary",
    "calculate_accuracy",
    "shuffle_data",
    "is_categorical",
    "NotCategoricalError",
    "is_multiple_mode",
    "ColumnNotFoundError",
    "numeric_check"
]
