from functools import wraps, reduce
import pandas as pd
import numpy as np
import time
from typing import Callable, Any

def calculate_missing_values(df : pd.DataFrame):
    print(" MISSING VALUE CALCULATION")
    for col in df.columns:
        missing_num = df[col].isnull().sum()
        if missing_num > 0:
            print(f"  --> {col} : {missing_num} missing values")

        else:
            print(f"  --> {col} : Clean (No missing values)")

def predict_stats(y_predict : np.ndarray):
    print(f" == [PREDICT DISTRIBUTION STATISTICS] ==")
    print(f" Min Prediction : {np.min(y_predict):.2f}")
    print(f" Max Prediction : {np.max(y_predict):.2f}")
    print(f" Average Prediction : {np.mean(y_predict):.2f}")
    print(f" Standart Deviation of the Predictions: {np.std(y_predict):.2f}")

def predict_success_summary(y_real : np.ndarray, y_predict : np.ndarray, threshold_error : float):
    if threshold_error < 0 or threshold_error > 100:
        raise ValueError("Threshold Value must be between 0 and 100")
    error_percentages = (np.abs(y_real - y_predict) / y_real) * 100
    success_predict_num = np.sum(error_percentages < threshold_error)
    failed_predict_num = np.sum(error_percentages > threshold_error)
    print(f"Number of Successful Predictions: {success_predict_num}")
    print(f"Number of Failed Predictions: {failed_predict_num}")


def series_to_ndarray(series : pd.Series) -> np.ndarray:
    clean_list = list(map(lambda x : float(x), series))
    return np.array(clean_list)

def list_to_ndarray(list : list) -> np.ndarray:
    return np.array(list)

def dimension_control(X : np.ndarray, y : np.ndarray):
    if len(X) != len(y):
        print(f"Error : X row number ({len(X)}) and y row number ({len(y)}) are not equal")
        return False

    return True

def data_summary(X : np.ndarray):
    row, column = X.shape
    print(f"Total Rows : {row}")
    print(f"Number of Parameters : {column}")

def shuffle_data(X : np.ndarray, y : np.ndarray):
    random_orders = np.random.permutation(len(X))
    return X[random_orders], y[random_orders]

def log_operation(func : Callable) -> Callable:
    @wraps(func)
    def wrapper(*args, **kwargs):
        print(f"[LOG] {func.__name__} process started")
        start_time = time.time()

        try:
            result = func(*args, **kwargs)
            end_time = time.time()
            print(f"[LOG] {func.__name__} ended successfully")
            print(f"Time Taken : {end_time - start_time:.4f}s")
            return result

        except Exception as e:
            print(f"[LOG] {func.__name__} failed : {e}")
            raise e

    return wrapper

def apply_pipeline(data : np.ndarray, transformations : list[Callable]) -> np.ndarray:
    return reduce(lambda d, func : func(d), transformations, data)

def calculate_accuracy(real, prediction):
    accuracy = np.mean(real == prediction)
    print(f"Accuracy rate : %{accuracy * 100:.2f}")

def is_categorical(column : pd.Series) -> bool:
    if column.dtype in ["object", "category"] or pd.api.types.is_string_dtype(column):
        return True
    else:
        return False


class NotCategoricalError(Exception):
    def __init__(self, column : str):
        self.column = column
        super().__init__(f"Column '{column}' is not categorical")

def is_multiple_mode(column : pd.Series) -> bool:
    if column.mode().shape[0] > 1:
        return True
    return False

class ColumnNotFoundError(Exception):
    def __init__(self, column : str):
        self.column = column
        super().__init__(f"Column '{column}' is not found in the data")

def numeric_check(data : pd.DataFrame):
    index = 0
    for col in data.columns:
        if pd.api.types.is_numeric_dtype(data[col]):
            print(f"--> {col} : Numeric Column")
        else:
            print(f"--> {col} : Not Numeric Column")
            index += 1

    print(f"The Number of Non-Numeric Columns : {index}")


