import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import List
from my_python_lib.utils import is_categorical, NotCategoricalError, is_multiple_mode, ColumnNotFoundError

class DataLoader(ABC):
    @abstractmethod
    def load(self,source : str) -> pd.DataFrame:
        pass

class CSVLoader(DataLoader):
    def load(self,source : str) -> pd.DataFrame:
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        return pd.read_csv(source)

class JSONLoader(DataLoader):
    def load(self,source : str) -> pd.DataFrame:
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        return pd.read_json(source)

class DataCreator(ABC):
    @abstractmethod
    def create_document(self) -> DataLoader:
        pass

    def generate_document(self, source : str):
        document = self.create_document()
        data = document.load(source)
        return data

class CSVCreator(DataCreator):
    def create_document(self) -> DataLoader:
        return CSVLoader()

class JSONCreator(DataCreator):
    def create_document(self) -> DataLoader:
        return JSONLoader()


class ImputeStrategy(ABC):
    @abstractmethod
    def fill_nulls(self,column : pd.Series) -> pd.Series:
        pass

class MeanImputer(ImputeStrategy):
    def fill_nulls(self,column : pd.Series) -> pd.Series:
        return column.fillna(column.mean())

class MedianImputer(ImputeStrategy):
    def fill_nulls(self, column : pd.Series) -> pd.Series:
        return column.fillna(column.median())

class ModeImputer(ImputeStrategy):
    def fill_nulls(self, column : pd.Series) -> pd.Series:
        if is_multiple_mode(column):
            return column.fillna(column.mode().mean())
        return column.fillna(column.mode())

class UnknownImputer(ImputeStrategy):
    def fill_nulls(self, column : pd.Series) -> pd.Series:
        if not is_categorical(column):
            raise NotCategoricalError(column)
        return column.astype(str).fillna("Unknown")


class EncodingStrategy(ABC):
    @abstractmethod
    def encode(self,df : pd.DataFrame, column : str, target : pd.Series = None) -> pd.DataFrame:
        pass

class LabelEncoder(EncodingStrategy):
    def encode(self,df : pd.DataFrame, column : str, target : pd.Series = None) -> pd.DataFrame:
        df_copy = df.copy()
        df_copy[column] = df_copy[column].astype('category').cat.codes
        return df_copy

class OneHotEncoder(EncodingStrategy):
    def encode(self,df : pd.DataFrame, column : str, target : pd.Series = None) -> pd.DataFrame:
        columns = [column]
        return pd.get_dummies(df,columns=columns,dtype=int)


class TargetEncoder(EncodingStrategy):
    def encode(self,df : pd.DataFrame, column : str, target : pd.Series = None) -> pd.DataFrame:
        if target is None:
            raise ValueError("You need a target column if you want to apply Target Encoder")

        df_copy = df.copy()
        temp_target_name = '__target_tmp__'
        df_copy[temp_target_name] = target
        category_means = df_copy.groupby(column)[temp_target_name].mean()
        df_copy[column] = df_copy[column].map(category_means)
        df_copy = df_copy.drop(columns=[temp_target_name])
        return df_copy


class DataProcessor:
    def __init__(self,data : pd.DataFrame):
        self._data = data

    @property
    def data(self) -> pd.DataFrame:
        return self._data

    def handle_missing_values(self,column : str,strategy : ImputeStrategy):
        self._data[column] = strategy.fill_nulls(self._data[column])

    def scale_features(self,columns : List[str]):
        for column in columns:
            min_value = self._data[column].min()
            max_value = self._data[column].max()
            self._data[column] = (self._data[column] - min_value) / (max_value - min_value)

    def transform_categorical(self,column : str, strategy : EncodingStrategy, target_column : str = None):
        target_series = self._data[target_column] if target_column is not None else None
        new_df = strategy.encode(self._data,column,target_series)

        self._data._update_inplace(new_df)
        return self

    def split_features_target(self,target_column : str):
        X = self._data.drop(columns=[target_column]).values
        y = self._data[target_column].values
        return X,y

class DataPipeline:
    def __init__(self,file_path : str):
        if file_path.endswith(".csv"):
            creator = CSVCreator()

        elif file_path.endswith(".json"):
            creator = JSONCreator()

        else:
            raise ValueError(f"Invalid file type : {file_path}")

        raw_data = creator.generate_document(file_path)
        self.processor = DataProcessor(raw_data)

    def run_default_preprocessing(self, target: str, categorical_columns: List[str] = None,encoding_type: str = 'label', imputer : ImputeStrategy = MeanImputer()):
        if categorical_columns is None:
            categorical_columns = []

        for col in categorical_columns:

            if col in self.processor.data.columns:

                if encoding_type == 'label':
                    self.processor.transform_categorical(col, LabelEncoder())

                elif encoding_type == 'onehot':
                    self.processor.transform_categorical(col, OneHotEncoder())
                    
                elif encoding_type == 'target':
                    self.processor.transform_categorical(col, TargetEncoder(), target_column=target)

            else:
                raise ColumnNotFoundError(col)


        numeric_cols = self.processor.data.select_dtypes(include=[np.number]).columns
        numeric_features = [col for col in numeric_cols if col != target]

        for col in numeric_features:
            self.processor.handle_missing_values(col, imputer)

        self.processor.scale_features(numeric_features)

        return self.processor.split_features_target(target)


