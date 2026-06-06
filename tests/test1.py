from my_python_lib import CSVCreator, LabelEncoder, TargetEncoder, OneHotEncoder, MeanImputer, ModeImputer, \
    MedianImputer, UnknownImputer
from my_python_lib.data import DataPipeline, DataProcessor
from my_python_lib.utils import calculate_missing_values, is_multiple_mode, numeric_check
import pandas as pd

# DATA PROCESSING PART

def run():
    # 1) Creating and Loading Data
    creator = CSVCreator()
    data = creator.generate_document("synthetic_dataset.csv")
    print("1) ===== PURE DATASET =====")
    print(data.head(20))

    # 2) We saw that there are some empty data. Lets see how many for each column.
    print("\n2) ===== MISSING VALUES FOR EACH COLUMN =====")
    calculate_missing_values(data)

    # 3) In order to handle this problem, we will use our DataProcessor class
    processor = DataProcessor(data)
    processor.handle_missing_values(column="Stock",strategy=UnknownImputer())
    processor.handle_missing_values(column="Category",strategy=UnknownImputer())
    numeric_columns = ["Price","Rating","Discount"]
    for col in numeric_columns:
        processor.handle_missing_values(column=col,strategy=MeanImputer())
    print("\n3) ===== NEW FILLED DATASET =====")
    print(data.head(20))

    # 4) Lets look at the new missing values for each column
    print("\n4) ===== NEW MISSING VALUES FOR EACH COLUMN =====")
    calculate_missing_values(data)

    # 5) Once we did the imputing part, we still have categorical columns which need to be transform into numeric columns.
    categoric_columns = ["Category","Stock"]
    for col in categoric_columns:
        processor.transform_categorical(column=col,strategy=TargetEncoder(),target_column="Discount")

    print("\n5) ===== NEW FULLY NUMERICAL DATASET =====")
    print(data.head(20))

    # 6) Doing a check if we still have non-numeric columns
    print(f"\n6 ===== NUMERIC CHECK =====")
    numeric_check(data)

    # 7) We saw that all columns are numeric, the last thing we need to do is scaling all columns with min-max method in order to prepare the data for training
    processor.scale_features(data.columns)

    print("\n7) ===== NEW SCALED DATASET =====")
    print(data.head(20))






if __name__ == "__main__":
    run()