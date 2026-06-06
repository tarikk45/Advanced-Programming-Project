from my_python_lib import MeanImputer, LeastSquaresStrategy, evaluate_model, GradientDescentStrategy, predict_stats, \
    predict_success_summary
from my_python_lib.data import DataPipeline
from my_python_lib.core import LinearRegression

# APPLYING ML ALGORITHMS PART

def run():
    # 1) Instead of using everything one by one that we did in test1, we will apply DataPipeline class that handles every feature in DataProcessor
    pipeline = DataPipeline("Student_Performance.csv")
    X, y = pipeline.run_default_preprocessing(target="Performance Index",categorical_columns=["Extracurricular Activities"],encoding_type="target",imputer=MeanImputer())
    print("1-A) ===== FEATURE MATRIX =====")
    print(X[:20])
    print("\n1-B) ===== TARGET MATRIX =====")
    print(y[:20])

    # 2) Because of our dataset is suitable for Linear Regression, lets try it with regression.
    model = LinearRegression(strategy=GradientDescentStrategy(learning_rate=0.06,iterations=1938))
    model.fit(X,y)
    predictions = model.predict(X)
    print("\n2) ===== GRADIENT DESCENT RESULTS =====")
    print(f"--> Calculated Weights : {model.weights}")
    print(f"--> First 20 Predictions : {predictions[:20]}")
    print(f"--> First 20 Real Values : {y[:20]}")
    print(f"--> Error with Mean Squared Error : {evaluate_model(y,predictions)}")

    # 3) Trying with Least Squares Strategy
    model2 = LinearRegression(strategy=LeastSquaresStrategy())
    model2.fit(X,y)
    predictions2 = model2.predict(X)
    print("\n3) ===== LEAST SQUARES RESULTS =====")
    print(f"--> Calculated Weights : {model2.weights}")
    print(f"--> First 20 Predictions : {predictions2[:20]}")
    print(f"--> First 20 Real Values : {y[:20]}")
    print(f"--> Error with Mean Squared Error : {evaluate_model(y, predictions2)}")

    # 4) Observing Prediction Statistics
    print("\n4)A ===== PREDICTION STATS FOR GRADIENT DESCENT STRATEGY =====")
    predict_stats(predictions)
    print("\n4)B ===== PREDICTION STATS FOR LEAST SQUARES STRATEGY =====")
    predict_stats(predictions2)

    # 5) Observing successful predictions and failed predictions with a threshold value
    print("\n5)A ==== PREDICTION SUCCESS STATS FOR GRADIENT DESCENT STRATEGY =====")
    predict_success_summary(y,predictions,threshold_error=5)
    print("\n5)B ==== PREDICTION SUCCESS STATS FOR LEAST SQUARES STRATEGY =====")
    predict_success_summary(y, predictions2, threshold_error=5)



if __name__ == "__main__":
    run()