from abc import ABC, abstractmethod
import threading
import numpy as np
from functools import reduce
from my_python_lib.utils import dimension_control


class BaseAlgorithm(ABC):
    def __init__(self):
        self.model_data = {}

    @abstractmethod
    def fit(self):
        pass

    @abstractmethod
    def predict(self):
        pass

class RegressionStrategy(ABC):
    @abstractmethod
    def train(self):
        pass

class LeastSquaresStrategy(RegressionStrategy):
    def train(self,X,y):
        XTX = np.dot(X.T,X)
        XTy = np.dot(X.T,y)
        weights = np.linalg.solve(XTX,XTy)
        return weights

class GradientDescentStrategy(RegressionStrategy):
    def __init__(self,learning_rate=0.01,iterations=1000):
        self.lr = learning_rate
        self.iters = iterations

    def train(self,X,y):
        m , n = X.shape
        weights = np.zeros(n)

        for _ in range(self.iters):
            prediction = np.dot(X,weights)
            errors = prediction - y

            gradient = (1 / m) * np.dot(X.T,errors)

            weights -= self.lr * gradient

        return weights

class DistanceMetric(ABC):
    @abstractmethod
    def calculate(self,v1,v2):
        pass

class EuclideanDistance(DistanceMetric):
    def calculate(self,v1,v2):
        def recursive_sum_sq(a, b, idx):
            if idx == len(a):
                return 0
            return (a[idx] - b[idx]) ** 2 + recursive_sum_sq(a, b, idx + 1)

        return np.sqrt(recursive_sum_sq(v1, v2, 0))

class ManhattanDistance(DistanceMetric):
    def calculate(self,v1,v2):
        return np.sum(np.abs(v1-v2))

class LinearRegression(BaseAlgorithm):
    def __init__(self,strategy : RegressionStrategy = LeastSquaresStrategy()):
        super().__init__()
        self.strategy = strategy
        self.weights = None

    def fit(self,X,y):
        if dimension_control(X,y):
            X_b = np.c_[np.ones((X.shape[0], 1)), X]
            self.weights = self.strategy.train(X_b, y)


    def predict(self,X):
        X_b = np.c_[np.ones((X.shape[0], 1)), X]
        return np.dot(X_b,self.weights)

class KNNClassifier(BaseAlgorithm):
    def __init__(self,k=3, metric : DistanceMetric = EuclideanDistance()):
        super().__init__()
        self.k = k
        self.metric = metric
        self.X_train = None
        self.y_train = None

    def fit(self,X,y):
        self.X_train = X
        self.y_train = y

    def _predict_single(self,x_test,results,index):
        distances = [self.metric.calculate(x_test, x_train) for x_train in self.X_train]
        k_indices = np.argsort(distances)[:self.k]
        k_nearest_labels = self.y_train[k_indices]

        counts = np.bincount(k_nearest_labels.astype(int))
        results[index] = np.argmax(counts)

    def predict(self,X):
        threads = []
        predictions = np.zeros(X.shape[0])

        for i,x_test in enumerate(X):
            t = threading.Thread(target=self._predict_single,args=(x_test,predictions,i))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        return predictions

def evaluate_model(y_true,y_pred):
    errors = (y_true - y_pred) ** 2
    total_error = reduce(lambda x, y: x + y, errors)
    return total_error / len(y_true)










