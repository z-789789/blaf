import numpy as np

def R2score(y_predict, y_true):
    '''
    Calculate a single snapshot
    '''
    y_true_average = np.average(y_true)
    b = np.sum(np.power(y_true-y_true_average,2))
    a = np.sum(np.power(y_true-y_predict,2))
    return 1-a/b

def MAE(y_predict,y_true):
    m = y_true.shape[0]# the number of points in one snapshot
    return np.sum(np.abs(y_true-y_predict))/m

def MRE(y_predict, y_true):
    m = y_true.shape[0]
    return np.sum(np.abs((y_true-y_predict)/y_true))/m * 100

def MAPE(y_predict, y_true):
    # same as MRE
    m = y_true.shape[0]
    return np.sum(np.abs((y_predict-y_true)/y_true))/m * 100

def MSE(y_predict, y_true):
    m = y_true.shape[0]
    return 1/m * np.sum(np.power(y_true-y_predict,2))

def RMSE(y_predict, y_true):
    return np.sqrt(MSE(y_predict, y_true))

def L2_relative_error(y_predict, y_true):
    # single snapshot
    numerator = np.linalg.norm(y_predict.flatten()-y_true.flatten(), ord=2)
    denominator = np.linalg.norm(y_true.flatten(), ord=2)
    return (numerator/denominator)

