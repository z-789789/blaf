import torch

def R2score(y_pred, y_true):
    y_true_average = torch.mean(y_true)
    b = torch.sum((y_true-y_true_average)**2)
    a = torch.sum(((y_true-y_pred)**2))
    return 1-a/b

def R2score_mask(y_pred, y_true, mask):
    y_pred = y_pred[mask==1]
    y_true = y_true[mask==1]
    y_true_average = torch.mean(y_true)
    b = torch.sum((y_true-y_true_average)**2)
    a = torch.sum(((y_true-y_pred)**2))
    return 1-a/b

def MAE(y_pred, y_true):
    m = y_true.shape[0]
    return torch.sum(torch.abs(y_true-y_pred))/m

def MRE(y_predict, y_true):
    m = y_true.shape[0]
    return torch.sum(torch.abs((y_true-y_predict)/y_true))/m * 100

def MAPE(y_predict, y_true):
    # same as MRE, return percentage
    m = y_true.shape[0]
    return torch.sum(torch.abs((y_predict-y_true)/y_true))/m * 100

def MSE(y_predict, y_true):
    m = y_true.shape[0]
    return 1/m * torch.sum((y_true-y_predict)**2)

def RMSE(y_predict, y_true):
    return torch.sqrt(MSE(y_predict, y_true))

def L2_relative_error(y_predict, y_true):
    # single snapshot
    numerator = torch.norm(y_predict.reshape(-1)-y_true.reshape(-1), p=2)
    denominator = torch.norm(y_true.reshape(-1), p=2)
    return (numerator/denominator)