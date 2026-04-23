# coding=utf-8
import numpy as np
import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.preprocessing import MinMaxScaler


def ROC_AUC(target1, groundtruth):
    """
    
    :param target2d: the 2D anomaly component  
    :param groundtruth: the groundtruth
    :return: auc: the AUC value
    """
    rows, cols = groundtruth.shape
    label = groundtruth.reshape(rows * cols)
    target1 = target1.reshape(rows * cols)
    # minmax = MinMaxScaler()
    # result = minmax.fit_transform(target.reshape(-1, 1))
    fpr1, tpr1, thresholds = metrics.roc_curve(label, target1)
    auc1 = metrics.auc(fpr1, tpr1)
    # precision1, recall1, thresholds = metrics.precision_recall_curve(label, target1)
    ap1 = metrics.average_precision_score(label, target1)
    return auc1, ap1
