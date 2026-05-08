"""
 @Author: zhangyq
 @FileName: graph_handle.py
 @DateTime: 2024/10/12 16:15
 @SoftWare: PyCharm
"""

import numpy as np
import networkx as nx
import scipy.sparse as sp
from scipy.sparse import linalg


def normalize_adj_mx(adj_mx, adj_type, return_type="dense"):
    if adj_type == "normlap":
        adj = [calculate_normalized_laplacian(adj_mx)]
    else:
        return []

    if return_type == "dense":
        adj = [a.astype(np.float32).todense() for a in adj]
    elif return_type == "coo":
        adj = [a.astype(np.float32) for a in adj]

    return adj


def calculate_normalized_laplacian(adj):
    """
    Calculate the normalized laplacian matrix L=I-D^(-1/2)AD^(-1/2)
    :param adj: adjacency matrix
    :return: normalized laplacian matrix
    """
    adj_mx = sp.coo_matrix(adj)
    d = np.array(adj_mx.sum(1))
    d_inv_sqrt = np.power(d, -0.5).flatten()    # D^(-1/2)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0    # replace inf with
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)    # 构建对角矩阵
    lap = (
        sp.eye(adj_mx.shape[0] - d_mat_inv_sqrt.dot(adj_mx).dot(d_mat_inv_sqrt).tocoo())
    )   # L=I-D^(-1/2)AD^(-1/2)

    return lap
