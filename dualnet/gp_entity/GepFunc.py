"""GEP 搜索空间中可用的基础算子。"""

import numpy as np
import operator

def add(x1,x2):
    """加法。"""
    return operator.add(x1,x2)

def sub(x1,x2):
    """减法。"""
    return operator.sub(x1,x2)

def mul(x1,x2):
    """乘法。"""
    return operator.mul(x1,x2)

def div(x1, x2):
    """安全除法，分母接近 0 时返回 1。"""
    if abs(x2) < 1e-6:
        return 1
    return x1 / x2

def mod(x1, x2):
    """安全取模，分母接近 0 时直接返回被除数。"""
    if abs(x2) < 1e-6:
        return x1
    return x1 % x2

def max(x1,x2):
    """返回较大值。"""
    return x1 if x1 > x2 else x2

def min(x1,x2):
    """返回较小值。"""
    return x1 if x1 < x2 else x2

def exp(x):
    """带截断的指数函数，避免数值溢出。"""
    return np.exp(np.clip(x,-256,256))

def log(x):
    """安全对数，对输入先取绝对值并加极小量。"""
    return np.log(1e-6+abs(x))

def sin(x):
    """正弦函数。"""
    return np.sin(x)

def cos(x):
    """余弦函数。"""
    return np.cos(x)

def tanh(x):
    """双曲正切函数。"""
    return np.tanh(x)

def sqrt(x):
    """安全平方根，对输入先取绝对值。"""
    return np.sqrt(abs(x))

def sigmoid(x):
    """Sigmoid 变换。"""
    return 0.5 * (1 + np.tanh(0.5 * x)) + 1e-6


# _func_list = [add,sub,mul,div,mod,exp,log,sin,cos,tanh,sqrt]
# _func_list = [add,sub,mul,div,max,min]
# 当前训练时实际开放给 GEP 的基础函数集合。
_func_list = [add,sub,mul,div]

# `func_list` 的元素格式为 `(函数对象, 参数个数)`，
# 便于直接喂给 geppy 的 `add_function` 接口。
func_list = [(i,i.__code__.co_argcount) for i in _func_list]
