"""对 geppy 个体和适应度的轻量封装。"""

from deap import base, tools
import geppy as gep

class fitnessMax(base.Fitness):
    """单目标最大化适应度。"""
    weights = (1,)

    def __init__(self, *args, **kwargs):
        super(fitnessMax, self).__init__(*args, **kwargs)


class Individual(gep.Chromosome):
    """项目里使用的 GEP 染色体对象。

    相比 geppy 默认染色体，这里显式挂载了一个最大化适应度实例，
    以便直接被 deap 的进化流程使用。
    """
    def __init__(self, gene_gen, n_genes, linker=None):
        super().__init__(gene_gen, n_genes, linker)
        self.fitness = fitnessMax()

__all__ = [
    'Individual',
    'fitnessMax',
]
