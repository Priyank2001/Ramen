"""
Class-queue weights w[i, c] for one query (idea 1), as log-weights over the C class queues.

Each family maps a chunk of queries' log zero-shot probabilities (n, C) and the text head T (C, D) to log w (n, C).
Normalising over the non-empty queues gives pi[i, c], the share of the update's class weight on queue c. This is the
quantity RamenActive's ClassSelector controls (src/methods/RamenActive.py); within a queue every entry has the same
filed class, so a weight that depends only on (query, filed class) is a class-level weight.

    sel = SemanticSoft(tau=50)
    logw = sel(logp_chunk, T)       # (n, C)

Families (log w[i, c]):
    Uniform        0                                         Ramen
    ZeroShotProb   log p_ic / T                              RamenActive 'prob' (softmax(100 cos / T))
    SemanticHard   tau * cos(t_{yhat_i}, t_c)                idea 1, keyed on the zero-shot class
    SemanticSoft   tau * cos(tbar_i, t_c),  tbar_i = sum_c' p_ic' t_c'      idea 1, soft variant
    ProbTimesSoft  log p_ic / T + tau * cos(tbar_i, t_c)     zs_prob(T) with the soft semantic factor on top
"""
import torch


class ClassWeights:
    family = 'base'

    def __call__(self, logp, T):
        raise NotImplementedError

    @property
    def name(self):
        return self.family


class Uniform(ClassWeights):
    family = 'uniform'

    def __call__(self, logp, T):
        return torch.zeros_like(logp)

    @property
    def param(self):
        return 0.0


class ZeroShotProb(ClassWeights):
    family = 'zs_prob'

    def __init__(self, temperature):
        self.temperature = temperature

    def __call__(self, logp, T):
        return logp / self.temperature

    @property
    def param(self):
        return self.temperature

    @property
    def name(self):
        return f'zs_prob_T{self.temperature:g}'


class SemanticHard(ClassWeights):
    family = 'sem_hard'

    def __init__(self, tau):
        self.tau = tau

    def __call__(self, logp, T):
        return self.tau * (T[logp.argmax(1)] @ T.T)

    @property
    def param(self):
        return self.tau

    @property
    def name(self):
        return f'sem_hard_tau{self.tau:g}'


class SemanticSoft(ClassWeights):
    family = 'sem_soft'

    def __init__(self, tau):
        self.tau = tau

    @staticmethod
    def soft_text(logp, T):
        tbar = logp.exp() @ T
        return tbar / tbar.norm(dim=1, keepdim=True)

    def __call__(self, logp, T):
        return self.tau * (self.soft_text(logp, T) @ T.T)

    @property
    def param(self):
        return self.tau

    @property
    def name(self):
        return f'sem_soft_tau{self.tau:g}'


class ProbTimesSoft(ClassWeights):
    family = 'zs_prob_x_sem_soft'

    def __init__(self, temperature, tau):
        self.prob, self.soft = ZeroShotProb(temperature), SemanticSoft(tau)

    def __call__(self, logp, T):
        return self.prob(logp, T) + self.soft(logp, T)

    @property
    def param(self):
        return self.soft.tau

    @property
    def name(self):
        return f'zs_prob_T{self.prob.temperature:g}_x_sem_soft_tau{self.soft.tau:g}'
