from ctypes import CDLL, POINTER, c_double, c_int
import os

dll = CDLL(os.path.abspath("comp_problem.dll"))

dll.init_problem.argtypes = [POINTER(c_double), c_int, c_int, c_int, c_double, c_double]
dll.eval_problem.argtypes = [POINTER(c_double), c_int]
dll.eval_problem.restype = c_double
dll.delete_problem.argtypes = []

class Com_Problem:
    def __init__(self, prob_par, sel_num, dim, x_min, x_max):
        
        self.prob_par = prob_par
        self.sel_num = sel_num
        self.dim = dim
        self.x_min = x_min
        self.x_max = x_max
        self.total_len = sel_num + sel_num * dim + sel_num
    
    def test(self, x):

        params = (c_double * self.total_len)(*self.prob_par)
        x_ctype = (c_double * self.dim)(*x)
        
        dll.init_problem(params, self.total_len, self.sel_num, self.dim, self.x_min, self.x_max)
        result = dll.eval_problem(x_ctype, self.dim)
        dll.delete_problem()
        
        return result