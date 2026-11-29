import numpy as np
from numba import njit

X_MIN     = -5
X_MAX     = 5

@njit(fastmath=True)
def Sphere(x: np.ndarray) -> float:
    return np.sum(x ** 2)

@njit(fastmath=True)
def Rastrigin(x: np.ndarray) -> float:
    return np.sum(x**2 - 10 * np.cos(2 * np.pi * x) + 10)

@njit(fastmath=True)
def Rosenbrock(x: np.ndarray) -> float:
    x_copy = x.copy()
    x_copy[0] += 1.0
    x_copy[1:] += 1.0
    tmp1 = x_copy[:-1]**2 - x_copy[1:]
    tmp2 = x_copy[:-1] - 1.0
    return np.sum(100.0 * tmp1**2 + tmp2**2)

@njit(fastmath=True)
def Griewank(x: np.ndarray) -> float:
    s = np.sum(x**2 / 4000.0)
    # create 1-based array using Numba compatible methods
    dim = len(x)
    i_arr = np.empty(dim, dtype=np.float64)
    for i in range(dim):
        i_arr[i] = i + 1.0
    p = np.prod(np.cos(x / np.sqrt(i_arr)))
    return s - p + 1.0

@njit(fastmath=True)
def Ackley(x: np.ndarray) -> float:
    dim = len(x)
    sum1 = np.sum(x**2)
    sum2 = np.sum(np.cos(2 * np.pi * x))
    return -20.0 * np.exp(-0.2 * np.sqrt(sum1 / dim)) + 20.0 - np.exp(sum2 / dim) + np.exp(1.0)

@njit(fastmath=True)
def Elliptic(x: np.ndarray) -> float:
    dim = len(x)
    weights = np.empty(dim, dtype=np.float64)
    for i in range(dim):
        weights[i] = 10.0**(6.0 * i / (dim - 1))
    return np.sum(weights * (x**2))

@njit(fastmath=True)
def Escaffer6(x: np.ndarray) -> float:
    dim = len(x)
    x_next = np.empty(dim, dtype=np.float64)
    x_next[:-1] = x[1:]
    x_next[-1] = x[0]
    
    sq_sum = x**2 + x_next**2
    temp1 = np.sin(np.sqrt(sq_sum))**2
    temp2 = 1.0 + 0.001 * sq_sum
    
    return np.sum(0.5 + (temp1 - 0.5) / (temp2**2))

# Helper to dispatch calls since numba cannot iterate over a list of function pointers easily
@njit(fastmath=True)
def evaluate_function(prob_idx: int, x: np.ndarray) -> float:
    if prob_idx == 0: return Sphere(x)
    elif prob_idx == 1: return Rastrigin(x)
    elif prob_idx == 2: return Rosenbrock(x)
    elif prob_idx == 3: return Griewank(x)
    elif prob_idx == 4: return Ackley(x)
    elif prob_idx == 5: return Elliptic(x)
    elif prob_idx == 6: return Escaffer6(x)
    else: return 0.0

@njit(fastmath=True)
def numba_test_loop(x: np.ndarray, sel_fun: np.ndarray, o: np.ndarray, sigma: np.ndarray, lamda: np.ndarray, bias: np.ndarray, f_max: np.ndarray, c: float, dim: int, temp: np.ndarray, w: np.ndarray, fit: np.ndarray) -> float:
    sel_num = len(sel_fun)
    
    # Step 1: Calculate raw components
    for i in range(sel_num):
        prob = sel_fun[i]
        o_slice = o[i*dim:(i+1)*dim]
        
        t = np.sum((x - o_slice)**2)
        temp[i] = t
        w[i] = -t / (2.0 * dim * sigma[i]**2)
        fit[i] = evaluate_function(prob, (x - o_slice) / lamda[i])
        
    # Step 2: Weight normalization logic (from comp_problem_old.py)
    max_w = np.max(w)
    
    if max_w == 0.0:
        for i in range(sel_num):
            if w[i] == 0.0:
                w[i] = 1.0
            else:
                w[i] = 0.0
    else:
        sum_w = 0.0
        for i in range(sel_num):
            w[i] = w[i] - max_w
            if temp[i] != 0:
                w[i] = np.exp(w[i]) / temp[i]
            else:
                w[i] = 0.0 # Safety fallback
            sum_w += w[i]
            
        for i in range(sel_num):
            if sum_w != 0:
                w[i] = w[i] / sum_w
                
    # Step 3: Compute final objective value
    obj_val = 0.0
    for i in range(sel_num):
        f_b = c * fit[i] / f_max[i]
        obj_val += w[i] * (f_b + bias[i])
        
    return obj_val

class Com_Problem_Numba:
    """
    Composite problem class combining multiple base functions.
    Accelerated with Numba JIT compiling.
    """
    def __init__(self, prob_par: list, sel_num: int, d: int, x_min: float, x_max: float):
        self.sel_num  = sel_num
        self.dim      = d
        self.sel_fun  = prob_par[:sel_num]
        self.o        = np.array(prob_par[sel_num : sel_num + sel_num * d], dtype=np.float64)
        self.sigma    = np.exp(np.array(prob_par[-sel_num:], dtype=np.float64))
        self.xb_range = np.array([100.0, 5.0, 10.0, 100.0, 10.0, 100.0, 10.0], dtype=np.float64)
        self.x_range  = np.array([x_max, x_min], dtype=np.float64)
        self.z        = np.array([x_max for _ in range(d)], dtype=np.float64)
        self.f_bias   = 0.0
        self.c        = 2000.0
        self.remove_none()
        
        # Pre-allocate arrays for Numba loop to prevent dynamic memory allocation overhead
        self.temp_arr = np.zeros(self.sel_num, dtype=np.float64)
        self.w_arr = np.zeros(self.sel_num, dtype=np.float64)
        self.fit_arr = np.zeros(self.sel_num, dtype=np.float64)

    def remove_none(self):
        temp_o, temp_sigma = [], []
        for i, y in enumerate(self.sel_fun):
            if y != -1:
                temp_o.extend(self.o[i*self.dim:(i+1)*self.dim])
                temp_sigma.append(self.sigma[i])
        self.o = np.array(temp_o, dtype=np.float64)
        self.sigma = np.array(temp_sigma, dtype=np.float64)
        
        valid_funcs = [int(x) for x in self.sel_fun if x != -1]
        self.sel_fun = np.array(valid_funcs, dtype=np.int32)
        self.sel_num = len(self.sel_fun)
        
        self.lamda = self.sigma * (self.x_range[0] - self.x_range[1]) / (np.array([self.xb_range[x] for x in self.sel_fun])*2)
        self.bias = np.array([i*100.0 for i in range(self.sel_num)], dtype=np.float64)
        
        # Pre-calculate f_max for all selected functions to speed up inner loop
        f_max_list = []
        for i in range(self.sel_num):
            fm = evaluate_function(self.sel_fun[i], self.z / self.lamda[i])
            if fm < 1e-10: fm = 1e-10 # Still keep the safety check here
            f_max_list.append(fm)
        self.f_max = np.array(f_max_list, dtype=np.float64)
        
    def test(self, x: list) -> float:
        x_arr = np.array(x, dtype=np.float64)
        if np.any(x_arr < self.x_range[1]) or np.any(x_arr > self.x_range[0]):
            raise ValueError(f'xi out of range {self.x_range}')
        return numba_test_loop(x_arr, self.sel_fun, self.o, self.sigma, self.lamda, self.bias, self.f_max, self.c, self.dim, self.temp_arr, self.w_arr, self.fit_arr)
