import numpy as np

X_MIN     = -5
X_MAX     = 5

def Sphere(x: np.ndarray) -> float:
    """
    Sphere test function.
    Range: [-100, 100]
    """
    return np.sum(x ** 2)

def Rastrigin(x: np.ndarray) -> float:
    """
    Rastrigin test function.
    Range: [-5, 5]
    """
    return np.sum(x**2 - 10 * np.cos(2 * np.pi * x) + 10)

def Rosenbrock(x: np.ndarray) -> float:
    """
    Rosenbrock test function.
    Range: [-10, 10]
    """
    x = x.copy()
    x[0] += 1.0
    x[1:] += 1.0
    tmp1 = x[:-1]**2 - x[1:]
    tmp2 = x[:-1] - 1.0
    return np.sum(100.0 * tmp1**2 + tmp2**2)

def Griewank(x: np.ndarray) -> float:
    """
    Griewank test function.
    Range: [-100, 100]
    """
    s = np.sum(x**2 / 4000)
    i = np.arange(1, len(x) + 1)
    p = np.prod(np.cos(x / np.sqrt(i)))
    return s - p + 1

def Ackley(x: np.ndarray) -> float:
    """
    Ackley test function.
    Range: [-10, 10]
    """
    dim = len(x)
    sum1 = np.sum(x**2)
    sum2 = np.sum(np.cos(2 * np.pi * x))
    return -20 * np.exp(-0.2 * np.sqrt(sum1 / dim)) + 20 - np.exp(sum2 / dim) + np.exp(1)

def Elliptic(x: np.ndarray) -> float:
    """
    Elliptic test function.
    Range: [-100, 100]
    """
    dim = len(x)
    i = np.arange(dim)
    weights = 10**(6.0 * i / (dim - 1))
    return np.sum(weights * (x**2))

def Escaffer6(x: np.ndarray) -> float:
    """
    Escaffer6 test function.
    Range: [-10, 10]
    """
    dim = len(x)
    # pair adjacent elements, including (last, first) for the circular boundary
    x_i = x
    x_next = np.roll(x, -1)
    
    sq_sum = x_i**2 + x_next**2
    temp1 = np.sin(np.sqrt(sq_sum))**2
    temp2 = 1.0 + 0.001 * sq_sum
    
    return np.sum(0.5 + (temp1 - 0.5) / (temp2**2))

class Com_Problem:
    """
    Composite problem class combining multiple base functions.
    """
    def __init__(self, prob_par: list, sel_num: int, d: int, x_min: float, x_max: float):
        self.funtions = [Sphere, Rastrigin, Rosenbrock, Griewank, Ackley, Elliptic, Escaffer6]
        self.sel_num  = sel_num
        self.dim      = d
        self.sel_fun  = prob_par[:sel_num]
        self.o        = np.array(prob_par[sel_num : sel_num + sel_num * d])
        self.sigma    = np.exp(np.array(prob_par[-sel_num:]))
        self.xb_range = np.array([100, 5, 10, 100, 10, 100, 10])
        self.x_range  = [x_max, x_min]
        self.z        = np.array([x_max for _ in range(d)])
        self.f_bias   = 0.0
        self.c        = 2000.0  # Setting default coefficient c to prevent AttributeError
        self.remove_none()
    def remove_none(self):
        temp_o, temp_sigma = [], []
        for i, y in enumerate(self.sel_fun):
            if y != -1:
                temp_o.extend(self.o[i*self.dim:(i+1)*self.dim])
                temp_sigma.append(self.sigma[i])
        self.o = np.array(temp_o)
        self.sigma = np.array(temp_sigma)
        self.sel_fun = [x for x in self.sel_fun if x != -1]
        self.sel_num = len(self.sel_fun)
        self.lamda = self.sigma * (self.x_range[0] - self.x_range[1]) / (np.array([self.xb_range[x] for x in self.sel_fun])*2)
        self.bias = np.array([i*100 for i in range(self.sel_num)])
        self.w = np.zeros(self.sel_num)
    def test(self, x: np.ndarray) -> float:
        x = np.array(x)
        obj_val = 0.0
        for i, prob in enumerate(self.sel_fun):
            if np.any(x < self.x_range[1]) or np.any(x > self.x_range[0]):
                raise ValueError(f'xi out of range {self.x_range}')
            temp = np.sum((x - self.o[i*self.dim:(i+1)*self.dim])**2)
            self.w = np.exp(-temp / (2*self.dim*self.sigma[i]**2))
            fit = self.funtions[prob]((x - self.o[i*self.dim:(i+1)*self.dim]) / self.lamda[i])
            fmax = self.funtions[prob](self.z / self.lamda[i])
            obj_val += self.w * (self.c * fit / fmax + self.bias[i])
        return obj_val
