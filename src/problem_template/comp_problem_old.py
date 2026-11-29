import numpy as np

X_MIN     = -5
X_MAX     = 5

def Sphere(x:list) -> float:
    """
    Input range:
    [-100,100]
    """
    
    fitness = 0

    for xi in x:
        fitness += xi ** 2

    return fitness

def Rastrigin(x:list) -> float:
    """
    Input range:
    [-5,5]
    """

    fitness = 0.0
    for xi in x:
        fitness += xi**2 - 10 * np.cos(2 * np.pi * xi) + 10
    
    return fitness

def Rosenbrock(x:list) -> float:
    """
    Input range:
    [-10,10]
    """

    fitness = 0
    dim  = len(x)
    x[0] += 1.0
    for i in range(dim-1):
        x[i+1] += 1.0
        tmp1=x[i] * x[i] - x[i+1]
        tmp2=x[i] - 1.0
        fitness += 100.0*tmp1*tmp1+tmp2*tmp2
    
    return fitness

def Griewank(x:list) -> float:
    """
    Input range:
    [-100,100]
    """

    sum = np.sum(x**2 / 4000)
    prod = 1
    for i ,xi in enumerate(x):
        prod *= (np.cos(xi / np.sqrt(i+1)))

    fitness = sum - prod + 1

    return fitness

def Ackley(x:list) -> float:
    """
    Input range:
    [-10,10]
    """

    dim = len(x)
    sum_1 = np.sum(x**2)
    sum_2 = np.sum(np.cos(2 * np.pi * x))
    
    fitness = -20 * np.exp(-0.2 * np.sqrt(sum_1 / dim)) + 20 - np.exp(sum_2 / dim) + np.exp(1)

    return fitness

def Elliptic(x:list) -> float:
    """
    Input range:
    [-100,100]
    """
    
    fitness = 0.0
    dim = len(x)

    for i in range(dim):
        fitness += pow(10.0,6.0*i/(dim-1)) * (x[i] ** 2)
    
    return fitness

def Escaffer6 (x:list) -> float:
    """
    Input range:
    [-10,10]
    """

    fitness = 0.0
    dim  = len(x)

    for i in range(dim-1):
        temp1 = np.sin(np.sqrt(x[i]*x[i]+x[i+1]*x[i+1]))
        temp1 = temp1*temp1
        temp2 = 1.0 + 0.001*(x[i]*x[i]+x[i+1]*x[i+1])
        fitness += 0.5 + (temp1-0.5)/(temp2*temp2)
    temp1 = np.sin(np.sqrt(x[dim-1]*x[dim-1]+x[0]*x[0]))
    temp1 =temp1*temp1
    temp2 = 1.0 + 0.001*(x[dim-1]*x[dim-1]+x[0]*x[0])
    fitness += 0.5 + (temp1-0.5)/(temp2*temp2)

    return fitness

class Com_Problem:
    def __init__(self, prob_par, sel_num, d, x_min, x_max):
        self.funtions = [Sphere, Rastrigin, Rosenbrock, Griewank, Ackley, Elliptic, Escaffer6]
        self.sel_num  = sel_num
        self.dim      = d
        self.sel_fun  = prob_par[:(self.sel_num)]
        self.o        = np.array(prob_par[(self.sel_num):(self.sel_num + self.sel_num*self.dim)])
        self.sigma    = np.exp(np.array(prob_par[-self.sel_num:]))
        self.c        = 2000
        self.xb_range = np.array([100, 5, 10, 100, 10, 100, 10])
        self.x_range  = [x_max, x_min]
        self.z        = np.array([x_max for _ in range(d)])
        self.f_bias   = 0.0
        
        self.remove_none()

    def remove_none(self):
        temp_o = np.array([])
        temp_sigma = np.array([])
        for i, y in enumerate(self.sel_fun):
            if y != -1:
                temp_o = np.concatenate((temp_o, self.o[i*self.dim:(i+1)*self.dim]), axis=None)
                temp_sigma = np.concatenate((temp_sigma, self.sigma[i]), axis=None)
        self.o        = temp_o
        self.sigma    = temp_sigma
        self.sel_fun  = [x for x in self.sel_fun if x != -1]
        self.sel_num  = len(self.sel_fun)
        sel_xb_range = np.array([self.xb_range[x] for x in self.sel_fun])
        self.lamda    = self.sigma * (self.x_range[0] - self.x_range[1]) / (sel_xb_range*2)
        self.o_old    = np.array([0.0 for _ in range(self.sel_num*self.dim)])
        self.bias     = np.array([i * 100 for i in range(self.sel_num)])
        self.w        = [0.0 for _ in range(self.sel_num)]
        self.temp     = [0.0 for _ in range(self.sel_num)]
        self.fit      = np.array([0.0 for _ in range(self.sel_num)])
        self.fmax     = np.array([0.0 for _ in range(self.sel_num)])
        self.f_b      = np.array([0.0 for _ in range(self.sel_num)])

    def test(self, x) -> float:
        for i, prob in enumerate(self.sel_fun):
            temp = 0.0
            for k in range(self.dim):
                if x[k] > self.x_range[0] or x[k] < self.x_range[1]:
                    raise ValueError('xi: ' + str(x[k]) + ', which must in range(' + str(self.x_range[1]) + ',' + str(self.x_range[0]) + ')')
                temp += (x[k] - self.o[i*self.dim+k]) ** 2
            self.temp[i] = temp
            self.w[i] = -temp / (2*self.dim*(self.sigma[i])**2)
            self.fit[i] = self.funtions[prob]((x - self.o[i*self.dim:i*self.dim+self.dim]) / self.lamda[i])
            self.fmax[i] = self.funtions[prob](self.z / self.lamda[i])
            self.f_b[i] = self.c * self.fit[i] / self.fmax[i]
       
        self.w = np.array(self.w)
        self.temp = np.array(self.temp)
        # print("selw.w:", self.w)
        max_w = np.max(self.w)
        # print("max_w:", max_w)
        if (max_w == 0.0):
            zero_ind = np.where(self.w == 0)[0]
            self.w = np.zeros(self.sel_num)
            self.w[zero_ind] = 1
        else:
            self.w = self.w - max_w
            # print("selw.w:", self.w)
            self.w = np.exp(self.w) / self.temp
            # print("selw.w:", self.w)
            
            sum_w = np.sum(self.w)
            self.w = self.w / sum_w
        # print("selw.w:", self.w)

        obj_val = 0.0
        
        for i in range(self.sel_num):
            obj_val += self.w[i] * (self.f_b[i] + self.bias[i])

        obj_val += self.f_bias 
        
        return obj_val
