import numpy as np
from numba import njit

# =================================================================
# Base Components: Objective Function Structure (f_i = alpha_i + beta_i)
# =================================================================

@njit(fastmath=True)
def calc_beta(x_m1: np.ndarray, x_mn: np.ndarray) -> float:
    """
    Revised Distance Function (beta) with variable linkage (epistasis).
    Returns a scalar float to avoid dynamic memory allocation overhead.
    """
    # Calculate a base distance value (g)
    x1 = x_m1[0]
    target = np.sin(0.5 * np.pi * x1)
    g = np.sum((x_mn - target)**2)
    
    # Broadcast addition will happen automatically in evaluate_cmop
    return g
    
@njit(fastmath=True)
def calc_alpha(x_m1: np.ndarray, m: int, alpha: np.ndarray):
    """Calculate the shape function alpha (determines PF geometry)"""
    for i in range(m):
        alpha[i] = 1.0
        for j in range(m - 1 - i):
            alpha[i] *= np.cos(x_m1[j] * np.pi / 2)
        if i != 0:
            alpha[i] *= np.sin(x_m1[m - 1 - i] * np.pi / 2)

# =================================================================
# Constraint Cores: Type I, II, III
# =================================================================

@njit(fastmath=True)
def check_type_i(x_m1: np.ndarray, m: int, a: float, b: float, constraints: np.ndarray):
    """Type-I: Diversity-hardness (segmenting the PF via sine/cosine function)"""
    for k in range(m - 1):
        if (k + 1) % 2 != 0:  # k=1, 3, 5... (odd in math formula)
            constraints[k] = np.sin(a * np.pi * x_m1[k]) - b
        else:                 # k=2, 4, 6... (even in math formula)
            constraints[k] = np.cos(a * np.pi * x_m1[k]) - b

@njit(fastmath=True)
def check_type_ii(beta: float, P: int, e: float, d: float, constraints: np.ndarray):
    """Type-II: Feasibility-hardness (shrinking the feasible distance interval)"""
    # Formula: c_{K+p}(x) = (e - beta) * (beta - d) >= 0
    for p in range(P):
        constraints[p] = (e - beta) * (beta - d)

@njit(fastmath=True)
def check_type_iii(f: np.ndarray, Q: int, H: np.ndarray, S: np.ndarray, r: float, constraints: np.ndarray):
    """Type-III: Convergence-hardness (elliptical obstacles in objective space)"""
    # Formula: (F(x) - H_q)^T * S_q * (F(x) - H_q) >= r
    for q in range(Q):
        h_q = H[q]    # Translation vector
        s_q = S[q]    # 2x2 Transformation matrix
        diff0 = f[0] - h_q[0]
        diff1 = f[1] - h_q[1]
        
        # Expanding quadratic form matrix operation for optimal Numba performance
        val = diff0 * (s_q[0,0] * diff0 + s_q[0,1] * diff1) + \
              diff1 * (s_q[1,0] * diff0 + s_q[1,1] * diff1)
        constraints[q] = val - r

# =================================================================
# Core Evaluation Loop
# =================================================================

@njit(fastmath=True)
def evaluate_cmop(x: np.ndarray, m: int, phi: np.ndarray, H: np.ndarray, S: np.ndarray, alpha: np.ndarray, c1: np.ndarray, c2: np.ndarray, c3: np.ndarray):
    """
    Evaluates a single solution, returning the objective vector and total CV
    phi order: [K, P, Q, a, b, e, d, r]
    """
    # Parse chromosome parameters
    K = int(phi[0])
    P = int(phi[1])
    Q = int(phi[2])
    a, b, e, d, r = phi[3], phi[4], phi[5], phi[6], phi[7]
    
    # Split decision variables
    x_m1 = x[:m-1]
    x_mn = x[m-1:]
    
    # 1. Calculate Multi-objective values
    beta = calc_beta(x_m1, x_mn)
    calc_alpha(x_m1, m, alpha)
    f_val = alpha + beta 
    
    # 2. Calculate constraints
    if K > 0: check_type_i(x_m1, m, a, b, c1)
    if P > 0: check_type_ii(beta, P, e, d, c2)
    if Q > 0: check_type_iii(f_val, Q, H, S, r, c3)
    
    # 3. Aggregate Total Constraint Violation (CV)
    total_cv = 0.0
    if K > 0:
        for k in range(m - 1): total_cv += max(0.0, -c1[k])
    for p in range(P): total_cv += max(0.0, -c2[p])
    for q in range(Q): total_cv += max(0.0, -c3[q])
        
    return f_val, total_cv

# =================================================================
# CMOP Generator Class
# =================================================================

class CMOP_Generator_Numba:
    """
    Toolkit for automatically generating CMOP instances with adjustable difficulty
    """
    def __init__(self, m: int, n: int, phi_dict: dict):
        self.m = m # Number of objectives
        self.n = n # Number of variables
        
        # Convert GA chromosome dictionary to numpy array for Numba compatibility
        self.phi = np.array([
            phi_dict['K'], phi_dict['P'], phi_dict['Q'],
            phi_dict['a'], phi_dict['b'], phi_dict['e'],
            phi_dict['d'], phi_dict['r']
        ], dtype=np.float64)
        
        # Pre-initialize geometric matrices for Type-III constraints
        self._init_type_iii_matrices()
        
        # Pre-allocate arrays for Numba evaluation to avoid dynamic memory overhead
        self.alpha_arr = np.zeros(self.m, dtype=np.float64)
        K, P, Q = int(self.phi[0]), int(self.phi[1]), int(self.phi[2])
        self.c1_arr = np.zeros(self.m - 1 if self.m - 1 > 0 else 1, dtype=np.float64)
        self.c2_arr = np.zeros(P if P > 0 else 1, dtype=np.float64)
        self.c3_arr = np.zeros(Q if Q > 0 else 1, dtype=np.float64)

    def _init_type_iii_matrices(self):
        """Initialize translation and transformation matrices for obstacles"""
        Q = int(self.phi[2])
        safe_Q = Q if Q > 0 else 1
        self.H = np.zeros((safe_Q, 2))
        self.S = np.zeros((safe_Q, 2, 2))
        
        if Q > 0:
            # 均勻分布 (Uniform Grid Distribution)
            # Cover the area from distance 'd' up to 'e' + 1.0 (approximate feasible space)
            min_dist = self.phi[6] # d
            max_dist = self.phi[5] + 1.0 # e + 1.0
            
            # 自適應三角形矩陣分佈 (Adaptive Triangular Grid Distribution)
            # Find k such that k*(k+1)/2 >= Q
            k = 1
            while (k * (k + 1)) // 2 < Q:
                k += 1
            
            # 根據 d 和 e 自適應計算間距與偏移，確保留有邊際 (margin)
            spacing = (max_dist - min_dist) / (k + 1) if k > 0 else 0.0
            offset = min_dist + spacing
            
            idx = 0
            # Arrange in a lower-triangular fashion (aligned to axes)
            for row in range(k):
                for col in range(k - row):
                    if idx < Q:
                        self.H[idx, 0] = col * spacing + offset
                        self.H[idx, 1] = row * spacing + offset
                        idx += 1
        
        # Implement matrix S based on paper formula
        theta = -0.25 * np.pi
        ak2, bk2 = 0.3, 1.2
        for i in range(Q):
            self.S[i, 0, 0] = (np.cos(theta)**2 / ak2) + (np.sin(theta)**2 / bk2)
            self.S[i, 0, 1] = (np.sin(2*theta) / (2*bk2)) - (np.sin(2*theta) / (2*ak2))
            self.S[i, 1, 0] = self.S[i, 0, 1]
            self.S[i, 1, 1] = (np.sin(theta)**2 / ak2) + (np.cos(theta)**2 / bk2)

    def test(self, x: list):
        """Evaluation interface: inputs variable list, returns F vector and CV score"""
        x_arr = np.array(x, dtype=np.float64)
        if len(x_arr) != self.n:
            raise ValueError(f"Input dimension must be {self.n}")
            
        return evaluate_cmop(x_arr, self.m, self.phi, self.H, self.S, self.alpha_arr, self.c1_arr, self.c2_arr, self.c3_arr)

    def get_cpf(self, num_points=1000):
        """
        Calculate the precise Constrained Pareto Front (CPF) coordinates using Ray-Casting.
        If the UPF (beta = d) is blocked by an obstacle, the CPF shifts to the obstacle boundary.
        Returns: (N, m) numpy array of objective vectors.
        """
        if self.m != 2:
            # Fallback for higher dimensions: random sampling + non-dominated sort
            return self._get_cpf_high_dim(num_points)

        # 1. Setup sampling angles for m=2
        angles = np.linspace(0, np.pi/2, num_points)
        d = self.phi[6]
        max_g = self.phi[5] + 1.0
        
        cpf_points = []
        
        # Temporary buffers for Numba functions
        c1 = np.zeros(1)
        c3 = np.zeros(int(self.phi[2]) if int(self.phi[2]) > 0 else 1)
        
        for theta in angles:
            # For each angle, scan outwards from d to find the first feasible point
            # This point is on the Pareto Front of the constrained space.
            found = False
            for g_val in np.linspace(d, max_g, 200):
                # Calculate objective values for this angle and distance
                f_val = np.array([np.cos(theta) + g_val, np.sin(theta) + g_val])
                
                # Inverse calculate x1 from angle to check Type-I diversity constraints
                x1 = theta / (np.pi/2)
                x_m1 = np.array([x1])
                
                is_feasible = True
                # Check Type-I
                if self.phi[0] > 0:
                    check_type_i(x_m1, self.m, self.phi[3], self.phi[4], c1)
                    if np.any(c1 < 0): is_feasible = False
                
                # Check Type-III (Obstacles)
                if is_feasible and int(self.phi[2]) > 0:
                    check_type_iii(f_val, int(self.phi[2]), self.H, self.S, self.phi[7], c3)
                    if np.any(c3 < 0): is_feasible = False
                
                if is_feasible:
                    cpf_points.append(f_val.copy())
                    found = True
                    break
        
        return np.array(cpf_points) if len(cpf_points) > 0 else np.zeros((0, self.m))

    def _get_cpf_high_dim(self, num_points):
        """Fallback method for m > 2 using dense sampling and non-dominated filter."""
        # Not fully implemented for high-dim yet, returning empty or random samples
        return np.zeros((0, self.m))
