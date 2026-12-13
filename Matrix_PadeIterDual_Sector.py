
import numpy as np
import math
from matplotlib import pyplot as plt

import time


#-------------------------------Matrix Pade iterations----------

def rf(b, j):
    result = 1
    for i in range(j):
        result *= (b + i)
    return result

def hyper2_m(a,b,c,A,k):
    total = np.zeros_like(A, dtype=np.result_type(A, complex))
    for j in range(k+1):
        coeff= ((rf(a,j)*rf(b,j))/(math.factorial(j)*rf(c,j)))
        total +=coeff*np.linalg.matrix_power(A, j)
    return total

def pade_m(p,k,m,A): 
    P = hyper2_m(-k,(1/p)-m,-k-m,A,k)
    Q = hyper2_m(-m, -(1/p)-k,-k-m, A,m )
    #cond_Q = np.linalg.cond(Q)
   # print("Condition number of Q:", cond_Q)
    #R=  np.linalg.solve(Q.T, P.T).T
    R = Q@np.linalg.inv(P)
    return R

def PadeIter_m(p,k,m,A,l):  # which unit point z_i converges after l-1 iterations
    Z = A.copy()
    I = np.eye(A.shape[0], dtype=A.dtype)
  #  A_inv = np.linalg.inv(A)
    for i in range(l):
        Zp = np.linalg.matrix_power(Z, p)
        Zp = np.linalg.inv(Zp)
       # W = I-A_inv@Zp
        W = I-Zp
        Z = Z@pade_m(p,k,m,W) 
    return Z

#------------------------Scalar check ups-------------------
def hyper2(a,b,c,z,k):
    total = 0.0 + 0.0j
    for j in range(k+1):
        total += ((rf(a,j)*rf(b,j))/(math.factorial(j)*rf(c,j)))*(z**j)
    return total

def pade(p,k,m,z): 
    pk = hyper2(-k,(1/p)-m,-k-m,z,k)
    qm = hyper2(-m, -(1/p)-k,-k-m, z,m )
    r = qm/pk
    return r

def PadeIter(p,k,m,z0,l):  # which unit point z_i converges after l-1 iterations
    roots = [np.exp(2j * np.pi * i / p) for i in range(p)] 
    z = z0
    for i in range(l):
        if abs(z) < 1e-12:
           break
        z = z*pade(p,k,m,1-z**(-p))
        for idx, r in enumerate(roots):
            if abs(z - r) < 1e-6:
                return idx
        
    return -1

def checkA(p,k,m,l,A):    #checks List or 1D Array
    conv = np.zeros_like(A, dtype=float)
    for i in range(A.shape[0]):
           c = PadeIter(p,k,m,A[i],l)
           conv[i] = c

    return conv
#------------------------------------------------------


#Construction of Matrix A
def A_ex(eig):
    
    real = eig[np.isreal(eig)]
    compl =  eig[~np.isreal(eig)]
    
    t = len(real) + 2 * len(compl) 
    T = np.zeros((t,t))

    j = 0
    for z in compl:
        r = z.real
        i = abs(z.imag)

        T[j,j] = r
        T[j,j+1] = -i
        T[j+1,j] = i
        T[j+1,j+1] = r

        j += 2
    for z in real:
        T[j,j] = z
        j += 1
        
    #------------ Eigenvals check--------------
    T_Eval = np.linalg.eigvals(T)
    alleig = np.concatenate((eig, np.conj(eig[~np.isreal(eig)])))
    f1 = alleig[np.lexsort((alleig.imag, alleig.real))]
    f2 = T_Eval[np.lexsort((T_Eval.imag, T_Eval.real))]
    print(np.allclose(f1, f2, rtol=1e-10, atol=1e-12))
   
    return T, T_Eval



#-------------------------------Constructing Tables
"""
def roots(p, k, m, l, A):    # Eval, z_conv, p-th root
    np.set_printoptions(precision=3, suppress=True)
    E = np.linalg.eigvals(A)
    B= checkA(p,k,m,l,E)
    Z = []
    for z in E:
      for i in range(l):
          z = z*pade(p,k,m,1-z**p)
          if abs(z) > 100: 
            return -1
      Z.append(z)
      
    results = np.column_stack((E, Z, B))
    return results
"""

def res(p,X):
    n = X.shape[0]
    I = np.eye(n, dtype = X.dtype)
    S = np.zeros((n*n, n*n), dtype=X.dtype)
    norm_X = np.linalg.norm(X, ord=2)
    Xp = np.linalg.matrix_power(X, p)
    norm_I = np.linalg.norm(I - Xp, ord=2)
    for i in range(p):
        S += np.kron(np.linalg.matrix_power(X, p-1-i).T,
                     np.linalg.matrix_power(X, i))
    norm_S = np.linalg.norm(S, ord=2)
    result = norm_I/(norm_X*norm_S)
    return result
    
#Compute the norms + max iteration number + CPU time
def Results(p, k, m, A):
    n = A.shape[0]
    L1 = []
    L2 = []
    L3 = []
    L4 = []
    L5 = []
    u = 2.2204e-16 
    t=0
    T =[]
    In = np.eye(n, dtype = float)
    C = np.zeros((n,n))
    Z = A.copy()
    I = np.eye(A.shape[0], dtype=A.dtype)
    start_time = time.perf_counter()
    while np.linalg.norm(Z-C, ord=2) > 100*n*u*np.linalg.norm(C, ord=2):
            C = Z.copy()
            Zp = np.linalg.matrix_power(Z, p)
            Zp = np.linalg.inv(Zp)
            W = I-Zp
            Z = Z@pade_m(p,k,m,W) 
       
            Zp = np.linalg.matrix_power(Z, p)
            W = Zp - In
            W1 = A@Z -Z@A
            W2 = (np.linalg.norm(W1, ord=2))/(np.linalg.norm(Z,ord=2)*np.linalg.norm(A,ord=2))
            W3 = res(p,Z)
            L1.append(f"{np.linalg.norm(W,ord=2):.2e}")
            L2.append(f"{np.linalg.norm(W1, ord=2):.2e}")
            L3.append(f"{W2:.2e}")
            L4.append(f"{W3:.2e}")
            
            t+=1
            T.append(t)
    end_time = time.perf_counter()
    L5.append(round(end_time - start_time, 4))
    return (T, L1, L2, L3, L4, L5) 

#Create Table for Results
def TableErrors_Dual(p, K, M,A):
    T = []
    L1 = []
    L2 = []
    L3 = []
    L4 = []
    L5 = []
    KM = []
    for k,m in zip(K,M):
       t, l1, l2, l3, l4, l5 = [last[-1] for last in Results(p, k, m, A)]
       T.append(t)
       L1.append(l1)
       L2.append(l2)
       L3.append(l3)
       L4.append(l4)
       L5.append(l5)
       KM.append((k,m))
    
    columns = [KM, T, L1, L2, L3, L4, L5]   
    
    col_labels = ["(k,m)", "Iter.", r"$\|\hat{Z}^{p}-I\|$", r"$\|A\hat{Z}-\hat{Z}A\|$", r"$\frac{\|A\hat{Z}-\hat{Z}A\|}{\|\hat Z\| \|A\|}$", r"$\operatorname{res}(\hat Z)$", "CPU time (s)"]
    data = list(zip(*columns))
    fig, ax = plt.subplots()
    ax.axis("off")

    table = ax.table(
                cellText=data,
                colLabels=col_labels,
                loc="center",
                cellLoc="center")

    for (i,j), cell in table.get_celld().items():
        cell.set_height(0.1)  
        if j == 0:
              cell.set_width(0.08)  
        else:
           cell.set_width(0.2)  

    table.auto_set_font_size(False)
    table.set_fontsize(14)
    table.scale(2, 2)
    plt.show()
    
    
#Plotting -> Table with points + pth roots + L_Pade
def EigtoRoots_Dual(p,K,M,l,eig):
    conjug = np.conj(eig)
    L =  np.abs(1-eig**(-p))<1
    Lp = np.where(L, "+", "-")
  
    KM = []
    R = []
        
    for k,m in zip(K,M):
        x = checkA(p, k, m, l, eig)
        y = checkA(p, k, m, l, conjug)
        roots = [(int(a) if a.is_integer() else a,
          int(b) if b.is_integer() else b)
         for a, b in zip(x, y)]
        
        R.append(roots)
        KM.append((k,m))


    columns = [eig] + [list_i for list_i in R] + [Lp]
  
    K =[f"(k,m)=({k},{m})" for (k,m) in KM]
    col_labels = [r"$z$"] + K + [r"$\mathbb{L}_{-p}^{(Pade)}$"]
    data = list(zip(*columns))
    fig, ax = plt.subplots()
    ax.axis("off")

    table = ax.table(
                cellText=data,
                colLabels=col_labels,
                loc="center",
                cellLoc="center")

    for (i,j), cell in table.get_celld().items():
        cell.set_height(0.1)  
        if j == 7:
              cell.set_width(0.08)  
        else:
           cell.set_width(0.15)   

    table.auto_set_font_size(False)
    table.set_fontsize(14)
    table.scale(2, 2)

    plt.show()

#--------------------Calling the functions

p=4

Eval = np.array([
    0.5 - 1.5j,
   -1.5 - 2.0j,
   -1.0 + 2.0j,
   -1.0 + 0.5j,
      0.5j,
    2.0 + 0.5j,
    1.5 - 1.0j,
    1.0 +1.5j,
    0.5+2j,
    2j,
    1. +2j,
    -2. + 1.5j,
    1.5,
    2,
    -0.25-0.75j,
    0.2-1j,
    -0.2-0.8j,
    0.6+0.2j,
    +0.4j,
    -0.1-0.8j,
    0.2-0.9j,
   -0.4+0.1j])


Eval_dual = np.array([
    0.5 - 1.5j,
   -1.5 - 2.0j,
   -1.0 + 2.0j,
   -1.0 + 0.5j,
      0.5j,
    2.0 + 0.5j,
    1.5 - 1.0j,
    1.0 +1.5j,
    0.5+2j,
    2j,
    1. +2j,
    -2. + 1.5j,
    1.5,
    2,
    -0.25-0.75j,
    0.2-1j,
    -0.2-0.8j,
    0.6+0.2j,
    -0.1-0.8j,
    0.2-0.9j])

A = A_ex(Eval_dual)[0]
K = [0, 1, 2, 3, 4, 5]    
M = [3, 2, 1, 3, 2, 4]

#print(EigtoRoots_Dual(p,K,M,40,Eval))
#print(TableErrors_Dual(p, K, M,A))  

