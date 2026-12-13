import numpy as np
import math
from matplotlib import pyplot as plt


def rf(b, j):
    result = 1
    for i in range(j):
        result *= (b + i)
    return result


def ConvBounds(p,k,m,z0,j):
    it = np.abs(1-z0**p)
    l = (p*math.factorial(k)*math.factorial(m)*rf(1/p,k+1)*rf(1-1/p,m))/(math.factorial(k+m)*math.factorial(k+m+1))
    b = (it + l)/(1 + l*it)
    p1 = (k+m+1)**j
    g = it**p1
    p2 = ((k+m+1)**j - 1)/(k+m)
    bl = b**p2
    tog = g*bl
    
    return l,b,g,bl,tog

def alfa(p,k,m):
    a =  p*math.factorial(k)*math.factorial(m)*rf(1/p,k+1)*rf(1-1/p,m)
    b =  math.factorial(k+m)*math.factorial(k+m+1)
    l = a/b
    return l 

def EtaComp(p,k,m):
    l = (p*math.factorial(k)*math.factorial(m)*rf(1/p,k+1)*rf(1-1/p,m))/(math.factorial(k+m)*math.factorial(k+m+1))
    return l
  

def hyper2(a,b,c,z,k):
    total = 0.0 + 0.0j
    for j in range(k+1):
        total += ((rf(a,j)*rf(b,j))/(math.factorial(j)*rf(c,j)))*(z**j)
    return total

def pade(p,k,m,z): 
    pk = hyper2(-k,(1/p)-m,-k-m,z,k)
    qm = hyper2(-m, -(1/p)-k,-k-m, z,m )
    r = pk/qm
    return r

def PadeIter(p,k,m,z0,l):
    roots = [np.exp(2j * np.pi * i / p) for i in range(p)] 
    z = z0
    for i in range(l):
        z = z*pade(p,k,m,1-z**p)
        if abs(z) > 100: 
            return -1
        for idx, r in enumerate(roots):
            if abs(z - r) < 1e-6:
                return idx
    return -1
            
def PadeIter_table(p,k,m,z0,l):   #z_0,...,z_{l-1}
    Iterate = [z0]
    z = z0
    for i in range(l):
        z = z*pade(p,k,m,1-z**p)
        if abs(z) > 100: 
            return -1
        Iterate.append(z)
    return Iterate
   

        
        
def ActualError(p,k,m,z0,l):            # check if |1-z_i^{p}|<1  
    it = PadeIter_table(p,k,m,z0,l)
    lis = []
    for z in it:
        k = np.abs(1 - z**p) 
        if k>1:
            return -1
        lis.append(k)
    return lis

#------------------------Plotting--------------------------
    
def sci(x, digits=4):
    return f"{x:.{digits}e}"


# Plotting -> Actual Erorrs + Convergence Bounds for each iteration
def ConvBounds_Table(p,k,m,l,z0): #l num. of Iter  
    
    # Column Values 
    z_iter = PadeIter_table(p,k,m,z0,l)
    col = ActualError(p,k,m,z0,l)[1:]      #column
    gamma = []
    beta = []
    mult = []
    for j in range(1,l+1):
        alp,b, g,bl,tog = ConvBounds(p,k,m,z0,j) #column
        gamma.append(g)
        beta.append(bl)
        mult.append(tog)
    I =[]
    for i in range(1,l+1):
        I.append(i)
               
    columns = [I,[sci(x) for x in col], [sci(x) for x in gamma], [sci(x) for x in beta], [sci(x) for x in mult] ]   
    col_labels = ["Iter.", r"$|1-z^{p}_i|$", r"$\gamma_i$", r"$\beta_i$", r"$\gamma_i \beta_i$"]
    
    # Convert columns to rows 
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
        cell.set_width(0.08)  # first column narrower
       else:
        cell.set_width(0.2)   # other columns wider 
    

    table.auto_set_font_size(False)
    table.set_fontsize(14)
    table.scale(2, 2)
    plt.show()
    
    
# PLotting -> values of eta for different k,m  
def EtaValues_table(p,K,M):    
    ML =[]
    FC = []
    for m in range(1,M+1):
        Eta= []
        for k in range(1,K+1):
           alp= EtaComp(p,k,m) #column
           Eta.append(sci(alp))
        ML.append(Eta)
    for i in range(1,k+1):
        FC.append(f"k={i}")
    
        
    columns = [FC] +ML
    col_labels = [f"p = {p}"] + [f"m={i}" for i in range(1, M+1)]
    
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
        cell.set_width(0.08)  # first column narrower
       else:
        cell.set_width(0.2)   # other columns wider 
    
    table.auto_set_font_size(False)
    table.set_fontsize(14)
    table.scale(2, 2)
    plt.show()
   
    
p=4
k=3
m=0
l=3

z0 = -0.12 + 0.7j   #|z_0| > 0.81 
z1 =  0.05- 1.05j   #|z_0| < 0.304
#print(np.abs(1-z0**p))
#print(np.abs(1-z1**p))



#print(ConvBounds_Table(p,k,m,l,z0))
#print(EtaValues_table(4,5,5))     #k,m = 0,...,5  p=7

    
