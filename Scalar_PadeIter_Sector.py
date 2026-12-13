
import numpy as np
import math
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.colors import rgb_to_hsv, hsv_to_rgb

#---------------------Scalar Pade iterations----------------------

def rf(b, j):
    result = 1
    for i in range(j):
        result *= (b + i)
    return result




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

def PadeIter(p,k,m,z0,l):  # which unit point z_i converges after l-1 iterations
    roots = [np.exp(2j * np.pi * i / p) for i in range(p)] 
    Iterate = [z0]
    z = z0
    if abs(1 - z**p) <1:
          return p
    for i in range(l):
        z = z*pade(p,k,m,1-z**p)
        if abs(z) > 100: 
            return -1
        for idx, r in enumerate(roots):
            if abs(z - r) < 1e-6:
                return idx
        
    return -1
            

#-------------------------------Matrix Pade iterations----------
def hyper2_m(a,b,c,A,k):
    total = np.zeros_like(A, dtype=np.result_type(A, complex))
    for j in range(k+1):
        coeff= ((rf(a,j)*rf(b,j))/(math.factorial(j)*rf(c,j)))
        total +=coeff*np.linalg.matrix_power(A, j)
    return total

def pade_m(p,k,m,A): 
    P = hyper2_m(-k,(1/p)-m,-k-m,A,k)
    Q = hyper2_m(-m, -(1/p)-k,-k-m, A,m )
    R = P@np.linalg.inv(Q)
    return R

def PadeIter_m(p,k,m,A,l):  #The [k/m]-Pade matrix iteration 
    Z = A.copy()
    I = np.eye(A.shape[0], dtype=A.dtype)
  # A_inv = np.linalg.inv(A)                   #for p-th root
    for i in range(l):
        Zp = np.linalg.matrix_power(Z, p)      
       # W = I-A_inv@Zp                        #for p-th root
        W = I-Zp
        Z = Z@pade_m(p,k,m,W) 
    return Z






#---------------------------------Colors--------------------

def col(p):
    tab10_rgb = plt.get_cmap('tab10').colors[:p]  # RGB tuples
    tab10_rgba = np.hstack([tab10_rgb, np.ones((p,1))])  # add alpha=1
    colors = np.vstack([
        [1,1,1,1],        # -1 -> white
        tab10_rgba,       # 0..p-1 -> tab10
        [1,1,0,1]         # p -> yellow
    ])

    cmap = ListedColormap(colors)
    bounds = bounds = np.arange(-1.5, p + 1.5, 1)  # -1,0,...,p
    norm = BoundaryNorm(bounds, cmap.N)
    return cmap, norm


#------------------------------------Reciprocal Pade Iterations for p=2
def pade_Recip(p,k,m,z): 
    pk = hyper2(-k,(1/p)-m,-k-m,z,k)
    qm = hyper2(-m, -(1/p)-k,-k-m, z,m )
    r = qm/pk
    return r

def PadeIter_Recip(p,k,m,z0,l):  # which unit point z_i converges after l-1 iterations
    roots = [np.exp(2j * np.pi * i / p) for i in range(p)] 
    Iterate = [z0]
    z = z0
    if abs(1 - z**p) <1:
          return p
    for i in range(l):
        z = (1/z)*pade_Recip(p,k,m,1-z**p)
        if abs(z) > 100: 
            return -1
        for idx, r in enumerate(roots):
            if abs(z - r) < 1e-6:
                return idx       
    return -1   

def one_pic_Recip(p, k, m, l, n,size):
    zArray= inpoint(n,size)
    lis = np.zeros((n,n), dtype = int)
    for i in range(n):
        for j in range(n):
           sector =  PadeIter_Recip(p,k,m,zArray[j,i],l)
           lis[j,i] = sector
    return lis
   
#--------------------- Results for one matrix-----------------
    
def inpoint(n,size):
    
    l = np.zeros((n,n), dtype=complex)
    xs = np.linspace(-size, size, n)
    ys = np.linspace(-size, size, n)
    for i,x in enumerate(xs):
        for j,y in enumerate(ys):
            z  = complex(x,y)
            l[j,i] = z
    return l

def one_pic(p, k, m, l, n, size):
    zArray= inpoint(n,size)
    lis = np.zeros((n,n), dtype = int)
    for i in range(n):
        for j in range(n):
           sector =  PadeIter(p,k,m,zArray[j,i],l)
           lis[j,i] = sector
    return lis

#----------------------Without Flower region-------------------

def PadeIter_nF(p,k,m,z0,l):  # which unit point z_i converges after l-1 iterations
    roots = [np.exp(2j * np.pi * i / p) for i in range(p)] 
    z = z0
    for i in range(l):
        z = z*pade(p,k,m,1-z**p)
        if abs(z) > 100: 
            return (-1,l-1)
        for idx, r in enumerate(roots):
            if abs(z - r) < 1e-6:
                return (idx,i)
    return (-1,i)

def one_pic_nF(p, k, m, l, n,size):
    zArray= inpoint(n,size)
    lis = np.zeros((n,n), dtype = int)
    iters = np.zeros((n,n), dtype = int)
    for i in range(n):
        for j in range(n):
           sector, it =  PadeIter_nF(p,k,m,zArray[j,i],l)
           lis[j,i] = sector
           iters[j,i] = it
    return lis, iters


    
#-----------------------All Plots---------------------------------

#Plotting -> Basins of attraction + flower region    
def PadePlot(p, k, m, l, n, size):     # l:iter, n: initial points, output: 1 Image for sector function 
    zArray= inpoint(n, size)
    lis = np.zeros((n,n), dtype = int)
    cmap = col(p)[0]
    norm = col(p)[1]
    for i in range(n):
        for j in range(n):
           sector =  PadeIter(p,k,m,zArray[j,i],l)
           lis[j,i] = sector
    plt.figure(figsize=(7,7))
    plt.imshow(lis, extent=[-size,size,-size,size], norm = norm,  cmap=cmap)
    plt.show()   

# Plotting -> Reciprocal Pade iterations for !p=2! 
def RecipPadePlot(p,k,m,l,n,size):     # l: num of iter, n: num of initial points
    zArray= inpoint(n,size)
    lis = np.zeros((n,n), dtype = int)
    plt.figure(figsize=(7,7))
    cmap = col(p)[0]
    norm = col(p)[1]
    for i in range(n):
        for j in range(n):
           sector =  PadeIter_Recip(p,k,m,zArray[j,i],l)
           lis[j,i] = sector
    plt.imshow(lis, extent=[-size,size,-size,size], norm = norm,  cmap=cmap)
    plt.show()

#Plotting -> Basins of attraction for m=0,...,4 and k=1,...,4 + flower region    
def CombineBasins(p, k, m, l, n, size):
    fig, axes = plt.subplots(k+1, m+1, figsize=(4*(m+1), 4*(k+1)),
    gridspec_kw={'wspace': 0.02, 'hspace': 0.05})
   
    cmap = col(p)[0]
    norm = col(p)[1]

    for i in range(k+1):
        for j in range(m+1):
            if i == 0 and j == 0:    # no convergence for k=m=0
                axes[i, j].set_facecolor("white")
                axes[i, j].set_xticks([])
                axes[i, j].set_yticks([])
                axes[i, j].set_title(f"m = {j}", fontsize=10)
                axes[i, j].set_ylabel(f"k = {i}", rotation=0, labelpad=30, fontsize=10)
                continue
            
            x = one_pic(p, i, j, l, n, size)  # your data function
            axes[i, j].imshow(x, cmap=cmap, norm=norm)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

            if i == 0:
                axes[i, j].set_title(f"m = {j}", fontsize=10)
            if j == 0:
                axes[i, j].set_ylabel(f"k = {i}", rotation=0, labelpad=30, fontsize=10)

    plt.show()
    
    
    

#Plotting -> Basins of attraction for m=0 and k=1,...,15 + flower region
def CombineFlowers(p,l, n,size):  
    fig, axes = plt.subplots(3, 5, figsize=(15,10),
    gridspec_kw={'wspace': 0.02, 'hspace': 0.05})
    cmap = col(p)[0]
    norm = col(p)[1]
    for idx, k in enumerate(range(1, 16)):
       i = idx // 5  # row (0 or 1)
       j = idx % 5   # column (0 to 4)
       x = one_pic(p,k, 0, l, n,size)
       axes[i, j].imshow(x, cmap=cmap, norm=norm)
       axes[i, j].set_xticks([])
       axes[i, j].set_yticks([])
    plt.tight_layout()
    plt.show()


#Plotting -> Convergence Regions: Flower Region + B_hall + L_dual Pade
def ConvRegions(p,k,m,l,n,size):   # Halley Method for  k=m=1 
    zArray= inpoint(n, size)
    lis = np.zeros((n,n), dtype = int)
    cmap = col(p)[0]
    norm = col(p)[1]
    
    # Convergence Region: L_Dual Pade
    condition2 = np.abs(1 - zArray**(-p)) < 1  
    
    for i in range(n):
        for j in range(n):
           sector =  PadeIter(p,k,m,zArray[j,i],l)
           lis[j,i] = sector
    plt.figure(figsize=(7,7))
    
    # Basins of attraction + flower region
    plt.imshow(lis, extent=[-size,size,-size,size], norm = norm,  cmap=cmap)
    
    # Convergence Region L_dual   
    plt.contour(condition2.astype(float), extent=[-2,2,-2,2],levels=[0.5])
    
    # Convergence Region B_Hall
    theta = np.angle(zArray)
    for k in range(p):

       lower = np.pi * (4*k - 1) / (2*p)
       upper = np.pi * (4*k + 1) / (2*p)

       center = (lower + upper) / 2
       half_width = (upper - lower) / 2
       dtheta = np.angle(np.exp(1j * (theta - center)))
       
       # B_hall condition
       condition3 = np.abs(dtheta) < half_width
       plt.contour(
        condition3.astype(float),
        levels=[0.5],
        extent=[-2, 2, -2, 2],
        colors='black',
        linestyles='--' )
       
    # roots
    roots = np.exp(2j * np.pi * np.arange(p) / p)
    for z in roots:
      plt.plot(
        z.real, 
        z.imag,
        marker='s',
        markersize=6,
        markerfacecolor='none',
        markeredgecolor='black',
        markeredgewidth=0.8,
        linestyle='None')

    # Unit circle
    circle = plt.Circle(
    (0, 0), 1,
    fill=False,
    color='black',
    linewidth=1)
    plt.gca().add_patch(circle)
    plt.show()
    
#Ploting -> Convergence Speed with Brightness without FLower region 
#for k=0,...,4 and m=0,...,4
def CombineHue(p, k, m, l, n, size):
    fig, axes = plt.subplots(k+1, m+1, figsize=(4*(m+1), 4*(k+1)),
    gridspec_kw={'wspace': 0.05, 'hspace': 0.05})
    
    tab10_rgb = np.array(plt.get_cmap('tab10').colors[:p])
    # Convert tab10 colours to HSV
    tab10_hsv = rgb_to_hsv(tab10_rgb)
   
    for i in range(k+1):
        for j in range(m+1):
           if i == 0 and j == 0:    # no convergence for k=m=0
               axes[i, j].set_facecolor("white")
               axes[i, j].set_xticks([])
               axes[i, j].set_yticks([])
               axes[i, j].set_title(f"m = {j}", fontsize=10)
               axes[i, j].set_ylabel(f"k = {i}", rotation=0, labelpad=30, fontsize=10)
               continue
           x, iterat = one_pic_nF(p, i, j, l, n, size)
           hsv = tab10_hsv[x.clip(0, p-1)].copy()
           
           if np.any(x != -1):
               l_max = np.max(iterat[x != -1])                            
               brightness = 1 - 0.95*(iterat / l_max)**0.5
           else:
               brightness = np.ones_like(iterat, dtype=float)
         
           # Assign brightness 
           hsv[..., 2] *= brightness
           colors = hsv_to_rgb(hsv)

           #  -1 points are white (no convergence)
           colors[x == -1] = [1, 1, 1]
           # Plotting
           axes[i, j].imshow(colors, origin='lower', extent=[-size, size, -size, size])
           axes[i, j].set_xticks([])
           axes[i, j].set_yticks([])


    fig.subplots_adjust(left=0.08, right=0.99, wspace=0.1, hspace=0.01)
    plt.show()
    
#Ploting -> Number of Iterations  without FLower region 
#for k=0,...,4 and m=0,...,4

def CombineIter(p, k, m, l, n, size):
    fig, axes = plt.subplots(k+1, m+1,figsize=(4*(m+1), 4*(k+1)),squeeze=False,
        gridspec_kw={'wspace': 0.05, 'hspace': 0.05})
    
    
    for i in range(k+1):
        for j in range(m+1):
            ax = axes[i, j]
            if i == 0 and j == 0:  # no convergence for k=m=0
                ax.set_facecolor('white')
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f'm = {j}', fontsize=10)
                ax.set_ylabel(
                    f'k = {i}', rotation=0,
                    labelpad=30, fontsize=10
                )
                continue

            x, iterat = one_pic_nF(p, i, j, l, n, size)
            iterat_plot = iterat.astype(float).copy()
            iterat_plot[x == -1] = np.nan
            
            
            valid = (x!=-1)
            l_max = np.max(iterat[valid])
            
            bounds = np.r_[0, 1, 3, 5, 8, 10, 15,20, np.arange(40, l_max + 10, 20)]
            bounds = np.unique(bounds)
            cmap = plt.get_cmap('tab10', len(bounds) - 1)
            norm = BoundaryNorm(bounds, cmap.N)


            im = ax.imshow(iterat_plot, extent=[-size, size, -size, size], origin='lower', cmap=cmap, norm=norm)
            ax.set_xticks([])
            ax.set_yticks([])

            if i == 0:
                ax.set_title(f'm = {j}', fontsize=10)

            if j == 0:
                ax.set_ylabel( f'k = {i}', rotation=0,labelpad=30, fontsize=10)
 
            # Colorbar
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label('Number of iterations', fontsize=8)
            cbar.ax.tick_params(labelsize=7)

    fig.subplots_adjust(left=0.08, right=0.99,wspace=0.1, hspace=0.01)
    plt.show()



# ------------------------Calling the Functions------------------
p = 4
k = 4
m = 4
size = 2
l = 100
n = 800



#print(PadePlot(p, k, m, l, n, size))
#print(RecipPadePlot(2, k, m, l, n, size))  # Only for p=2!
#print(CombineBasins(p, k, m, l, n, size))
#print(CombineFlowers(p, l, n, size))  
#print(ConvRegions(p, 1, 1, l, n, size))

#print(CombineIter(p, k, m, l, n, size))
#print(CombineHue(p, k, m, l, n, size))




# PadePlot -> Basin of Attraction + Flower region 
# RecipPadePlot -> Reciprocal Pade iteration for p=2
# CombineBasins -> Basins of Attraction + Flower region for k,m from 0 to 4 for p=4
# CombineFlowers -> Basins of Attraction + Flower region m=0, k =1,...,15 
# ConvRegions -> Basin of Attraction + Flower region + B_hall + L_{dual}
# CombineIter -> Number of iteration for k,m from 0 to 4 
# CombineHue -> Convergence speed with Brightness for k,m from 0 to 4