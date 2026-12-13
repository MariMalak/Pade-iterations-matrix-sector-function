
import numpy as np
import math
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.colors import rgb_to_hsv, hsv_to_rgb



#---------------------Scalar dual Pade iterations----------------------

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
            
def PadeIter_table(p,k,m,z0,l):  #all z_i for i from 0 to l-1
    Iterate = [z0]
    z = z0
    for i in range(l):
        z = z*pade(p,k,m,1-z**p)
        if abs(z) > 100: 
            return -1
        Iterate.append(z)
    return Iterate     # list with all z_i
   
    


                
#-------------------------------Colors-----------------------

def inpoint(n, size):
    
    l = np.zeros((n,n), dtype=complex)
    xs = np.linspace(-size, size, n)
    ys = np.linspace(-size, size, n)
    for i,x in enumerate(xs):
        for j,y in enumerate(ys):
            z  = complex(x,y)
            l[j,i] = z
    return l

def col(p):
    tab10_rgb = plt.get_cmap('tab10').colors[:p]  # RGB tuples
    tab10_rgba = np.hstack([tab10_rgb, np.ones((p,1))])  # add alpha=1
    colors = np.vstack([
        [1,1,1,1],        # -1 -> white
        tab10_rgba     # 0..p-1 -> tab10
    ])
    cmap = ListedColormap(colors)
    bounds = np.arange(-1.5, p + 0.5, 1)
    norm = BoundaryNorm(bounds, cmap.N)
    return cmap, norm

def one_pic(p, k, m, l, n, size):
    zArray= inpoint(n, size)
    lis = np.zeros((n,n), dtype = int)
    for i in range(n):
        for j in range(n):
           sector =  PadeIter(p,k,m,zArray[j,i],l)
           lis[j,i] = sector
    return lis

#--------------------------------Output with Iter Number------------
def PadeIter_nF(p,k,m,z0,l):  # which unit point z_i converges after l-1 iterations
    roots = [np.exp(2j * np.pi * i / p) for i in range(p)] 
    z = z0
    for i in range(l):
        if abs(z) < 1e-12:
           break
        z = z*pade(p,k,m,1-z**(-p))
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

#--------------------------------All Plots-------------------

#Plotting -> Basins of attraction + L_dual  
def PadePlot_Dual(p,k,m,l,n, size):     # l: num of iter, n: num of initial points
    zArray= inpoint(n, size)
    plt.figure(figsize=(7,7))
    lis = np.zeros((n,n), dtype = int)
    cmap = col(p)[0]
    norm = col(p)[1]
    
    #Region L_dual
    condition2 = np.abs(1 - zArray**(-p)) < 1
    
    for i in range(n):
        for j in range(n):
           sector =  PadeIter(p,k,m,zArray[j,i],l)
           lis[j,i] = sector
    plt.contour(condition2.astype(float), extent=[-size,size,-size,size],levels=[0.5])
    plt.imshow(lis, extent=[-size,size,-size,size], norm = norm,  cmap=cmap)
    plt.show()
    


#Plotting -> Basins of attraction for m=0,...,4 and k=1,...,4 + L_dual    
def CombineBasins_Dual(p, k, m, l, n, size):    
    fig, axes = plt.subplots(k+1, m+1, figsize=(4*(m+1), 4*(k+1)),
    gridspec_kw={'wspace': 0.02, 'hspace': 0.05})
    cmap = col(p)[0]
    norm = col(p)[1]
    zArray= inpoint(n, size)
    condition2 = np.abs(1 - zArray**(-p)) < 1
    for i in range(k+1):
        for j in range(m+1):
            if i == 0 and j == 0:    # no convergence for k=m=0
                axes[i, j].set_facecolor("white")
                axes[i, j].set_xticks([])
                axes[i, j].set_yticks([])
                axes[i, j].set_title(f"m = {j}", fontsize=10)
                axes[i, j].set_ylabel(f"k = {i}", rotation=0, labelpad=30, fontsize=10)
                continue
            x = one_pic(p, i, j, l, n, size) 
            axes[i, j].imshow(x, cmap=cmap, norm=norm,extent=[-size,size,-size,size])
            
            if i+j!= 0:
              axes[i, j].contour(condition2.astype(float), extent=[-size,size,-size,size],levels=[0.5],colors='black')
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

            if i == 0:
                axes[i, j].set_title(f"m = {j}", fontsize=10)
            if j == 0:
                axes[i, j].set_ylabel(f"k = {i}", rotation=0, labelpad=30, fontsize=10)
    plt.show()


#Plotting -> Convergence Regions:  L_Dual, B_Newt, D_newt for  Newton method (0,1)
def ConvRegions_Dual(p,k,m,l,n,size):
    zArray= inpoint(n,size)
    lis = np.zeros((n,n), dtype = int)
    cmap = col(p)[0]
    norm = col(p)[1]
    
    #Condition 
    condition2 = np.abs(1 - zArray**(-p)) < 1  # L_dual Pade
     
    for i in range(n):
        for j in range(n):
           sector =  PadeIter(p,k,m,zArray[j,i],l)
           lis[j,i] = sector
    plt.figure(figsize=(7,7))
    
    # basins of attraction
    plt.imshow(lis, extent=[-size, size, -size, size], norm = norm,  cmap=cmap)
    
    # Convergence Region: L_dual
    plt.contour(condition2.astype(float), extent=[-size, size, -size, size],levels=[0.5])
    
    # Convergence Region: B_Newt
    theta = np.angle(zArray)
    for k in range(p):

       lower = np.pi * (4*k - 1) / (2*p)
       upper = np.pi * (4*k + 1) / (2*p)
       center = (lower + upper) / 2
       half_width = (upper - lower) / 2

       dtheta = np.angle(np.exp(1j * (theta - center)))  #first cond for B_Newt
       
       ray = 2*np.pi*k/p
       dtheta1 = np.angle(np.exp(1j * (theta - ray)) )   #seconf cond for B_Newt
       ray_proof = np.isclose(dtheta1, 0, atol=1e-10)
  
       condition3 = (((np.abs(dtheta) < half_width) & (np.abs(zArray) >= 1))
    | ray_proof)
       
       # D_newt
       lower = np.pi * (8*k - 1) / (4*p)
       upper = np.pi * (8*k + 1) / (4*p)
       center = (lower + upper) / 2
       half_width = (upper - lower) / 2

       dtheta = np.angle(np.exp(1j * (theta - center)))
       
       condition4 = (
    (np.abs(dtheta) < half_width)
    & (np.abs(zArray) >= 1/(2**(1/p)))
    & (np.abs(zArray) <= 1))
       
       
       plt.contour(
        condition3.astype(float),
        levels=[0.5],
        extent=[-size, size, -size, size],
        colors='black',
        linestyles='--' )
              
       plt.contour(
        condition4.astype(float),
        levels=[0.5],
        extent=[-size, size, -size, size],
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
             linestyle='None' )
    plt.show()    
    
#Ploting -> Convergence Speed with Brightness without L_dual 
#for k=0,...,4 and m=0,...,4
def CombineHue_Dual(p, k, m, l, n, size):
    fig, axes = plt.subplots(k+1, m+1, figsize=(4*(m+1), 4*(k+1)),
    gridspec_kw={'wspace': 0.05, 'hspace': 0.05})
    
    tab10_rgb = np.array(plt.get_cmap('tab10').colors[:p])
    # Convert tab10 colours to HSV
    tab10_hsv = rgb_to_hsv(tab10_rgb)
   
    for i in range(k+1):
        for j in range(m+1):
           if i == 0 and j == 0:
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
               brightness = 1 - 0.95 * (iterat / l_max)**0.5
           else:
               brightness = np.ones_like(iterat, dtype=float)
           
          
           hsv[..., 2] *= brightness
           # Convert HSV back to RGB
           colors = hsv_to_rgb(hsv)
           # Non-convergent points are white
           colors[x == -1] = [1, 1, 1]

           axes[i, j].imshow(colors, origin='lower',extent=[-size, size, -size, size])
           axes[i, j].set_xticks([])
           axes[i, j].set_yticks([])

           if i == 0:
                axes[i, j].set_title(f"m = {j}", fontsize=10)
           if j == 0:
                axes[i, j].set_ylabel(f"k = {i}", rotation=0, labelpad=30, fontsize=10)
     

    fig.subplots_adjust(left=0.08, right=0.99, wspace=0.1, hspace=0.01)
    #plt.tight_layout()
    plt.show()

#Plotting -> Basins of attraction for m=0 and k=1,...,15 + L_dual
def CombineK_Dual(p, l, n, size):
    fig, axes = plt.subplots(3, 5, figsize=(15, 10))
    zArray= inpoint(n, size)
    condition2 = np.abs(1 - zArray**(-p)) < 1


    tab10_rgb = np.array(plt.get_cmap('tab10').colors[:p])
    tab10_hsv = rgb_to_hsv(tab10_rgb)

    for idx, k in enumerate(range(1, 16)):

        i = idx // 5
        j = idx % 5

        x, iterat = one_pic_nF(p, k, 0, l, n, size)
        axes[i, j].contour(
          condition2.astype(float),
         extent=[-size,size,-size,size],
          levels=[0.5],
          colors='black')
        axes[i, j].set_xticks([])
        axes[i, j].set_yticks([])
        
        
        hsv = tab10_hsv[x.clip(0, p-1)].copy()
        l_max = np.max(iterat[x != -1])
        brightness = 1 - 0.95 * (iterat / l_max)**0.5
        hsv[..., 2] *= brightness

        colors = hsv_to_rgb(hsv)

        # Non convergent points are white
        colors[x == -1] = [1, 1, 1]

        axes[i, j].imshow(colors, origin='lower', extent=[-size, size, -size, size])
        
 
    fig.subplots_adjust(left=0.08, right=0.99, wspace=0.1, hspace=0.01)
    plt.show()
    

#Ploting -> Number of Iterations  without L_dual
#for k=0,...,4 and m=0,...,4
def CombineIter_Dual(p, k, m, l, n, size):
    fig, axes = plt.subplots(k+1, m+1,figsize=(4*(m+1), 4*(k+1)),squeeze=False, gridspec_kw={'wspace': 0.05, 'hspace': 0.05})
    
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
                    labelpad=30, fontsize=10)
                continue

            x, iterat = one_pic_nF(p, i, j, l, n, size)
            
            # Discard non-convergent points
            iteratPlot = iterat.astype(float).copy()
            iteratPlot[x == -1] = np.nan
            
            valid = (x!=-1)
            l_max = np.max(iterat[valid])
            bounds = np.r_[0, 1, 3, 5, 8, 10, 15,20, np.arange(40, l_max + 10, 20)]
            bounds = np.unique(bounds)
            cmap = plt.get_cmap('tab10', len(bounds) - 1)
            norm = BoundaryNorm(bounds, cmap.N)


            im = ax.imshow(iteratPlot, extent=[-size, size, -size, size], origin='lower', cmap=cmap, norm=norm)
            ax.set_xticks([])
            ax.set_yticks([])

            if i == 0:
                ax.set_title(f'm = {j}', fontsize=10)

            if j == 0:
                ax.set_ylabel(f'k = {i}', rotation=0, labelpad=30, fontsize=10)
                
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label('Number of iterations', fontsize=8)
            cbar.ax.tick_params(labelsize=7)

    fig.subplots_adjust(left=0.08, right=0.99, wspace=0.1, hspace=0.01)
    plt.show()
    
    
    
# ------------------------Calling the Functions------------------
p = 4
k = 4
m = 4
size = 2
l = 10
n = 80



#print(PadePlot_Dual(p, k, m, l, n, size))
#print(CombineBasins_Dual(p, k, m, l, n, size))
#print(CombineK_Dual(p, l, n, size))  
#print(ConvRegions_Dual(p, k, m, l, n, size))

#print(CombineIter_Dual(p, k, m, l, n, size))
#print(CombineHue_Dual(p, k, m, l, n, size))




# PadePlot -> Basin of Attraction + L_dual
# CombineBasins -> Basins of Attraction +L_dual for k,m from 0 to 4 for p=4
# CombineFlowers -> Basins of Attraction + L_dual m=0, k =1,...,15 
# ConvRegions -> Basin of Attraction + L_dual+ B_Newt + B_Newt
# CombineIter -> Number of iteration for k,m from 0 to 4 
# CombineHue -> Convergence speed with Brightness for k,m from 0 to 4



