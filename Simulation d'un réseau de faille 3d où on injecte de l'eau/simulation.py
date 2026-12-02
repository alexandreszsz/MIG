# --------------------------------------
#Tout d'abord, prenons un réseau de failles aléatoires.
# --------------------------------------
# ---------------------------------------------------------------------
# 1.Définition du Volume d'espace 
# ---------------------------------------------------------------------
import numpy as np

dx, dy, dz = 0.001 , 0.001 , 0.001 #paramètres infinitésimaux (précision spatiale entre deux cases d'un tableau)
n = 1000000 # Nombre de colonne d'un tableau 
 

X , Y , Z = n*dx , n*dy, n*dz #Dimensions du volume

Volume = X*Y*Z #Calcul du volume occupé

#L'espace est donc [0,X]x[0,Y]x[0,Z]

# ---------------------------------------------------------------------
# 2.Tirage au sort du nombre de failles
# ---------------------------------------------------------------------

"""Ici on s'appuie sur la loi de Gutenberg-Richter qui donne la proportion
de séismes selon leur magnitude, et sur la loi liant magnitude d'un séisme
et longueur de la faille qui a cédé, pour en déduire la nombre(et donc la 
proportion de faille) selon leur longueur. """

alpha = 1.35 #paramètre d'évolution caractéristique de la loi de Gutenberg-Richter.
N0 =4000 #paramètre caractéristique de la sismicité 


def N(L,alph = alpha,N_0 = N0):
    """Cette fonction calcule le nombre de faille à partir de leur longueur."""
    return int(N_0 * L**(-alph))

L_longueurs = [5,10,30,100] #Les tailles de failles possibles

N_longueurs = np.vectorize(N)(L_longueurs)#leurs nombres associés

# ---------------------------------------------------------------------
# 3.Tirage au sort de la position et de l'orientation des failles
# ---------------------------------------------------------------------
import random as rd
def tirage(L):
    n = 1000000 # Nombre de colonne d'un tableau 
    """Cette fonction renvoie aléatoirement une position dans le cube de volume
    et une orientation sous la forme d'un triplet (x,y,z) et d'un vecteur normal et de la longueur."""
    x , y , z = rd.randint(0,n)*dx , rd.randint(0,n)*dy , rd.randint(0,n)*dz
    nx,ny,nz = (rd.random()*2-1),(rd.random()*2-1),(rd.random()*2-1)
    nx,ny,nz=nx/np.sqrt(nx**2+ny**2+nz**2),ny/np.sqrt(nx**2+ny**2+nz**2),nz/np.sqrt(nx**2+ny**2+nz**2)
    return [L,x,y,z,nx,ny,nz]

L_faille =[]
for i in range(len(L_longueurs)):
    for j in range(N_longueurs[i]):
        L_faille.append(tirage(L_longueurs[i]))

faults = np.array(L_faille)



# --------------------------------------------------------------------
#Ensuite, injectons de l'eau
# --------------------------------------------------------------------
"""Ce code sert à construire la fonction qui va coder la matrice de contrainte en fonction de l'espace et du temps."""


#-------------------------------------#
#Définitions des constantes
#-------------------------------------#

Q = 0.04 #Le débit volumique d'injection de fluide

lambdaa = 16E9 #coefficient de Lamé drainé

lambdaa_u = 37E9 #coefficient de Lamé non drainé

mu = 16E9 #Module de cisaillement

D = 0.1 #diffusivité hydraulique

alpha = 0.8 #coefficient de Biot

#-------------------------------------#
#Définitions de fonctions utiles
#-------------------------------------#
import numpy as np
import scipy as sp

def erfc(x):
    #Définition de la fonction erfc
    res,_ = sp.integrate.quad(lambda y : np.exp(-y**2),x,np.inf)
    return (2/np.sqrt(np.pi))*res

def g(x):
    #Définition de la fonction g
    res,_=sp.integrate.quad(lambda y : np.exp(-y**2),0,x/2)
    return res*(2/np.pi) - (x/np.pi)*np.exp(-x**2/4)

def delta(i,j):
    #Symbole de Kronecker
    if i==j:
        return 1
    else:
        return 0

def fun_sigma_prim(r,t):
    """Calcul de la matrice de contrainte en tout point de l'espace-temps."""
    norme_r = np.sqrt(r[0]**2 + r[1]**2 + r[2]**2)
    temps=t
    while type(temps)==np.ndarray:
        temps=temps[0]
    xi = norme_r/(np.sqrt(D * temps)+1E-10)
    sigma = np.zeros((3,3))
    a=erfc(xi/2)
    b=a-(xi/np.sqrt(np.pi))*np.exp((-xi**2)/4)
    for i in range(3):
        for j in range(3):
            #grosse formule bourrine de calcul de la matrice de contrainte
            sigma[i,j] = - (Q*mu*(lambdaa_u-lambdaa))/(4*np.pi*D*norme_r*alpha*(lambdaa_u + 2*mu)) * (delta(i,j)*(a-2*b/(xi**2)) + r[i]*r[j]/norme_r**2 *(a+6*b/(xi**2)))
    return sigma

def fun_sigma_normale(sigma,n):
    """Retourne la contrainte normale à partir d'une contrainte sigma et d'un vecteur normal n."""
    return np.dot(np.dot(sigma,n),n)


#Définition du point d'injection

Point_injection = [X/2,Y/2,Z/2]
L_seismes =[]

for faille in faults:
    
    import numpy as np
    import matplotlib.pyplot as plt

    # =========================================================================
    # 1. STRUCTURES DE DONNÉES (CONTENEURS)
    # =========================================================================
    class ParamMecDim:
        """Regroupe les paramètres mécaniques réels (dimensionnés, unités SI)."""
        pass

    class NdParamMec:
        """Regroupe les paramètres mécaniques adimensionnés utilisés par le solveur."""
        pass

    class ParamComp:
        """Regroupe les paramètres numériques du solveur."""
        pass

    class PressionFunction:
        "Regroupe les paramètres de la fonction pression"
        def __init__(self,nom):
            self.nom=nom

    # =========================================================================
    # 2. PARAMÈTRES PHYSIQUES DIMENSIONNÉS ET ADIMENSIONNEMENT EXPLICITE
    # =========================================================================
    # A. Paramètres réels de la faille et de la croûte terrestre (unités SI)
    pd = ParamMecDim()
    L,x,y,z,nx,ny,nz = faille
    pos=x,y,z
    n=nx,ny,nz
    r = [x-Point_injection[0],y-Point_injection[1],z-Point_injection[2]]
    pd.a = 0.005          # Paramètre d'effet direct de la loi Rate-and-State (sans unité)
    pd.b = 0.010          # Paramètre d'évolution d'état de la loi Rate-and-State (sans unité)
    pd.dc = 2.0e-3        # Distance critique de glissement : 2 mm (m)
    pd.mu = 27.0e9        # Module de cisaillement de la roche : 27 GPa (Pa)
    pd.rho = 3000.0       # Masse volumique de la roche (kg/m^3)
    pd.sigma0 = fun_sigma_normale(fun_sigma_prim(r,0),n) + pd.rho * 9.81 * z + 1E5      # Contrainte normale effective sur la faille : 45 MPa (Pa)
    pd.Vp = 1.0e-9        # Vitesse de chargement tectonique : ~3,15 cm/an (m/s)
    pd.f0 = 0.6           # Coefficient de frottement de référence (-)
    pd.L = L          # Dimension caractéristique du patch de faille : 300 m (m) forme une faille
    #pd.L = 230.0          #asismique


    # Grandeurs intermédiaires dimensionnées déduites des constantes élastiques
    pd.beta = np.sqrt(pd.mu / pd.rho)     # Célérité des ondes S : 3000 m/s (m/s)
    pd.eta_dim = pd.mu / (2.0 * pd.beta)  # Amortissement radiatif dimensionné : 4.5e6 Pa.s/m
    pd.k_dim = pd.mu / pd.L               # Raideur élastique effective par unité de surface : 9.0e7 Pa/m

    # B. Calcul explicite des paramètres adimensionnés (identiques au script original)
    pnd = NdParamMec()
    pnd.alpha = pd.a / pd.b                                   # alpha = a / b = 0.5 (< 1 : affaiblissant avec la vitesse)
    pnd.eta0 = (pd.eta_dim * pd.Vp) / (pd.b * pd.sigma0)    # eta_adim = (mu * Vp) / (2 * beta * b * sigma0) = 1.0e-8
    pnd.k0 = (pd.k_dim * pd.dc) / (pd.b * pd.sigma0)        # kappa = (k_dim * dc) / (b * sigma0) = 0.4 (< 1 - alpha = 0.5)
    pnd.beta=pd.f0/pd.b

    # Affichage de contrôle dans la console
    print(f"Paramètres adimensionnés : a = {pnd.alpha}, eta = {pnd.eta0:.1e}, k = {pnd.k0}")

    # C. Paramètres de calcul pour l'intégration temporelle
    pc = ParamComp()
    pc.tol = 1.0E-10       # Tolérance d'erreur locale maximale autorisée
    pc.nitrkmax = 30       # Nombre max de tentatives pour ajuster le pas de temps
    pc.nitmax = 2200      # Nombre total d'itérations temporelles de la simulation
    pc.hmin = 1.0E-12      # Pas de temps minimal autorisé (pendant les séismes)
    pc.hmax = 1.0E10       # Pas de temps maximal autorisé (pendant les phases lentes)
    pc.safe = 0.8          # Facteur de sécurité pour le recalcul du pas de temps
    from scipy import optimize as opt

    
    def fun_contrainte(t:float):
        #Le temps pris en compte est le temps adimensionné, et renvoie la contrainte adimensionné et sa dérivée.
        contrainte = (fun_sigma_prim(r,t*pd.Vp/pd.dc) + pd.rho * 9.81 * z + 1E5)/pd.sigma0
        contrainte_normale = fun_sigma_normale(contrainte,n)
        return contrainte_normale

    def fun_sigma(t):
        contrainte = fun_contrainte(t)
        dcontrainte = opt.approx_fprime(t,fun_contrainte,1E-3)
        return contrainte, dcontrainte[0]
    # =========================================================================
    # 3. CONDITIONS INITIALES
    # =========================================================================
    v = 1.1        # Vitesse initiale adimensionnée V / Vp (soit V_init = 1e-10 m/s, patin freiné)
    th = 1.0 / v   # Variable d'état initiale adimensionnée theta / (dc / Vp)
    t = 0.0        # Temps initial adimensionné t / (dc / Vp)
    h = 0.001      # Pas de temps initial adimensionné

    # Passage en variables logarithmiques (garantit v > 0 et th > 0, stabilise le calcul)
    phi = np.log(v)   # phi = ln(v)
    nu = np.log(th)   # nu = ln(th)



    # =========================================================================
    # 4. ÉQUATIONS DIFFÉRENTIELLES DU MODÈLE (RATE-AND-STATE)
    # =========================================================================
    def frns(t,phi, nu,pnd,pd):
        """Calcule d(phi)/dt : équilibre mécanique quasi-dynamique du patin-ressort."""
        #On commence par calculer sigma la contrainte
        sigma,dsigma=fun_sigma(t)
        F = -pnd.k0 * (np.exp(phi) - 1) + (np.exp(phi) - np.exp(-nu))*sigma-(pnd.beta+pnd.alpha*phi+nu)*dsigma
        F = F / (pnd.alpha*sigma + pnd.eta0 * np.exp(phi))
        return F

    def grns(phi, nu):
        """Calcule d(nu)/dt : loi d'évolution de l'état (loi de vieillissement de Dieterich)."""
        return np.exp(-nu) - np.exp(phi)


    def rkf(t, phi, nu, h, pnd, pc, pd): #où PF=PressionFunction
        """Intégrateur RKF45"""
        # Nœuds temporels de Butcher (indispensables car frns dépend de t)
        a2, a3, a4, a5, a6 = 1/4, 3/8, 12/13, 1.0, 1/2

        # Coefficients internes de Butcher
        c21 = 1/4
        c31, c32 = 3/32, 9/32
        c41, c42, c43 = 1932/2197, -7200/2197, 7296/2197
        c51, c52, c53, c54 = 439/216, -8, 3680/513, -845/4104
        c61, c62, c63, c64, c65 = -8/27, 2, -3544/2565, 1859/4104, -11/40

        # Poids d'erreur et de mise à jour
        r1, r3, r4, r5, r6 = 1/360, -128/4275, -2197/75240, 1/50, 2/55
        c1, c3, c4, c5, c6 = 25/216, 1408/2565, 2197/4104, -1/5, 2/55

        passtep = 0
        iterrk = 0

        h_old=h
        while passtep == 0 and iterrk <= pc.nitrkmax:
            iterrk += 1

            k1 = h * frns(t, phi, nu, pnd, pd)
            l1 = h * grns(phi, nu)

            k2 = h * frns(t + a2*h, phi + c21*k1, nu + c21*l1, pnd, pd)
            l2 = h * grns(phi + c21*k1, nu + c21*l1)

            dphi, dnu = c31*k1 + c32*k2, c31*l1 + c32*l2
            k3 = h * frns(t + a3*h, phi + dphi, nu + dnu, pnd, pd)
            l3 = h * grns(phi + dphi, nu + dnu)

            dphi, dnu = c41*k1 + c42*k2 + c43*k3, c41*l1 + c42*l2 + c43*l3
            k4 = h * frns(t + a4*h, phi + dphi, nu + dnu, pnd, pd)
            l4 = h * grns(phi + dphi, nu + dnu)

            dphi, dnu = c51*k1 + c52*k2 + c53*k3 + c54*k4, c51*l1 + c52*l2 + c53*l3 + c54*l4
            k5 = h * frns(t + a5*h, phi + dphi, nu + dnu, pnd, pd)
            l5 = h * grns(phi + dphi, nu + dnu)

            dphi, dnu = (c61*k1 + c62*k2 + c63*k3 + c64*k4 + c65*k5,
                        c61*l1 + c62*l2 + c63*l3 + c64*l4 + c65*l5)
            k6 = h * frns(t + a6*h, phi + dphi, nu + dnu, pnd, pd)
            l6 = h * grns(phi + dphi, nu + dnu)

            err = (r1*np.array([k1, l1]) + r3*np.array([k3, l3]) +
                r4*np.array([k4, l4]) + r5*np.array([k5, l5]) + r6*np.array([k6, l6]))
            errmax = np.max(np.abs(err))
            h_old=h
            if 0 <= errmax <= pc.tol:
                passtep = 1
                phi += c1*k1 + c3*k3 + c4*k4 + c5*k5 + c6*k6
                nu += c1*l1 + c3*l3 + c4*l4 + c5*l5 + c6*l6
                if errmax > 0:
                    h = min(pc.safe * h * ((pc.tol / errmax) ** 0.25), pc.hmax)
            else :
                if errmax > pc.tol:
                    h = max(pc.safe * h * ((pc.tol / errmax) ** 0.25), pc.hmin)
                else:
                    h=pc.hmin
        return phi, nu, h,h_old




    # =========================================================================
    # 6. BOUCLE PRINCIPALE DE SIMULATION
    # =========================================================================
    T = np.array([t])
    Phi = np.array([phi])
    Nu = np.array([nu])

    #sigma0=45.0e6
    pas=[0]
    
    def redim_h(t,h, function=None):
        # 1. Atterrir exactement sur step.t0 sans le dépasser d'un grand pas
        if function!=None:
            if t < function.t0 < t + h:
                return function.t0 - t
            # 2. Pendant la rampe, imposer au moins 20 points pour échantillonner la variation
            elif function.nom=="Step" and function.t0 <= t < function.t0 + function.tau:
                return min(h, function.tau / 50.0)
        return h
    for iter in range(0, pc.nitmax, 1):
        h=redim_h(t,h)
        i+=1
        phi, nu, h, vrai_pas = rkf(t,phi, nu, h, pnd,pc,pd)
        t += vrai_pas
        pas.append(vrai_pas)
        T = np.append(T, [t])
        Phi = np.append(Phi, [phi])
        Nu = np.append(Nu, [nu])

    #Redimmensionnement :

    Temps = T * (pd.dc / pd.Vp) / (365.25 * 86400)
    Vitesse = pd.Vp*np.exp(Phi)
    Theta = (pd.dc/pd.Vp) *np.exp(Nu)

    #Repérons maintenant un évènement sismique
    Temps_seismes = []
    Vitesse_seismes = []
    for i in range(1,len(Vitesse)-1):
        if Vitesse[i]>Vitesse[i-1] and Vitesse[i]>Vitesse[i+1] and Vitesse[i]>(1.01*pd.Vp):
            #Dans le cas d'un maximum de vitesse où la vitesse dépasse 100 micron par seconde
            M=4.1+1.4*np.log(L/100)
            L_seismes.append([Temps[i],Vitesse[i],pos,L,M])
            Temps_seismes.append(Temps[i])
            Vitesse_seismes.append(Vitesse[i])
            #On enregistre l'évènement du séisme, repéré par une vitesse, un instant, la longueur de la faille L qui a bougé, et la position de la faille qui a bougé.

print(L_seismes)


#Enregistrement des résultats

import pandas as pda
donnees = L_seismes

colonnes = ["Instant","Vitesse","Position","Longueur","Magnitude"]

df = pda.DataFrame(donnees,columns=colonnes)

fichier_sortie="Sismicité.xlsx"

df.to_excel(fichier_sortie,index=False, engine="openpyxl")

# =========================================================================
# 7. VISUALISATION DES RÉSULTATS
# =========================================================================
# Tracé en variables adimensionnées (identique au script original)
import matplotlib.pyplot as plt
plt.plot(Temps_seismes,Vitesse_seismes,'-+k')
plt.show()
plt.plot()
plt.plot(T, np.log10(np.exp(Phi)), '-+k')
plt.xlabel("Temps adimensionné t / (dc / Vp)")
plt.ylabel("log10(V / Vp)")
plt.title("Cycles sismiques (Modèle patin-ressort)")
plt.show()
plt.plot()
# Pour afficher en unités réelles (années et m/s), décommenter ci-dessous :
T_annees = T * (pd.dc / pd.Vp) / (365.25 * 86400)
V_reel = np.exp(Phi) * pd.Vp
plt.plot(T_annees, V_reel, '-+k')
plt.xlabel("Temps (années)")
plt.ylabel("Vitesse en m/s")
plt.show()





