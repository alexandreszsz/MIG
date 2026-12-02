import numpy as np
alpha = 1.35 #paramètre d'évolution caractéristique de la loi de Gutenberg-Richter.
N0 =400000 #paramètre caractéristique de la sismicité 


def N(L,alph = alpha,N_0 = N0):
    """Cette fonction calcule le nombre de faille à partir de leur longueur."""
    return int(N_0 * L**(-alph))

L_longueurs = [300,1000,3000,10000] #Les tailles de failles possibles

N_longueurs = np.vectorize(N)(L_longueurs)#leurs nombres associés
print(N_longueurs)