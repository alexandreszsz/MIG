#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Couplage injection -> contraintes poroelastiques (Goebel et al., 2017, eq. 9)
-> pression stockee dans une faille -> friction Rate-and-State.

ATTENTION : modele exploratoire 2D, homogene et isotrope. Les parametres
hydrauliques de la faille doivent etre calibres sur des donnees de terrain.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import exp1  # E1(u) = integral_u^inf exp(-s)/s ds


# =============================================================================
# 1. CONTENEURS
# =============================================================================

class ParamMecDim:
    pass


class NdParamMec:
    pass


class ParamComp:
    pass


# =============================================================================
# 2. PARAMETRES PHYSIQUES
# =============================================================================

pd = ParamMecDim()

# --- Friction Rate-and-State ---
pd.a = 0.005
pd.b_fric = 0.010
pd.dc = 2.0e-3                 # m
pd.sigma0 = 45.0e6             # Pa, contrainte normale effective initiale
pd.G = 27.0e9                  # Pa, module de cisaillement utilise par le RS
pd.rho_rock = 3000.0           # kg/m3
pd.Vp = 1.0e-9                 # m/s
pd.f0 = 0.6
pd.L = 300.0                   # m, longueur du patch de faille

# --- Milieu poroelastique de l'equation (9) ---
pd.Qinj = 0.04                 # m3/s, debit injecte apres le demarrage
pd.injection_t0_nd = 400.0     # temps adimensionne de debut (t_nd = t_phys*Vp/dc)
pd.reservoir_thickness = 1000.0  # b, m
pd.lambda_drained = 16.0e9     # lambda, Pa
pd.G_poro = 16.0e9             # G de l'equation (9), Pa
pd.biot = 0.8                  # coefficient de Biot du reservoir
pd.viscosity = 1.0e-3          # Pa.s
pd.diffusivity = 0.1           # m2/s
pd.permeability = 1.0e-14      # m2 (a calibrer / verifier avec D et stockage)

# Position de la source (m) et geometrie de la faille.
# La faille est ici une ligne y = fault_y ; x est la coordonnee le long de la faille.
pd.source_x = 0.0
pd.source_y = 0.0
pd.fault_y = 1000.0

# Normale unitaire a la faille dans le plan de calcul (x,y).
pd.fault_normal = np.array([0.0, 1.0])

# --- Modele hydraulique de stockage dans la faille ---
pd.fault_coupling = 0.02       # fraction du debit d'injection alimentant la faille (-)
pd.fault_compliance = 8.0e-3    # Cf, m3/Pa ; valeur illustrative (donne ~5 MPa au palier)
pd.fault_leak_time = 5.0e7     # s ; temps caracteristique de fuite hors de la faille
pd.alpha_fault = 0.8           # coefficient de Biot effectif dans la faille

# Convention de signe :
# Eq. (9) est calculee dans la convention tensorielle usuelle (traction positive).
# Le solveur RS ci-dessous utilise sigma_n positive en compression.
# On convertit donc la composante normale par le signe -1.
pd.eq9_to_compression_sign = -1.0

# --- Parametres dimensionnes derives ---
pd.beta_wave = np.sqrt(pd.G / pd.rho_rock)
pd.eta_dim = pd.G / (2.0 * pd.beta_wave)


# =============================================================================
# 3. PARAMETRES NUMERIQUES ET ADIMENSIONNEMENT RATE-AND-STATE
# =============================================================================

pc = ParamComp()
pc.tol = 1.0e-7
pc.nitrkmax = 40
pc.nitmax = 10000
pc.hmin = 1.0e-12
pc.hmax = 1.0e5
pc.safe = 0.8
pc.n = 128
pc.dx = 0.2                  # coordonnee de faille adimensionnee, comme dans le script initial

pnd = NdParamMec()
pnd.a = np.full(pc.n, pd.a / pd.b_fric)
pnd.b = np.ones(pc.n)
pnd.alpha = pd.a / pd.b_fric
pnd.eta0 = pd.eta_dim * pd.Vp / (pd.b_fric * pd.sigma0)
pnd.h = 10.0 * pc.n * pc.dx

# Temps physique : t_phys = t_nd * dc / Vp
TIME_SCALE = pd.dc / pd.Vp  # secondes par unite de temps adimensionnee

# Coordonnees physiques le long de la faille.
# Le pas pc.dx est interprete ici comme une fraction de L/2.
x_nd = np.arange(-0.5 * pc.n * pc.dx, 0.5 * pc.n * pc.dx, pc.dx)
x_fault_m = x_nd * (pd.L / (0.5 * pc.n * pc.dx))
y_fault_m = np.full(pc.n, pd.fault_y)


# =============================================================================
# 4. FONCTIONS HYDRAULIQUES ET POROELASTIQUES
# =============================================================================

def injection_rate(t_nd):
    """Debit d'injection Q(t), en m3/s. Echelon constant apres t0."""
    return pd.Qinj if t_nd >= pd.injection_t0_nd else 0.0


def eq9_line_source_stress(t_nd):
    """
    Tenseur de contrainte poroelastique de l'equation (9), source lineaire 2D
    en deformation plane.

    Retour : tableau (pc.n, 2, 2), en Pa, aux points de la faille.

    Equation utilisee :
      sigma_mn = - Q alpha eta G / [4 pi b k (lambda + 2G)]
                 * { [delta_mn - 2 x_m x_n/r^2] * (1-exp(-u))/u
                     - delta_mn E1(u) }

      u = r^2/(4 D t), E1(u) = exp1(u).

    Pour l'instant Q(t) est un echelon de debit constant : la solution de
    l'equation (9) est donc evaluee au temps ecoule depuis le demarrage.
    Pour un debit variable, il faudra convoluer la reponse echelon avec dQ/dt
    (theoreme de convolution de l'article, eq. 6).
    """
    stress = np.zeros((pc.n, 2, 2), dtype=float)
    if t_nd <= pd.injection_t0_nd:
        return stress

    Q = injection_rate(t_nd)
    if Q == 0.0:
        return stress

    t_elapsed_s = (t_nd - pd.injection_t0_nd) * TIME_SCALE
    dx = x_fault_m - pd.source_x
    dy = y_fault_m - pd.source_y
    r2 = dx**2 + dy**2
    r = np.sqrt(r2)

    # Eviter la singularite de la source ; ici la faille est a distance finie.
    r_safe = np.maximum(r, 1.0e-6)
    u = r_safe**2 / (4.0 * pd.diffusivity * max(t_elapsed_s, 1.0e-12))
    u_safe = np.maximum(u, 1.0e-12)

    # (1-exp(-u))/u, calcule de maniere stable pour les petits u.
    term_time = -np.expm1(-u_safe) / u_safe
    W = exp1(u_safe)  # fonction puits E1(u), appelee W(u) dans l'article

    prefactor = (
        -Q * pd.biot * pd.viscosity * pd.G_poro
        / (4.0 * np.pi * pd.reservoir_thickness * pd.permeability
           * (pd.lambda_drained + 2.0 * pd.G_poro))
    )

    unit = np.eye(2)
    for j in range(pc.n):
        radial = np.array([dx[j], dy[j]]) / r_safe[j]
        projector = np.outer(radial, radial)
        bracket = (unit - 2.0 * projector) * term_time[j] - unit * W[j]
        stress[j] = prefactor * bracket

    return stress


def fault_pressure_rhs(Pf, t_nd):
    """
    Bilan de stockage dans la faille :
       Cf dPf/dt = f_couplage Qinj - (Pf - Pext)/tau_fuite * Cf

    Equivalent :
       dPf/dt = f_couplage Qinj/Cf - (Pf - Pext)/tau_fuite.

    Pf est une surpression en Pa ; le temps est converti en secondes.
    """
    Q_to_fault = pd.fault_coupling * injection_rate(t_nd)
    return Q_to_fault / pd.fault_compliance - Pf / pd.fault_leak_time


def integrate_fault_pressure(t_nd):
    """
    Solution analytique du modele de stockage pour un debit constant en echelon.
    Retourne la surpression Pf(t) en Pa.
    """
    if t_nd <= pd.injection_t0_nd:
        return 0.0
    elapsed = (t_nd - pd.injection_t0_nd) * TIME_SCALE
    tau = pd.fault_leak_time
    steady_pressure = (
        pd.fault_coupling * pd.Qinj * tau / pd.fault_compliance
    )
    return steady_pressure * (1.0 - np.exp(-elapsed / tau))


def stress_components_on_fault(t_nd):
    """Retourne sigma_nn poroelastique en compression positive, en Pa."""
    tensor = eq9_line_source_stress(t_nd)
    n = pd.fault_normal / np.linalg.norm(pd.fault_normal)
    sigma_nn_tension_positive = np.einsum("i,nij,j->n", n, tensor, n)
    sigma_nn_compression_positive = (
        pd.eq9_to_compression_sign * sigma_nn_tension_positive
    )
    return sigma_nn_compression_positive


def effective_normal_stress(t_nd):
    """
    Contrainte normale effective positive en compression :
      sigma_eff = sigma0 + delta_sigma_nn_poro - alpha_f * delta_Pf.
    """
    delta_sigma_nn = stress_components_on_fault(t_nd)
    delta_pf = integrate_fault_pressure(t_nd)
    sigma_eff = (
        pd.sigma0 + delta_sigma_nn - pd.alpha_fault * delta_pf
    )
    return sigma_eff, delta_sigma_nn, delta_pf


# =============================================================================
# 5. CHARGEMENT EN CONTRAINTE NORMALE ET CISAILLEMENT POUR RATE-AND-STATE
# =============================================================================

def fun_sigma_n(t_nd, pd, pc):
    """Contrainte normale effective adimensionnee et sa derivee temporelle."""
    sigma_eff, _, _ = effective_normal_stress(t_nd)
    # Derivee numerique en temps adimensionne, pour le terme de chargement RS.
    dt = max(1.0e-5, 1.0e-6 * max(abs(t_nd), 1.0))
    sigma_plus = effective_normal_stress(t_nd + dt)[0]
    sigma_minus = effective_normal_stress(max(0.0, t_nd - dt))[0]
    dsigma_dt = (sigma_plus - sigma_minus) / (
        (t_nd + dt) - max(0.0, t_nd - dt)
    )
    return sigma_eff / pd.sigma0, dsigma_dt / pd.sigma0


def fun_tau(t_nd, pd, pc):
    """Pas de chargement cisaillement supplementaire dans cette version."""
    return np.zeros(pc.n), np.zeros(pc.n)


# =============================================================================
# 6. OPERATEUR ELASTIQUE ET EQUATIONS RATE-AND-STATE
# =============================================================================

def gthilb(phi, pnd, pc):
    F = np.fft.fft(np.exp(phi))
    k = np.fft.fftfreq(pc.n, pc.dx)
    inz = np.where(np.abs(k) > 0)
    iz = np.where(k == 0)
    F[iz] = 0.0
    kh = np.abs(2.0 * np.pi * k[inz])
    F[inz] = kh * (
        (1.0 + np.exp(-4.0 * pnd.h * kh))
        / (1.0 - np.exp(-4.0 * pnd.h * kh))
    ) * F[inz]
    return np.fft.ifft(F).real


def frns(t, phi, nu, pnd, pd, pc):
    sigma_n, dsigma_n = fun_sigma_n(t, pd, pc)
    tau, taup = fun_tau(t, pd, pc)
    gth = gthilb(phi, pnd, pc)

    # Loi RS sous la forme du script initial.
    F = (
        -0.5 * gth
        - (np.exp(phi) - 1.0) / pnd.h
        + taup
        + pnd.b * (np.exp(phi) - np.exp(-nu)) * sigma_n
        - dsigma_n * (pnd.a * pnd.alpha * phi + pnd.b * nu)
    )
    denominator = pnd.alpha * pnd.a * sigma_n + pnd.eta0 * np.exp(phi)
    return F / denominator


def grns(phi, nu):
    """Loi d'evolution de l'etat (aging law)."""
    return np.exp(-nu) - np.exp(phi)


# =============================================================================
# 7. INTEGRATEUR RKF45
# =============================================================================

def rkf(t, phi, nu, h, pnd, pc, pd):
    a2, a3, a4, a5, a6 = 1/4, 3/8, 12/13, 1.0, 1/2
    c21 = 1/4
    c31, c32 = 3/32, 9/32
    c41, c42, c43 = 1932/2197, -7200/2197, 7296/2197
    c51, c52, c53, c54 = 439/216, -8, 3680/513, -845/4104
    c61, c62, c63, c64, c65 = -8/27, 2, -3544/2565, 1859/4104, -11/40

    r1, r3, r4, r5, r6 = 1/360, -128/4275, -2197/75240, 1/50, 2/55
    c1, c3, c4, c5, c6 = 25/216, 1408/2565, 2197/4104, -1/5, 2/55

    h_old = h
    for _ in range(pc.nitrkmax + 1):
        k1 = h * frns(t, phi, nu, pnd, pd, pc)
        l1 = h * grns(phi, nu)

        k2 = h * frns(t + a2*h, phi + c21*k1, nu + c21*l1, pnd, pd, pc)
        l2 = h * grns(phi + c21*k1, nu + c21*l1)

        dphi, dnu = c31*k1 + c32*k2, c31*l1 + c32*l2
        k3 = h * frns(t + a3*h, phi + dphi, nu + dnu, pnd, pd, pc)
        l3 = h * grns(phi + dphi, nu + dnu)

        dphi, dnu = c41*k1 + c42*k2 + c43*k3, c41*l1 + c42*l2 + c43*l3
        k4 = h * frns(t + a4*h, phi + dphi, nu + dnu, pnd, pd, pc)
        l4 = h * grns(phi + dphi, nu + dnu)

        dphi, dnu = c51*k1 + c52*k2 + c53*k3 + c54*k4, c51*l1 + c52*l2 + c53*l3 + c54*l4
        k5 = h * frns(t + a5*h, phi + dphi, nu + dnu, pnd, pd, pc)
        l5 = h * grns(phi + dphi, nu + dnu)

        dphi = c61*k1 + c62*k2 + c63*k3 + c64*k4 + c65*k5
        dnu = c61*l1 + c62*l2 + c63*l3 + c64*l4 + c65*l5
        k6 = h * frns(t + a6*h, phi + dphi, nu + dnu, pnd, pd, pc)
        l6 = h * grns(phi + dphi, nu + dnu)

        err = (
            r1*np.array([k1, l1]) + r3*np.array([k3, l3])
            + r4*np.array([k4, l4]) + r5*np.array([k5, l5])
            + r6*np.array([k6, l6])
        )
        errmax = np.max(np.abs(err))
        h_old = h

        if errmax <= pc.tol:
            phi = phi + c1*k1 + c3*k3 + c4*k4 + c5*k5 + c6*k6
            nu = nu + c1*l1 + c3*l3 + c4*l4 + c5*l5 + c6*l6
            if errmax > 0.0:
                h = min(pc.safe*h*(pc.tol/errmax)**0.25, pc.hmax)
            return phi, nu, h, h_old

        h = max(pc.safe*h*(pc.tol/errmax)**0.25, pc.hmin)

    raise RuntimeError("RKF45 : nombre maximal de tentatives depasse.")


# =============================================================================
# 8. CONDITIONS INITIALES ET SIMULATION
# =============================================================================

v0 = 1.0
th0 = 1.0 / v0
t = 0.0
h = 0.001

x = x_nd.copy()
iasp = np.where(np.abs(x) < 5.0)[0]

phi = np.zeros(pc.n) + np.log(v0)
nu = np.zeros(pc.n) + np.log(th0)
phi[iasp] = np.log(0.001)

T = [t]
Phi = [phi.copy()]
Nu = [nu.copy()]
Sigma_eff_hist = [effective_normal_stress(t)[0].copy()]
Sigma_poro_hist = [effective_normal_stress(t)[1].copy()]
Pf_hist = [effective_normal_stress(t)[2]]

for iteration in range(pc.nitmax):
    # Forcer un point exactement au debut de l'injection.
    if t < pd.injection_t0_nd < t + h:
        h = pd.injection_t0_nd - t

    phi, nu, h, accepted_h = rkf(t, phi, nu, h, pnd, pc, pd)
    t += accepted_h

    T.append(t)
    Phi.append(phi.copy())
    Nu.append(nu.copy())

    sigma_eff, sigma_poro, pf = effective_normal_stress(t)
    Sigma_eff_hist.append(sigma_eff.copy())
    Sigma_poro_hist.append(sigma_poro.copy())
    Pf_hist.append(pf)

    if iteration % 500 == 0:
        print(
            f"iteration {iteration}/{pc.nitmax} | "
            f"t_nd={t:.4g} | Vmax/Vp={np.exp(np.max(phi)):.4g} | "
            f"Pf={pf/1e6:.3f} MPa"
        )

T = np.asarray(T)
Phi = np.asarray(Phi)
Nu = np.asarray(Nu)
Sigma_eff_hist = np.asarray(Sigma_eff_hist)
Sigma_poro_hist = np.asarray(Sigma_poro_hist)
Pf_hist = np.asarray(Pf_hist)


# =============================================================================
# 9. VISUALISATION
# =============================================================================

T_seconds = T * TIME_SCALE
T_years = T_seconds / (365.25 * 86400.0)
V_real = np.exp(Phi) * pd.Vp

# Vitesse de glissement en fonction du temps
plt.figure()
plt.plot(T_years, V_real)
plt.xlabel("Temps (annees)")
plt.ylabel("Vitesse de glissement (m/s)")
plt.title("Reponse Rate-and-State")
plt.yscale("log")
plt.grid(True)

# Pression stockee dans la faille
plt.figure()
plt.plot(T_years, Pf_hist / 1e6)
plt.xlabel("Temps (annees)")
plt.ylabel("Surpression dans la faille (MPa)")
plt.title("Stockage hydraulique dans la faille")
plt.grid(True)

# Contraintes normales poroelastique et effective
plt.figure()
plt.plot(T_years, np.mean(Sigma_poro_hist, axis=1) / 1e6,
         label="Delta sigma_nn poroelastique moyen")
plt.plot(T_years, np.mean(Sigma_eff_hist, axis=1) / 1e6,
         label="Sigma_n effective moyenne")
plt.xlabel("Temps (annees)")
plt.ylabel("Contrainte (MPa)")
plt.legend()
plt.grid(True)

# Carte spatio-temporelle de log(V/Vp)
XX, TT = np.meshgrid(x_fault_m, T_years)
fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
surf = ax.plot_surface(XX, TT, Phi, cmap="coolwarm", linewidth=0,
                       antialiased=False)
ax.set_xlabel("Position le long de la faille (m)")
ax.set_ylabel("Temps (annees)")
ax.set_zlabel("log(V/Vp)")
fig.colorbar(surf, shrink=0.5, aspect=10)

plt.show()
