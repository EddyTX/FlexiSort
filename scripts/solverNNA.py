from math import sqrt, atan2, acos, asin, degrees
import matplotlib.pyplot as plt
import numpy as np

l0 = 71.5
l1 = 125 
l2 = 125 
l3 = 60 + 132

def move_to_position_cart(x, y, z):
    """Calculează unghiurile servo-urilor pentru coordonate (x, y, z)"""
    r_compensation = 1.02
    z += 15
    
    r_hor = sqrt(x**2 + y**2)
    r = sqrt(r_hor**2 + (z - l0)**2) * r_compensation

    theta_base = degrees(atan2(x, y))
    if theta_base < 0:
        theta_base += 360
    theta_base = 180 - theta_base

    expr1 = (r - l2) / (l1 + l3)
    if expr1 < -1 or expr1 > 1:
        raise ValueError(f"Poziție imposibilă: expr1={expr1:.2f}")
    
    alpha1 = acos(expr1)
    theta_shoulder = degrees(alpha1)

    expr2 = ((l3 - l1) / r)
    expr2 = max(min(expr2, 1), -1)
    alpha3 = asin(expr2)

    theta_elbow = 90 - degrees(alpha1)
    theta_wrist = 90 - degrees(alpha1)

    if z != l0:
        theta_shoulder += degrees(atan2((z - l0), r))

    theta_elbow += 5
    theta_wrist += 5

    return [
        round(theta_base),
        round(theta_shoulder),
        round(theta_elbow),
        round(theta_wrist)
    ]

def draw_workspace():
    """Desenează zona de lucru 2D a brațului"""
    max_range = l1 + l2 + l3
    min_range = abs(l1 - l2)

    theta = np.linspace(0, 2 * np.pi, 500)
    x_outer = (max_range) * np.cos(theta)
    y_outer = (max_range) * np.sin(theta)
    x_inner = (min_range) * np.cos(theta)
    y_inner = (min_range) * np.sin(theta)

    plt.figure(figsize=(8, 8))
    plt.plot(x_outer, y_outer, label='Rază maximă', linestyle='--')
    plt.plot(x_inner, y_inner, label='Rază minimă', linestyle='--', color='red')
    plt.scatter(0, 0, c='black', label='Bază')
    plt.gca().set_aspect('equal')
    plt.title("Zona de lucru a Braccio TinkerKit")
    plt.xlabel("X (mm)")
    plt.ylabel("Y (mm)")
    plt.grid(True)
    plt.legend()
    plt.show()