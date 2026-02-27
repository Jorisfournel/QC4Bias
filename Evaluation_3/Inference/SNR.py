import numpy as np
import matplotlib.pyplot as plt


def calculate_snr_frequency_domain(image):
    """
    Calcule le rapport signal sur bruit (SNR) dans le domaine fréquentiel pour une image donnée.
    
    Args:
    - image : Image numpy array (2D).
    
    Returns:
    - SNR : Rapport signal sur bruit dans le domaine fréquentiel.
    """
    
    # Étape 1 : Appliquer la transformée de Fourier à l'image
    # La fonction np.fft.fft2 effectue la transformée de Fourier bidimensionnelle
    f_transform = np.fft.fft2(image)
    
    # Étape 2 : Déplacement du zéro fréquentiel au centre de l'image (facultatif, pour visualisation)
    f_transform_shifted = np.fft.fftshift(f_transform)
    
    # Étape 3 : Calcul de la magnitude (puissance de chaque fréquence)
    magnitude = np.abs(f_transform_shifted)
    
    # Étape 4 : Appliquer un masque pour extraire les basses fréquences (signal) et les hautes fréquences (bruit)
    # Par exemple, on peut dire que le bruit se situe dans les hautes fréquences et le signal dans les basses fréquences
    rows, cols = image.shape
    center_row, center_col = rows // 2, cols // 2
    
    # Création d'un masque pour extraire les basses fréquences (zone centrale)
    radius = 30  # Vous pouvez ajuster le rayon pour changer la zone des basses fréquences
    y, x = np.ogrid[:rows, :cols]
    mask = (x - center_col)**2 + (y - center_row)**2 <= radius**2
    
    # Séparer signal (basses fréquences) et bruit (hautes fréquences)
    signal_freq = magnitude * mask
    noise_freq = magnitude * (1 - mask)
    
    # Étape 5 : Calculer la puissance du signal et du bruit
    signal_power = np.mean(signal_freq**2)
    noise_power = np.std(noise_freq**2)
    
    # Étape 6 : Calcul du SNR
    snr = signal_power / noise_power if noise_power > 0 else np.inf  # Pour éviter la division par zéro
    
    return snr