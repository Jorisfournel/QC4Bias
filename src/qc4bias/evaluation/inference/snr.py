import numpy as np
import matplotlib.pyplot as plt


def calculate_snr_frequency_domain(image):
    """
    Calculate the signal-to-noise ratio (SNR) in the frequency domain for a given image.

    Args:
        image : 2D numpy array.

    Returns:
        SNR : Signal-to-noise ratio in the frequency domain.
    """

    # Step 1: Apply 2D Fourier transform
    f_transform = np.fft.fft2(image)

    # Step 2: Shift zero frequency to image centre (for analysis)
    f_transform_shifted = np.fft.fftshift(f_transform)

    # Step 3: Compute magnitude (power at each frequency)
    magnitude = np.abs(f_transform_shifted)

    # Step 4: Mask to separate low frequencies (signal) and high frequencies (noise)
    rows, cols = image.shape
    center_row, center_col = rows // 2, cols // 2

    # Mask for low-frequency region (central area)
    radius = 30  # Adjustable radius for low-frequency zone
    y, x = np.ogrid[:rows, :cols]
    mask = (x - center_col)**2 + (y - center_row)**2 <= radius**2

    # Separate signal (low freq) and noise (high freq)
    signal_freq = magnitude * mask
    noise_freq = magnitude * (1 - mask)

    # Step 5: Compute signal and noise power
    signal_power = np.mean(signal_freq**2)
    noise_power = np.std(noise_freq**2)

    # Step 6: Compute SNR
    snr = signal_power / noise_power if noise_power > 0 else np.inf

    return snr
