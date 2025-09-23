import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import kurtosis

# ---------------------------
# 1. Read an image (grayscale)
# ---------------------------
def read_image(path):
    """
    Reads an image from the given path and converts it into grayscale.
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return img


# ---------------------------
# 2. Create histogram
# ---------------------------
def create_histogram(img):
    """
    Creates a histogram of pixel intensity distribution.
    Returns both histogram counts and bin edges.
    """
    hist, bins = np.histogram(img.flatten(), bins=256, range=[0, 256])
    return hist, bins


# ---------------------------
# 3. Create probabilistic histogram
# ---------------------------
def create_prob_histogram(hist):
    """
    Converts histogram counts into a probabilistic histogram.
    Each value represents probability instead of raw counts.
    """
    prob_hist = hist / np.sum(hist)
    return prob_hist


# ---------------------------
# 4. Create block probabilistic histogram
# ---------------------------
def create_block_prob_hist(img, blocks=16):
    """
    Divides the image into 16 equal blocks (4x4 grid).
    For each block, a probabilistic histogram is created.
    Returns a list of block-level histograms.
    """
    h, w = img.shape
    block_h, block_w = h // 4, w // 4   # dividing into 4x4 = 16 blocks
    block_histograms = []

    for i in range(4):
        for j in range(4):
            block = img[i*block_h:(i+1)*block_h, j*block_w:(j+1)*block_w]
            hist, _ = np.histogram(block.flatten(), bins=256, range=[0, 256])
            prob_hist = hist / np.sum(hist)
            block_histograms.append(prob_hist)

    return block_histograms


# ---------------------------
# 5. Divide histogram into bins of cumulative probability = 0.1
# ---------------------------
def divide_histogram_bins(prob_hist):
    """
    Divides the histogram into bins such that each bin accumulates
    a probability mass of approximately 0.1.
    Returns a list of bins, where each bin is a list of (intensity, probability).
    """
    bins = []
    temp_sum = 0
    temp_bin = []
    for i, p in enumerate(prob_hist):
        temp_sum += p
        temp_bin.append((i, p))
        if temp_sum >= 0.1:
            bins.append(temp_bin)
            temp_sum = 0
            temp_bin = []
    if temp_bin:  # add any remaining pixels
        bins.append(temp_bin)
    return bins


# ---------------------------
# 6. Identify top 3 bins with most information
# ---------------------------
def top_bins(bins, top_k=3):
    """
    Identifies top bins that carry the most information.
    'Information' here means the bins with highest probability mass.
    Returns indices and values of top bins.
    """
    bin_sums = [sum([p for _, p in b]) for b in bins]
    top_indices = np.argsort(bin_sums)[::-1][:top_k]
    return [(int(i), float(bin_sums[i])) for i in top_indices]


# ---------------------------
# 7. Calculate statistics per bin
# ---------------------------
def calculate_bin_statistics(bins):
    """
    For each bin, calculates:
    - Mean (weighted by probabilities)
    - Standard deviation
    - Kurtosis (shape measure of distribution)
    - Fourth order derivative (numeric approximation on probabilities)
    Returns a list of dictionaries with results for each bin.
    """
    stats_per_bin = []
    for b in bins:
        intensities = [i for i, _ in b]
        probs = [p for _, p in b]

        if len(intensities) < 5:  # ignore very small bins
            continue

        mean_val = float(np.average(intensities, weights=probs))
        std_val = float(np.sqrt(np.average((np.array(intensities) - mean_val)**2, weights=probs)))
        kurt_val = float(kurtosis(intensities, fisher=False))

        # Approximate 4th order derivative of probability distribution
        diffs = np.diff(probs, n=4) if len(probs) >= 5 else [0]

        stats_per_bin.append({
            "mean": mean_val,
            "std": std_val,
            "kurtosis": kurt_val,
            "fourth_derivative": float(np.mean(diffs))
        })
    return stats_per_bin


# ---------------------------
# Main execution flow
# ---------------------------
if __name__ == "__main__":
    # 1. Read the grayscale image
    image = read_image("image_for_analysis_2.jpg")

    # 2. Create histogram
    hist, bins = create_histogram(image)

    # 3. Create probabilistic histogram
    prob_hist = create_prob_histogram(hist)

    # 4. Create block-level probabilistic histograms
    block_histograms = create_block_prob_hist(image)

    # 5. Divide histogram into bins (probability = 0.1)
    divided_bins = divide_histogram_bins(prob_hist)

    # 6. Identify top 3 bins with most information
    top3 = top_bins(divided_bins)
    print("Top 3 bins with most information:", top3)

    # 7. Calculate statistics for each bin
    stats = calculate_bin_statistics(divided_bins)
    print("\nStatistics for bins (first 5 shown):")
    for s in stats[:5]:
        print(s)

    # Optional: plot histogram
    plt.plot(prob_hist)
    plt.title("Histogram of Grayscale Image")
    plt.xlabel("Intensity")
    plt.ylabel("Frequency")
    plt.show()
