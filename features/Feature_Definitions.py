"""Handcrafted EGM features of J. van Dasselaar (MSc thesis, 2025), section 3.2.4.

Copied UNCHANGED from her notebook Feature_Definitions.ipynb
(D:\M2-stages\Bestanden Eva\Old_scripts\Feature_Definitions.ipynb; identical to
D:\M2-stages\Bestanden Cedric\Code\Feature_Definitions.py) so the baseline is exactly hers.
Do not edit: wrap it in features/handcrafted.py instead.
"""

import numpy as np
import pandas as pd
from scipy.stats import entropy
from scipy.spatial.distance import cdist

### Entropy Attributes
def Entropy_Attributes(data, num_bins=50, m=2, r=None):
    # Shannon Entropy
    def Shannon_Entropy(data, num_bins=50):
        histogram, _ = np.histogram(data, bins=num_bins, density=True)
        ShEn = entropy(histogram, base=2)
        return ShEn
    
    # Sample Entropy
    def Sample_Entropy(data, m=2, r=None):
        data = np.array(data)
        if r is None:
            r = 0.2 * np.std(data)
        
        N = len(data)
        if N <= m + 1:
            return np.nan

        xmi = np.array([data[i : i + m] for i in range(N - m + 1)])
        xmi_next = np.array([data[i : i + m + 1] for i in range(N - m)])
        
        dist_m = cdist(xmi, xmi, metric='chebyshev')
        dist_m_next = cdist(xmi_next, xmi_next, metric='chebyshev')
        
        B = np.sum(dist_m < r) - (N - m + 1)  
        A = np.sum(dist_m_next < r) - (N - m) 
        
        if B == 0 or A == 0:
            return np.nan

        return -np.log(A / B)

    # Calculate Shannon Entropy and Sample Entropy
    ShannonENTR = Shannon_Entropy(data, num_bins)
    SampENTR = Sample_Entropy(data, m, r)
    
    return SampENTR, ShannonENTR
import numpy as np
from scipy import signal

### Frequency Attributes 
def Frequency_Attributes(data, fs=1000, num_harmonics=5):
    # Low-pass Filter
    nyquist = 0.5 * fs
    b_lowpass, a_lowpass = signal.butter(4, (20/nyquist), btype='low')
    Data_Absolute = np.abs(data)
    Data_Filtered = signal.lfilter(b_lowpass, a_lowpass, Data_Absolute)
    Data_Detrend = signal.detrend(Data_Filtered)

    # Hanning window
    Hanning_Window = np.hanning(len(Data_Detrend))
    Data_Windowed = Data_Detrend * Hanning_Window
    
    # Frequency Spectrum
    N_fft = 4096
    fft_signal = np.fft.rfft(Data_Windowed, n=N_fft)
    fft_freqs = np.fft.rfftfreq(N_fft, 1/fs)

    # Dominant Frequency in range 3.5 - 20 Hz 
    idx = np.where((fft_freqs >= 3.5) & (fft_freqs <= 20))[0]
    idx_peak = idx[np.argmax(np.abs(fft_signal[idx]))]
    DF = fft_freqs[idx_peak]

    # Power in Harmonic Frequencies
    PDF = 0 
    for i in range(1, num_harmonics + 1):
        expected_freq = i * DF
        idx_range = np.where((fft_freqs >= expected_freq - 0.5) & (fft_freqs <= expected_freq + 0.5))[0]
        if len(idx_range) > 0:
            PDF += np.sum(np.abs(fft_signal[idx_range])**2)

    # Total power
    TP = np.sum(np.abs(fft_signal) ** 2)

    # Compute Organization Index
    OI = PDF / TP if TP > 0 else 0

    return DF, OI
import numpy as np
from sklearn.feature_selection import mutual_info_regression
from scipy.spatial.distance import pdist, squareform
from scipy.spatial import cKDTree
from itertools import groupby

### Recurrence Attributes
def Recurrence_Attributes(data, fs=1000):
    data = data.to_numpy()
    data = (data - np.mean(data)) / np.std(data)  

    # Estimate Embedding Dimension using False Nearest Neighbors
    def Embedding_Dimension(signal, max_dim=10):
        N = len(signal)
        for d in range(1, max_dim + 1):
            phase_space = np.column_stack([signal[i:N-d+i] for i in range(d)])
            tree = cKDTree(phase_space)
            distances, _ = tree.query(phase_space, k=2)
            false_neighbors = np.sum(distances[:, 1] > np.std(signal)) / len(distances)
            if false_neighbors < 0.01:
                return d
        return max_dim

    # Estimate Time Delay using Mutual Information
    def Time_Delay(signal, max_tau=50):
        mi = np.array([mutual_info_regression(signal[:-tau].reshape(-1, 1), signal[tau:]) 
                       for tau in range(1, max_tau)])
        return np.argmin(mi) + 1

    # Reconstruct Phase Space
    def Phase_Space(signal, d, tau):
        N = len(signal) - (d - 1) * tau
        return np.array([signal[i : i + d * tau : tau] for i in range(N)])

    # Compute Recurrence Matrix
    def Recurrence_Matrix(phase_space):
        distance_matrix = squareform(pdist(phase_space, metric='euclidean'))
        epsilon = 0.02 * np.max(distance_matrix)
        return (distance_matrix < epsilon).astype(int)

    # Compute Diagonal and Vertical Line Distributions
    def compute_line_distributions(matrix):
        N = matrix.shape[0]
        diagonal_lines = []
        vertical_lines = []

        # Compute diagonal line lengths
        for i in range(-N + 1, N):
            diag = np.diag(matrix, k=i)
            diag_lengths = [sum(1 for _ in g) for k, g in groupby(diag) if k == 1]
            diagonal_lines.extend(diag_lengths)

        # Compute vertical line lengths
        for j in range(N):
            col = matrix[:, j]
            vertical_lengths = [sum(1 for _ in g) for k, g in groupby(col) if k == 1]
            vertical_lines.extend(vertical_lengths)

        return np.array(diagonal_lines), np.array(vertical_lines)

    # Recurrence Quantification Analysis Measures
    def RQA_measures(recurrence_matrix, diagonal_lines, vertical_lines, l_min=6, v_min=7):
        N = recurrence_matrix.shape[0]
        total_recurrences = np.sum(recurrence_matrix)
        RR = total_recurrences / (N**2)

        if diagonal_lines.size > 0:
            diag_long = diagonal_lines[diagonal_lines >= l_min]
            DET = np.sum(diag_long) / np.sum(diagonal_lines) if np.sum(diagonal_lines) != 0 else 0
            L = np.mean(diag_long) if diag_long.size > 0 else 0
            p = np.bincount(diagonal_lines) / np.sum(diagonal_lines)
            ENTR = -np.sum(p[p > 0] * np.log(p[p > 0])) if p.size > 0 else 0
        else:
            DET, L, ENTR = 0, 0, 0

        if vertical_lines.size > 0:
            vert_long = vertical_lines[vertical_lines >= v_min]
            LAM = np.sum(vert_long) / np.sum(vertical_lines) if np.sum(vertical_lines) != 0 else 0
            TT = np.mean(vert_long) if vert_long.size > 0 else 0
            p_v = np.bincount(vertical_lines) / np.sum(vertical_lines)
            ENTR_vert = -np.sum(p_v[p_v > 0] * np.log(p_v[p_v > 0])) if p_v.size > 0 else 0
        else:
            LAM, TT, ENTR_vert = 0, 0, 0

        return RR, DET, L, ENTR, LAM, TT, ENTR_vert

    embedding_dimension = Embedding_Dimension(data)
    time_delay = Time_Delay(data)
    phase_space = Phase_Space(data, embedding_dimension, time_delay)
    recurrence_matrix = Recurrence_Matrix(phase_space)
    diagonal_lines, vertical_lines = compute_line_distributions(recurrence_matrix)
    
    return RQA_measures(recurrence_matrix, diagonal_lines, vertical_lines)
import numpy as np
from scipy.signal import find_peaks

### Wave Similarity Attributes
def Wave_Similarity_Attributes(data, segment_length=90, fs=1000):
    # Detect Peaks
    peaks, properties = find_peaks(np.abs(data), height=0.05, prominence=0.05, distance=90)
    if len(peaks) < 3:
        peaks, properties = find_peaks(np.abs(data), height=0.01, prominence=0.01, distance=160)
    
    # Compute Cycle Length
    intervals = np.diff(peaks) / fs * 1000
    if len(intervals) >= 2:
        CL_mean = np.mean(intervals)
        CL_std = np.std(intervals)
    else:
        CL_mean = np.nan
        CL_std = np.nan

    # Extract segments based on detected peaks
    segments = []
    for peak in peaks:
        start_idx = peak - segment_length // 2
        end_idx = peak + segment_length // 2
        if start_idx >= 0 and end_idx < len(data):
            segment = data[start_idx:end_idx]
            segments.append(segment)     

    # Check if there are enough segments to calculate WSI
    if len(segments) < 2:
        WSI_mean = np.nan 
    else:
        WSI_list = []
        for i in range(len(segments)):
            for j in range(i + 1, len(segments)):
                segment1 = (segments[i] - np.mean(segments[i])) / np.std(segments[i])
                segment2 = (segments[j] - np.mean(segments[j])) / np.std(segments[j])
                cross_correlation = np.correlate(segment1, segment2, mode='full')
                WSI = np.max(cross_correlation) / len(segments[i])
                WSI_list.append(WSI)  
        WSI_mean = np.mean(WSI_list)
    
    return CL_mean, CL_std, WSI_mean
import numpy as np
from scipy.signal import find_peaks

### Interval Attributes
def Interval_Attributes(data, fs=1000): 
    # Detect Peaks
    peaks, properties = find_peaks(np.abs(data), height=0.05, prominence=0.05, distance=90)
    if len(peaks) < 3:
        peaks, properties = find_peaks(np.abs(data), height=0.01, prominence=0.01, distance=160)
    
    # Compute intervals
    intervals = np.diff(peaks) / fs * 1000
    valid_intervals = intervals[(intervals >= 70) & (intervals <= 500)]
    
    # Compute parameters
    ACI = np.mean(valid_intervals) if len(valid_intervals) > 0 else np.nan
    SCI = np.min(valid_intervals) if len(valid_intervals) > 0 else np.nan
    ICL = np.sum((valid_intervals >= 70) & (valid_intervals <= 120))

    return ACI, SCI, ICL
### Voltage Attributes 
# Voltage Absolute Value
def Voltage_Attributes(data):
    Absolute_Values = np.abs(data)
    Max_value = np.max(Absolute_Values)
    if Max_value > 6:
        VAV = np.nan
    else:
        VAV = Absolute_Values.sum()
    
    return VAV
# Compute all Features 
def Compute_Features(Row):
    SampENTR, ShannonENTR = Entropy_Attributes(Row)
    DF, OI = Frequency_Attributes(Row)
    RR, DET, L, ENTR, LAM, TT, ENTR_vert = Recurrence_Attributes(Row)
    CL_mean, CL_std, WSI_mean = Wave_Similarity_Attributes(Row)
    ACI, SCI, ICL = Interval_Attributes(Row)
    VAV = Voltage_Attributes(Row)
    
    return (SampENTR, ShannonENTR, DF, OI, RR, DET, L, ENTR, LAM, TT, ENTR_vert, CL_mean, CL_std, WSI_mean, ACI, SCI, ICL, VAV)
