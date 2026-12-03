"""Analyses over the recorded training traces.

Nothing in this package is part of the network: it only reads the time series
produced by ``observer.Recorder`` and turns them into observation matrices,
spectra, statistics and partitions.  It imports no plotting library, so every
number here can be reproduced without matplotlib.

Modules
-------
observables : what counts as the system state (mechanistic 104 channels,
              functional probe margins) and the alternative time views
              (raw / detrend / diff1 / zscore)
spectral    : entropies, complex SVD, effective rank (also over time)
circular    : phase coherence, circular statistics, clustering on it
ensemble    : reduced feature vectors for repeated runs (controls)
"""
