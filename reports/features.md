# Feature definitions

Window: 300 consecutive packets (~3 s), step 100 packets (~1 s). A = |H| (51 usable sub-carriers), p = per-packet mean of A, S = A / p, dip packets = p < 0.75·median(p).

| Feature | Group | Definition | Why it may separate room states |
|---|---|---|---|
| `level_median` | static | median of packet level p | a body in the room absorbs/reflects energy and changes the received level |
| `level_iqr` | dynamic | inter-quartile range of p | robust spread of the level |
| `level_min` | dynamic | minimum of p | captures deepest dips / fades |
| `level_max` | dynamic | maximum of p | upper envelope of the level |
| `level_range` | dynamic | max(p) - min(p) | total level excursion in the window |
| `amp_std_mean` | dynamic | mean over k of std_t A[t,k] | classic CSI variability measure (sensitive to dips) |
| `amp_var_mean` | dynamic | mean over k of var_t A[t,k] | variance form of the above |
| `amp_range_mean` | dynamic | mean over k of (max_t - min_t) A[t,k] | per-sub-carrier excursion |
| `dip_fraction` | dynamic | fraction of packets with p < 0.75*median(p) | rate of common-mode drops; body motion can trigger gain/fade events |
| `slow_level_std_rel` | dynamic | std of 25-packet median-filtered p, / median(p) | slow (sub-second+) level changes from a moving body; robust to single-packet dips |
| `slow_level_range_rel` | dynamic | range of median-filtered p, / median(p) | largest slow level change in the window |
| `level_diff_rel` | dynamic | mean |p[t]-p[t-1]| over non-dip packets, / median(p) | packet-to-packet level change (temporal derivative) |
| `shape_std_mean` | dynamic | mean over k of std_t S[t,k] (non-dip packets) | multipath-shape change independent of overall gain |
| `shape_iqr_mean` | dynamic | mean over k of IQR_t S[t,k] (non-dip packets) | robust multipath-shape change |
| `shape_diff_mean` | dynamic | mean |S[t]-S[t-1]| (non-dip packets) | fast shape change (temporal derivative of shape) |
| `pc1_ratio` | dynamic | explained-variance ratio of the 1st principal component of centered non-dip A | motion produces correlated changes across sub-carriers |
| `lowfreq_energy_ratio` | dynamic | share of spectral power of the dip-clipped, de-meaned p in 0.2-2 Hz relative to 0.2-10 Hz | walking modulates the channel at body-motion frequencies |
| `rssi_mean` | static | mean RSSI (dBm) | received power, affected by body presence |
| `rssi_std` | dynamic | std of RSSI | power fluctuation from motion |
| `profile_band_0` | static | time-mean of S over sub-carrier band 0 of 6 | static frequency-selective multipath pattern; a body changes which paths add/cancel |
| `profile_band_1` | static | time-mean of S over sub-carrier band 1 of 6 | static frequency-selective multipath pattern; a body changes which paths add/cancel |
| `profile_band_2` | static | time-mean of S over sub-carrier band 2 of 6 | static frequency-selective multipath pattern; a body changes which paths add/cancel |
| `profile_band_3` | static | time-mean of S over sub-carrier band 3 of 6 | static frequency-selective multipath pattern; a body changes which paths add/cancel |
| `profile_band_4` | static | time-mean of S over sub-carrier band 4 of 6 | static frequency-selective multipath pattern; a body changes which paths add/cancel |
| `profile_band_5` | static | time-mean of S over sub-carrier band 5 of 6 | static frequency-selective multipath pattern; a body changes which paths add/cancel |
