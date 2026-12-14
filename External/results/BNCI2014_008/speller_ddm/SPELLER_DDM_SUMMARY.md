# Speller and DDM on BNCI2014_008 (external, ALS), from saved frozen-run scores

No retraining or retuning. 8 participants, 35 characters each, 12 flashes per repetition, 10 repetitions, 36-way character decision (chance 2.8%). Folds are leave-one-PSEUDO-session-out (single recording session). causal_lp only. Repetition counts are NOT comparable with BCIAUT-P300 (8-way, different flash structure).

## Character accuracy vs repetitions, gauss calibration (mean over 8 participants)
```
             auc  dprime  char_r1  char_r2  char_r3  char_r5  char_r10  aurc_char
model                                                                            
lda        0.859   1.598    0.329    0.611    0.707    0.829     0.946      0.788
lda_deriv  0.853   1.552    0.332    0.582    0.693    0.807     0.943      0.771
xdawn_lda  0.854   1.549    0.311    0.568    0.696    0.814     0.939      0.776
orig       0.593   0.357    0.045    0.089    0.120    0.182     0.270      0.190
opt        0.841   1.496    0.321    0.566    0.670    0.809     0.925      0.760
rate       0.836   1.385    0.293    0.552    0.671    0.777     0.912      0.744
```

## Character accuracy vs repetitions, rank calibration (mean over 8 participants)
```
             auc  dprime  char_r1  char_r2  char_r3  char_r5  char_r10  aurc_char
model                                                                            
lda        0.859   1.475    0.329    0.596    0.693    0.829     0.943      0.783
lda_deriv  0.853   1.436    0.332    0.557    0.682    0.811     0.936      0.766
xdawn_lda  0.854   1.444    0.311    0.561    0.664    0.789     0.936      0.765
orig       0.593   0.327    0.046    0.089    0.111    0.154     0.239      0.172
opt        0.841   1.400    0.321    0.550    0.654    0.800     0.913      0.750
rate       0.836   1.371    0.296    0.554    0.662    0.768     0.904      0.740
```

## Dynamic stopping, gauss calibration: accuracy / mean repetitions at posterior threshold p (mean over participants)
```
                lda   lda_deriv   xdawn_lda         orig         opt        rate
p=0.5    0.561/1.82  0.554/1.88  0.543/1.91   0.205/8.01  0.552/2.00  0.580/2.37
p=0.7    0.725/2.84  0.714/2.94  0.718/2.96   0.250/8.97  0.736/3.15  0.743/3.57
p=0.9    0.854/3.93  0.846/4.17  0.882/4.22   0.270/9.64  0.879/4.65  0.868/5.08
p=0.95   0.907/4.68  0.889/4.85  0.918/4.86   0.270/9.79  0.900/5.15  0.898/5.67
p=0.99   0.950/5.67  0.936/5.96  0.925/5.90   0.270/9.93  0.929/6.22  0.918/6.66
p=0.999  0.943/6.74  0.939/6.95  0.939/7.06  0.270/10.00  0.927/7.30  0.916/7.60
```

## Dynamic stopping, rank calibration: accuracy / mean repetitions at posterior threshold p (mean over participants)
```
                lda   lda_deriv   xdawn_lda         orig         opt        rate
p=0.5    0.579/1.99  0.571/2.01  0.564/2.02   0.209/8.36  0.584/2.09  0.550/2.09
p=0.7    0.754/3.08  0.743/3.15  0.750/3.20   0.229/9.25  0.770/3.32  0.716/3.28
p=0.9    0.904/4.47  0.875/4.65  0.896/4.61   0.239/9.83  0.893/4.94  0.886/4.96
p=0.95   0.929/5.21  0.918/5.42  0.914/5.24   0.239/9.91  0.905/5.52  0.896/5.54
p=0.99   0.943/6.15  0.932/6.48  0.925/6.34   0.239/9.98  0.918/6.64  0.907/6.79
p=0.999  0.939/7.29  0.936/7.58  0.936/7.54  0.239/10.00  0.911/7.69  0.905/7.82
```

## Score spread (raw scores) and per-fold DDM fit quality
```
           median_sd  max_abs_score  frac_folds_max_gt_100  frac_folds_ddm_suspect_gauss  frac_folds_ddm_suspect_rank
model                                                                                                                
lda            2.203         35.068                    0.0                         0.000                        0.000
lda_deriv      2.303         35.875                    0.0                         0.000                        0.000
opt            1.809         15.694                    0.0                         0.000                        0.000
orig           0.314          5.822                    0.0                         0.321                        0.357
rate           2.319         63.274                    0.0                         0.018                        0.000
xdawn_lda      2.235         21.434                    0.0                         0.000                        0.000
```

Per-fold DDM fits use about 10 target trials each, so many are weakly identified; suspect fits (|v|>5 or boundary off by >3x) are excluded from DDM parameter statistics.

## DDM pooled per participant (d'-normalised units, boundary 3), gauss: mean over participants; 'suspect' = fraction flagged
```
           drift_sep  a_fit  decision_reps  pred_decision_reps  suspect
model                                                                  
lda            1.434  2.725          4.736               4.772      0.0
lda_deriv      1.391  2.724          4.792               4.842      0.0
xdawn_lda      1.396  2.723          4.840               4.865      0.0
orig           0.306  2.839          7.287               7.270      0.0
opt            1.336  2.777          4.949               4.988      0.0
rate           1.219  2.755          5.251               5.254      0.0
```

## DDM pooled per participant (d'-normalised units, boundary 3), rank: mean over participants; 'suspect' = fraction flagged
```
           drift_sep  a_fit  decision_reps  pred_decision_reps  suspect
model                                                                  
lda            1.324  2.705          4.966               5.000      0.0
lda_deriv      1.288  2.696          5.024               5.053      0.0
xdawn_lda      1.316  2.728          5.049               5.065      0.0
orig           0.299  2.820          7.255               7.285      0.0
opt            1.276  2.780          5.121               5.153      0.0
rate           1.214  2.698          5.144               5.169      0.0
```

## Paired comparisons across participants (n = 8; min two-sided p = 0.0078; Holm over the 8 metrics within a comparison)
### gauss: opt - lda
```
        metric  mean_diff  n_first_higher  p_wilcoxon  p_holm
           auc    -0.0172               1      0.0156  0.1094
       char_r1    -0.0071               2      1.0000  1.0000
       char_r3    -0.0375               2      0.2109  1.0000
       char_r5    -0.0196               2      0.2969  1.0000
      char_r10    -0.0214               2      0.2500  1.0000
     aurc_char    -0.0279               1      0.0391  0.2344
 dyn_p0.95_acc    -0.0071               3      0.7188  1.0000
dyn_p0.95_reps     0.4750               8      0.0078  0.0625
```
### gauss: opt - xdawn_lda
```
        metric  mean_diff  n_first_higher  p_wilcoxon  p_holm
           auc    -0.0126               2      0.0391  0.3125
       char_r1     0.0107               4      0.7188  1.0000
       char_r3    -0.0268               2      0.2969  1.0000
       char_r5    -0.0054               2      0.4844  1.0000
      char_r10    -0.0143               2      0.3750  1.0000
     aurc_char    -0.0164               2      0.1953  0.9766
 dyn_p0.95_acc    -0.0179               2      0.1250  0.7500
dyn_p0.95_reps     0.2929               6      0.0391  0.3125
```
### gauss: opt - rate
```
        metric  mean_diff  n_first_higher  p_wilcoxon  p_holm
           auc     0.0052               5      0.1484  0.6250
       char_r1     0.0286               6      0.1250  0.6250
       char_r3    -0.0018               4      0.9531  1.0000
       char_r5     0.0321               6      0.0625  0.3750
      char_r10     0.0125               5      0.1562  0.6250
     aurc_char     0.0152               6      0.0312  0.2500
 dyn_p0.95_acc     0.0018               3      1.0000  1.0000
dyn_p0.95_reps    -0.5196               2      0.0391  0.2734
```
### gauss: opt - orig
```
        metric  mean_diff  n_first_higher  p_wilcoxon  p_holm
           auc     0.2484               8      0.0078  0.0625
       char_r1     0.2768               8      0.0078  0.0625
       char_r3     0.5500               8      0.0078  0.0625
       char_r5     0.6268               8      0.0078  0.0625
      char_r10     0.6554               8      0.0078  0.0625
     aurc_char     0.5696               8      0.0078  0.0625
 dyn_p0.95_acc     0.6304               8      0.0078  0.0625
dyn_p0.95_reps    -4.6375               0      0.0078  0.0625
```
### gauss: rate - lda
```
        metric  mean_diff  n_first_higher  p_wilcoxon  p_holm
           auc    -0.0224               0      0.0078  0.0625
       char_r1    -0.0357               2      0.1406  0.4219
       char_r3    -0.0357               2      0.2188  0.4375
       char_r5    -0.0518               1      0.0625  0.2500
      char_r10    -0.0339               0      0.0312  0.1562
     aurc_char    -0.0430               1      0.0156  0.0938
 dyn_p0.95_acc    -0.0089               3      0.5938  0.5938
dyn_p0.95_reps     0.9946               8      0.0078  0.0625
```
### rank: opt - lda
```
        metric  mean_diff  n_first_higher  p_wilcoxon  p_holm
           auc    -0.0172               1      0.0156  0.1250
       char_r1    -0.0071               2      1.0000  1.0000
       char_r3    -0.0393               3      0.1953  0.5938
       char_r5    -0.0286               1      0.1562  0.5938
      char_r10    -0.0304               0      0.0625  0.3750
     aurc_char    -0.0329               0      0.0156  0.1250
 dyn_p0.95_acc    -0.0232               1      0.0625  0.3750
dyn_p0.95_reps     0.3089               6      0.1484  0.5938
```
### rank: opt - xdawn_lda
```
        metric  mean_diff  n_first_higher  p_wilcoxon  p_holm
           auc    -0.0126               2      0.0391  0.3125
       char_r1     0.0107               4      0.6875  1.0000
       char_r3    -0.0107               3      0.5469  1.0000
       char_r5     0.0107               4      0.6641  1.0000
      char_r10    -0.0232               2      0.1250  0.7500
     aurc_char    -0.0146               1      0.2188  1.0000
 dyn_p0.95_acc    -0.0089               3      0.4688  1.0000
dyn_p0.95_reps     0.2768               7      0.0547  0.3828
```
### rank: opt - rate
```
        metric  mean_diff  n_first_higher  p_wilcoxon  p_holm
           auc     0.0052               5      0.1484  0.7656
       char_r1     0.0250               6      0.1094  0.7656
       char_r3    -0.0089               4      0.8047  1.0000
       char_r5     0.0321               6      0.0625  0.5000
      char_r10     0.0089               4      0.2812  1.0000
     aurc_char     0.0104               5      0.1172  0.7656
 dyn_p0.95_acc     0.0089               4      0.2500  1.0000
dyn_p0.95_reps    -0.0196               4      0.9219  1.0000
```
### rank: opt - orig
```
        metric  mean_diff  n_first_higher  p_wilcoxon  p_holm
           auc     0.2484               8      0.0078  0.0625
       char_r1     0.2750               8      0.0078  0.0625
       char_r3     0.5429               8      0.0078  0.0625
       char_r5     0.6464               8      0.0078  0.0625
      char_r10     0.6732               8      0.0078  0.0625
     aurc_char     0.5780               8      0.0078  0.0625
 dyn_p0.95_acc     0.6661               8      0.0078  0.0625
dyn_p0.95_reps    -4.3964               0      0.0078  0.0625
```
### rank: rate - lda
```
        metric  mean_diff  n_first_higher  p_wilcoxon  p_holm
           auc    -0.0224               0      0.0078  0.0625
       char_r1    -0.0321               2      0.1406  0.2812
       char_r3    -0.0304               3      0.2969  0.2969
       char_r5    -0.0607               1      0.0312  0.1562
      char_r10    -0.0393               0      0.0156  0.1094
     aurc_char    -0.0432               1      0.0156  0.1094
 dyn_p0.95_acc    -0.0321               1      0.0312  0.1562
dyn_p0.95_reps     0.3286               7      0.0391  0.1562
```