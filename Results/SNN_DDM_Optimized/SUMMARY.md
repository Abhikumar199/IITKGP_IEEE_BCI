# Transfer run log

```
optimized config 588406de: {'n_layers': 1, 'readout': 'perstep', 'temporal': 'deriv', 'ms': True}
CAUSALITY of preprocessing (zero-phase sosfiltfilt): NOT CAUSAL. Mean share of squared filter weight on FUTURE raw samples = 0.12 (range 0.06-0.21); weights >5% of peak reach 724 ms ahead on average (max 1136 ms). Onset latency and t90 are therefore NOT causal with respect to raw EEG.
Derivative feature: np.diff with prepend (backward difference). Multiscale input: left-padded causal convolutions.
optimized model: checkpoint re-inference matches saved scores (largest abs difference 0); model-level causality test passed on all 14 folds.
WARNING: original Adaptive-LIF checkpoints do NOT reproduce the saved scores in 28 of 28 fold-seed runs. AUC, LLR, speller and DDM for the original model use the SAVED diagnostic scores. Its E(t) (curves, onset, t90) is dropped, and the probe describes the checkpoints, not necessarily the models behind the saved scores.
     fold  seed  max_abs_diff  median_abs_diff  frac_epochs_diff_gt_0p001   corr  auc_saved  auc_from_checkpoint
SBJ01/S01    42        0.1750              0.0                     0.2095 0.9995     0.6800               0.6793
SBJ01/S01   123        0.1364              0.0                     0.2285 0.9995     0.6743               0.6741
SBJ01/S02    42        0.2265              0.0                     0.2266 0.9996     0.6595               0.6596
SBJ01/S02   123        0.1430              0.0                     0.1968 0.9996     0.6470               0.6469
SBJ01/S03    42        0.1546              0.0                     0.1718 0.9994     0.6374               0.6379
SBJ01/S03   123        0.1438              0.0                     0.1543 0.9994     0.6032               0.6028
SBJ01/S04    42        0.0940              0.0                     0.1615 0.9993     0.6283               0.6281
SBJ01/S04   123        0.1586              0.0                     0.1875 0.9993     0.6458               0.6463
SBJ01/S05    42        0.1759              0.0                     0.1742 0.9995     0.6512               0.6510
SBJ01/S05   123        0.1819              0.0                     0.2042 0.9995     0.6585               0.6588
SBJ01/S06    42        0.2471              0.0                     0.2043 0.9994     0.6604               0.6604
SBJ01/S06   123        0.1840              0.0                     0.2007 0.9992     0.6460               0.6462
SBJ01/S07    42        0.1952              0.0                     0.2216 0.9992     0.6137               0.6138
SBJ01/S07   123        0.1994              0.0                     0.1995 0.9993     0.6081               0.6078
SBJ02/S01    42        0.1774              0.0                     0.1844 0.9998     0.5454               0.5452
SBJ02/S01   123        0.1351              0.0                     0.1537 0.9998     0.5723               0.5725
SBJ02/S02    42        0.3227              0.0                     0.3142 0.9989     0.7570               0.7574
SBJ02/S02   123        0.0935              0.0                     0.1698 0.9997     0.5895               0.5895
SBJ02/S03    42        0.0893              0.0                     0.1819 0.9997     0.5750               0.5750
SBJ02/S03   123        0.2386              0.0                     0.3442 0.9992     0.7648               0.7648
SBJ02/S04    42        0.1117              0.0                     0.1570 0.9997     0.5793               0.5801
SBJ02/S04   123        0.1424              0.0                     0.2095 0.9989     0.6229               0.6233
SBJ02/S05    42        0.1070              0.0                     0.1536 0.9997     0.5762               0.5761
SBJ02/S05   123        0.1043              0.0                     0.1539 0.9996     0.5829               0.5832
SBJ02/S06    42        0.0893              0.0                     0.1562 0.9997     0.5722               0.5720
SBJ02/S06   123        0.0342              0.0                     0.1870 0.9987     0.4973               0.4955
SBJ02/S07    42        0.1500              0.0                     0.2392 0.9992     0.5919               0.5918
SBJ02/S07   123        0.1117              0.0                     0.2003 0.9993     0.5806               0.5801
84 per-fold test AUCs match final_metrics_per_fold.csv (largest difference 1e-16).
DDM fits flagged as poorly identified (|v| > 5, or a far from THETA/d'), out of 14 per cell. Do not report their parameters as estimates:
subject  model   
SBJ01    lda         0
         snn_opt     0
         snn_orig    0
SBJ02    lda         0
         snn_opt     0
         snn_orig    3
SBJ01 held-out AUC: lda 0.780, snn_orig 0.644, snn_opt 0.757
SBJ02 held-out AUC: lda 0.890, snn_orig 0.601, snn_opt 0.919

Mean ± SD over 7 sessions (seeds averaged first):
                    SBJ01/lda  SBJ01/snn_orig     SBJ01/snn_opt       SBJ02/lda   SBJ02/snn_orig     SBJ02/snn_opt
auc             0.780 ± 0.049   0.644 ± 0.023     0.757 ± 0.045   0.890 ± 0.022    0.601 ± 0.053     0.919 ± 0.023
dprime          1.116 ± 0.098   0.515 ± 0.080     1.029 ± 0.101   1.982 ± 0.123    0.383 ± 0.199     2.209 ± 0.089
acc_r1          0.393 ± 0.112   0.202 ± 0.030     0.327 ± 0.067   0.751 ± 0.085    0.212 ± 0.095     0.766 ± 0.070
acc_r5          0.722 ± 0.110   0.383 ± 0.057     0.645 ± 0.126   0.906 ± 0.029    0.331 ± 0.130     0.975 ± 0.021
aurc            0.571 ± 0.114   0.303 ± 0.045     0.508 ± 0.104   0.859 ± 0.044    0.284 ± 0.116     0.912 ± 0.039
final_acc       0.786 ± 0.095   0.502 ± 0.080     0.757 ± 0.110   0.926 ± 0.040    0.389 ± 0.139     0.989 ± 0.017
v_target        0.389 ± 0.200   0.190 ± 0.089     0.369 ± 0.186   0.915 ± 0.086   -0.420 ± 1.420     1.113 ± 0.383
v_nontarget    -0.496 ± 0.092  -0.211 ± 0.059    -0.445 ± 0.049  -0.942 ± 0.062   -1.878 ± 3.113    -1.016 ± 0.110
a_fit           2.532 ± 0.457   5.450 ± 0.615     2.725 ± 0.292   1.431 ± 0.214  47.282 ± 61.371     1.248 ± 0.162
decision_reps   4.986 ± 0.497   7.981 ± 0.970     5.496 ± 0.502   2.287 ± 0.212    7.672 ± 1.331     1.980 ± 0.151
bacc            0.853 ± 0.062   0.744 ± 0.032     0.852 ± 0.060   0.935 ± 0.014    0.665 ± 0.084     0.965 ± 0.017
onset_ms            nan ± nan       nan ± nan  242.286 ± 91.996       nan ± nan        nan ± nan  168.000 ± 43.818
t90_ms              nan ± nan       nan ± nan  562.286 ± 17.105       nan ± nan        nan ± nan  573.714 ± 12.829
peak_auc            nan ± nan       nan ± nan     0.757 ± 0.045       nan ± nan        nan ± nan     0.919 ± 0.023

Paired Wilcoxon (n=7, smallest possible two-sided p = 0.0156; descriptive):
subject         comparison        metric  n_sessions  mean_opt  mean_ref  mean_diff  sd_diff  sessions_opt_higher  p_wilcoxon  p_holm
  SBJ01      snn_opt - lda           auc           7    0.7568    0.7797    -0.0229   0.0114                    0      0.0156  0.1562
  SBJ01      snn_opt - lda        dprime           7    1.0290    1.1163    -0.0872   0.0609                    0      0.0156  0.1562
  SBJ01      snn_opt - lda        acc_r1           7    0.3272    0.3926    -0.0654   0.0618                    2      0.0781  0.2344
  SBJ01      snn_opt - lda        acc_r3           7    0.5338    0.5780    -0.0442   0.0272                    0      0.0312  0.1562
  SBJ01      snn_opt - lda        acc_r5           7    0.6454    0.7219    -0.0765   0.0396                    0      0.0156  0.1562
  SBJ01      snn_opt - lda          aurc           7    0.5080    0.5707    -0.0628   0.0217                    0      0.0156  0.1562
  SBJ01      snn_opt - lda     final_acc           7    0.7572    0.7862    -0.0290   0.0426                    2      0.0938  0.2344
  SBJ01      snn_opt - lda     drift_sep           7    0.8147    0.8857    -0.0710   0.0581                    0      0.0156  0.1562
  SBJ01      snn_opt - lda decision_reps           7    5.4955    4.9861     0.5094   0.4020                    6      0.0312  0.1562
  SBJ01      snn_opt - lda          bacc           7    0.8520    0.8527    -0.0007   0.0165                    2      0.8438  0.8438
  SBJ01 snn_opt - snn_orig           auc           7    0.7568    0.6438     0.1130   0.0402                    7      0.0156  0.1562
  SBJ01 snn_opt - snn_orig        dprime           7    1.0290    0.5148     0.5143   0.0841                    7      0.0156  0.1562
  SBJ01 snn_opt - snn_orig        acc_r1           7    0.3272    0.2017     0.1255   0.0789                    6      0.0312  0.1562
  SBJ01 snn_opt - snn_orig        acc_r3           7    0.5338    0.3189     0.2149   0.1058                    7      0.0156  0.1562
  SBJ01 snn_opt - snn_orig        acc_r5           7    0.6454    0.3827     0.2627   0.1153                    7      0.0156  0.1562
  SBJ01 snn_opt - snn_orig          aurc           7    0.5080    0.3027     0.2052   0.0929                    7      0.0156  0.1562
  SBJ01 snn_opt - snn_orig     final_acc           7    0.7572    0.5023     0.2549   0.1310                    7      0.0156  0.1562
  SBJ01 snn_opt - snn_orig     drift_sep           7    0.8147    0.4007     0.4141   0.1761                    7      0.0156  0.1562
  SBJ01 snn_opt - snn_orig decision_reps           7    5.4955    7.9811    -2.4856   0.7479                    0      0.0156  0.1562
  SBJ01 snn_opt - snn_orig          bacc           7    0.8520    0.7439     0.1081   0.0682                    6      0.0312  0.1562
  SBJ02      snn_opt - lda           auc           7    0.9188    0.8904     0.0284   0.0133                    7      0.0156  0.1562
  SBJ02      snn_opt - lda        dprime           7    2.2085    1.9821     0.2265   0.0676                    7      0.0156  0.1562
  SBJ02      snn_opt - lda        acc_r1           7    0.7659    0.7513     0.0146   0.0504                    4      0.5625  0.5625
  SBJ02      snn_opt - lda        acc_r3           7    0.9506    0.8908     0.0598   0.0413                    7      0.0156  0.1562
  SBJ02      snn_opt - lda        acc_r5           7    0.9753    0.9062     0.0691   0.0243                    7      0.0156  0.1562
  SBJ02      snn_opt - lda          aurc           7    0.9122    0.8588     0.0534   0.0327                    7      0.0156  0.1562
  SBJ02      snn_opt - lda     final_acc           7    0.9886    0.9259     0.0627   0.0371                    7      0.0156  0.1562
  SBJ02      snn_opt - lda     drift_sep           7    2.1283    1.8570     0.2713   0.3798                    6      0.0469  0.1562
  SBJ02      snn_opt - lda decision_reps           7    1.9797    2.2872    -0.3075   0.1831                    0      0.0156  0.1562
  SBJ02      snn_opt - lda          bacc           7    0.9651    0.9349     0.0302   0.0171                    6      0.0312  0.1562
  SBJ02 snn_opt - snn_orig           auc           7    0.9188    0.6005     0.3182   0.0551                    7      0.0156  0.1562
  SBJ02 snn_opt - snn_orig        dprime           7    2.2085    0.3826     1.8260   0.1598                    7      0.0156  0.1562
  SBJ02 snn_opt - snn_orig        acc_r1           7    0.7659    0.2120     0.5539   0.1164                    7      0.0156  0.1562
  SBJ02 snn_opt - snn_orig        acc_r3           7    0.9506    0.2881     0.6625   0.1312                    7      0.0156  0.1562
  SBJ02 snn_opt - snn_orig        acc_r5           7    0.9753    0.3310     0.6444   0.1290                    7      0.0156  0.1562
  SBJ02 snn_opt - snn_orig          aurc           7    0.9122    0.2843     0.6278   0.1195                    7      0.0156  0.1562
  SBJ02 snn_opt - snn_orig     final_acc           7    0.9886    0.3893     0.5993   0.1362                    7      0.0156  0.1562
  SBJ02 snn_opt - snn_orig     drift_sep           7    2.1283    1.4587     0.6696   2.2972                    5      0.8125  0.8125
  SBJ02 snn_opt - snn_orig decision_reps           7    1.9797    7.6725    -5.6928   1.3270                    0      0.0156  0.1562
  SBJ02 snn_opt - snn_orig          bacc           7    0.9651    0.6652     0.2999   0.0875                    7      0.0156  0.1562

Odd/even block cross-check:
                  blocks  even_rep_accuracy  auc_margin  drift_correct  drift_incorrect
subject model                                                                          
SBJ01   lda        452.0              0.624       0.678          0.802            0.304
        snn_opt    452.0              0.582       0.653          0.638            0.288
        snn_orig   452.0              0.377       0.563          0.173            0.105
SBJ02   lda        449.0              0.886       0.850          2.394           -0.521
        snn_opt    449.0              0.943       0.641          2.577            1.610
        snn_orig   449.0              0.281       0.640          0.217            0.056
Matched probe control (validation AUC, mean over 7 sessions):
         raw_200feat  raw_10bins_80feat  L1spikes_10bins_640feat  L1spikes_10bins_PCA80
subject                                                                                
SBJ01          0.783              0.762                    0.696                  0.683
SBJ02          0.904              0.886                    0.831                  0.816
```
