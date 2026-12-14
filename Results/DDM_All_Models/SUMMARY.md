# Speller and DDM summary 
Phases ['Frozen_P0_causal_lp', 'Frozen_P1_causal_lp', 'Frozen_P2_causal_lp']; models ['lda', 'xdawn_lda', 'orig', 'abl', 'opt', 'rate']; seeds [42, 123]; calibrations ['gauss', 'rank']; filter causal_lp; development participants ['SBJ01', 'SBJ02'] reported separately.
Blocks with at least 5 repetitions per phase (accuracy after r repetitions uses the blocks that have r): ```                      n_blocks  n_blocks_ge5
phase                                      
Frozen_P0_causal_lp       901           901
Frozen_P1_causal_lp      3667          3504
Frozen_P2_causal_lp      2318          2285 ```
Accuracy after r <= 5 repetitions; accuracy with all repetitions is `final_acc`. DDM statistics exclude folds flagged poorly identified; folds with calibration d' <= 0.02 get no DDM fit. 
## gauss calibration, unseen participants (n = 13), mean over participants ```              auc  dprime  acc_r1  acc_r3  acc_r5   aurc  final_acc   bacc  decision_reps
model                                                                                   
lda        0.792   1.266   0.498   0.692   0.761  0.663      0.822  0.872          4.550
xdawn_lda  0.801   1.314   0.509   0.710   0.783  0.681      0.838  0.880          4.297
orig       0.664   0.645   0.279   0.400   0.478  0.391      0.560  0.757          7.186
abl        0.784   1.201   0.441   0.654   0.754  0.628      0.829  0.883          4.848
opt        0.838   1.620   0.554   0.772   0.850  0.739      0.901  0.910          3.517
rate       0.838   1.334   0.555   0.772   0.847  0.738      0.896  0.903          4.726 ``` 
## gauss calibration, all participants (n = 15), mean over participants ```              auc  dprime  acc_r1  acc_r3  acc_r5   aurc  final_acc   bacc  decision_reps
model                                                                                   
lda        0.798   1.305   0.506   0.697   0.767  0.669      0.825  0.875          4.431
xdawn_lda  0.805   1.344   0.516   0.710   0.784  0.683      0.839  0.881          4.209
orig       0.671   0.679   0.287   0.414   0.494  0.403      0.577  0.766          7.046
abl        0.788   1.225   0.448   0.658   0.757  0.632      0.832  0.885          4.763
opt        0.838   1.623   0.554   0.768   0.846  0.735      0.899  0.910          3.531
rate       0.839   1.363   0.553   0.766   0.843  0.733      0.892  0.904          4.632 ``` 
## rank calibration, unseen participants (n = 13), mean over participants ```              auc  dprime  acc_r1  acc_r3  acc_r5   aurc  final_acc   bacc  decision_reps
model                                                                                   
lda        0.792   1.228   0.499   0.689   0.760  0.661      0.821  0.875          4.607
xdawn_lda  0.801   1.258   0.509   0.707   0.783  0.679      0.838  0.883          4.419
orig       0.664   0.625   0.279   0.401   0.485  0.392      0.559  0.758          7.336
abl        0.784   1.165   0.441   0.654   0.753  0.627      0.827  0.886          4.973
opt        0.838   1.441   0.555   0.769   0.846  0.736      0.900  0.920          3.910
rate       0.838   1.441   0.554   0.768   0.850  0.737      0.901  0.917          3.862 ``` 
## rank calibration, all participants (n = 15), mean over participants ```              auc  dprime  acc_r1  acc_r3  acc_r5   aurc  final_acc   bacc  decision_reps
model                                                                                   
lda        0.798   1.253   0.507   0.694   0.766  0.667      0.825  0.878          4.515
xdawn_lda  0.805   1.279   0.516   0.708   0.785  0.682      0.840  0.885          4.353
orig       0.671   0.659   0.287   0.415   0.499  0.404      0.576  0.768          7.196
abl        0.788   1.184   0.448   0.658   0.756  0.631      0.830  0.888          4.897
opt        0.838   1.445   0.555   0.766   0.843  0.733      0.898  0.920          3.912
rate       0.839   1.445   0.552   0.762   0.847  0.732      0.898  0.916          3.864 ``` 
## Score spread and DDM fit quality ``` calib     model  frac_folds_max_score_gt_100  median_score_sd  frac_folds_ddm_suspect
gauss       abl                        0.000            1.263                   0.000
gauss       lda                        0.048            1.440                   0.010
gauss       opt                        0.000            1.730                   0.010
gauss      orig                        0.000            0.590                   0.067
gauss      rate                        0.114            2.011                   0.038
gauss xdawn_lda                        0.038            1.569                   0.019
 rank       abl                        0.000            1.263                   0.000
 rank       lda                        0.048            1.440                   0.010
 rank       opt                        0.000            1.730                   0.010
 rank      orig                        0.000            0.590                   0.081
 rank      rate                        0.114            2.011                   0.010
 rank xdawn_lda                        0.038            1.569                   0.010 ``` 
## Paired comparisons across participants (unseen group; Holm over the 13 metrics within each comparison)
### gauss: opt - lda ```        metric  n_participants  mean_diff  n_first_higher  p_wilcoxon  p_holm
          auc              13     0.0454              10      0.0034  0.0195
       acc_r5              13     0.0883              11      0.0024  0.0195
    final_acc              13     0.0795              11      0.0024  0.0195
         bacc              13     0.0374              12      0.0005  0.0063
decision_reps              13    -1.0338               2      0.0012  0.0146 ```
### gauss: opt - xdawn_lda ```        metric  n_participants  mean_diff  n_first_higher  p_wilcoxon  p_holm
          auc              13     0.0364              10      0.0046  0.0186
       acc_r5              13     0.0666              11      0.0012  0.0122
    final_acc              13     0.0632              12      0.0005  0.0063
         bacc              13     0.0299              12      0.0005  0.0063
decision_reps              13    -0.7804               2      0.0017  0.0122 ```
### gauss: opt - orig ```        metric  n_participants  mean_diff  n_first_higher  p_wilcoxon  p_holm
          auc              13     0.1735              13      0.0002  0.0032
       acc_r5              13     0.3712              13      0.0002  0.0032
    final_acc              13     0.3408              13      0.0002  0.0032
         bacc              13     0.1530              13      0.0002  0.0032
decision_reps              13    -3.6699               0      0.0002  0.0032 ```
### gauss: opt - abl ```        metric  n_participants  mean_diff  n_first_higher  p_wilcoxon  p_holm
          auc              13     0.0534              13      0.0002  0.0032
       acc_r5              13     0.0959              13      0.0002  0.0032
    final_acc              13     0.0719              13      0.0002  0.0032
         bacc              13     0.0264              13      0.0002  0.0032
decision_reps              13    -1.3320               0      0.0002  0.0032 ```
### gauss: abl - orig ```        metric  n_participants  mean_diff  n_first_higher  p_wilcoxon  p_holm
          auc              13     0.1202              13      0.0002  0.0032
       acc_r5              13     0.2754              13      0.0002  0.0032
    final_acc              13     0.2688              13      0.0002  0.0032
         bacc              13     0.1267              13      0.0002  0.0032
decision_reps              13    -2.3380               0      0.0002  0.0032 ```
### gauss: opt - rate ```        metric  n_participants  mean_diff  n_first_higher  p_wilcoxon  p_holm
          auc              13    -0.0005               5      0.5417  1.0000
       acc_r5              13     0.0024               8      0.4548  1.0000
    final_acc              13     0.0057              11      0.0479  0.3350
         bacc              13     0.0066               7      0.3757  1.0000
decision_reps              13    -1.2095               0      0.0002  0.0032 ```
### gauss: rate - lda ```        metric  n_participants  mean_diff  n_first_higher  p_wilcoxon  p_holm
          auc              13     0.0459              10      0.0034  0.0342
       acc_r5              13     0.0859              10      0.0034  0.0342
    final_acc              13     0.0738              11      0.0024  0.0293
         bacc              13     0.0308              12      0.0005  0.0063
decision_reps              13     0.1757               6      0.8394  0.9946 ```
### gauss: abl - lda ```        metric  n_participants  mean_diff  n_first_higher  p_wilcoxon  p_holm
          auc              13    -0.0080               5      0.1909  1.0000
       acc_r5              13    -0.0076               7      0.7354  1.0000
    final_acc              13     0.0075               8      0.5417  1.0000
         bacc              13     0.0110               8      0.1272  0.8904
decision_reps              13     0.2982              10      0.1099  0.8789 ```
### rank: opt - lda ```        metric  n_participants  mean_diff  n_first_higher  p_wilcoxon  p_holm
          auc              13     0.0454              10      0.0034  0.0308
       acc_r5              13     0.0863              10      0.0034  0.0308
    final_acc              13     0.0796              11      0.0024  0.0293
         bacc              13     0.0455              12      0.0005  0.0063
decision_reps              13    -0.6975               3      0.0061  0.0308 ```
### rank: opt - xdawn_lda ```        metric  n_participants  mean_diff  n_first_higher  p_wilcoxon  p_holm
          auc              13     0.0364              10      0.0046  0.0278
       acc_r5              13     0.0630              12      0.0012  0.0134
    final_acc              13     0.0623              11      0.0024  0.0195
         bacc              13     0.0372              12      0.0005  0.0063
decision_reps              13    -0.5089               3      0.0061  0.0305 ```
### rank: opt - orig ```        metric  n_participants  mean_diff  n_first_higher  p_wilcoxon  p_holm
          auc              13     0.1735              13      0.0002  0.0032
       acc_r5              13     0.3615              13      0.0002  0.0032
    final_acc              13     0.3415              13      0.0002  0.0032
         bacc              13     0.1624              13      0.0002  0.0032
decision_reps              13    -3.4264               0      0.0002  0.0032 ```
### rank: opt - abl ```        metric  n_participants  mean_diff  n_first_higher  p_wilcoxon  p_holm
          auc              13     0.0534              13      0.0002  0.0032
       acc_r5              13     0.0935              13      0.0002  0.0032
    final_acc              13     0.0731              13      0.0002  0.0032
         bacc              13     0.0341              13      0.0002  0.0032
decision_reps              13    -1.0629               0      0.0002  0.0032 ```
### rank: abl - orig ```        metric  n_participants  mean_diff  n_first_higher  p_wilcoxon  p_holm
          auc              13     0.1202              13      0.0002  0.0032
       acc_r5              13     0.2680              13      0.0002  0.0032
    final_acc              13     0.2684              13      0.0002  0.0032
         bacc              13     0.1283              13      0.0002  0.0032
decision_reps              13    -2.3635               0      0.0002  0.0032 ```
### rank: opt - rate ```        metric  n_participants  mean_diff  n_first_higher  p_wilcoxon  p_holm
          auc              13    -0.0005               5      0.5417  1.0000
       acc_r5              13    -0.0042               5      0.4143  1.0000
    final_acc              13    -0.0008               7      0.6848  1.0000
         bacc              13     0.0036              10      0.0266  0.3193
decision_reps              13     0.0472               9      0.0803  0.7229 ```
### rank: rate - lda ```        metric  n_participants  mean_diff  n_first_higher  p_wilcoxon  p_holm
          auc              13     0.0459              10      0.0034  0.0244
       acc_r5              13     0.0904              11      0.0017  0.0205
    final_acc              13     0.0804              11      0.0024  0.0244
         bacc              13     0.0419              13      0.0002  0.0032
decision_reps              13    -0.7447               3      0.0034  0.0244 ```
### rank: abl - lda ```        metric  n_participants  mean_diff  n_first_higher  p_wilcoxon  p_holm
          auc              13    -0.0080               5      0.1909  1.0000
       acc_r5              13    -0.0072               6      0.6848  1.0000
    final_acc              13     0.0065               8      0.5417  1.0000
         bacc              13     0.0114              10      0.1272  0.8904
decision_reps              13     0.3654              10      0.0574  0.5737 ```
 Not included in this script: onset latency and t90 (need E(t) regenerated from checkpoints) and the odd/even block cross-check.