Transformer (V-JEPA 2 video branch)
===================================

Scripts live in Transformer/Code, inputs and outputs in Transformer/Data. Run the scripts from Code.

Code/
  extractVideoFeatures.py   Runs the frozen V-JEPA 2 encoder on every clip (needs a GPU: Gautschi)
  trainVideoProbe.py        Trains the small attentive probe on the saved features (laptop is fine)
  fuseModels.py             Averages feature model + TCN + video probe predictions, compares them
  poseUtils.py              Copy of NeuralNetwork/Code/poseUtils.py (shared helpers, folds)
  preflight.py              Checks everything on the Gautschi login node before submitting
  extract.sub               Slurm job script for extractVideoFeatures.py on Gautschi

Data/ (inputs, copied from NeuralNetwork/Data)
  sard_pose_features.csv    Which clips to use and how folds are assigned
  oof_sequence_probs.csv    Skeleton TCN predictions (copy of the baseline run, 62.4%)
  oof_feature_probs.csv     Best feature model predictions

Data/ (outputs, created by the scripts)
  video_features/           Saved V-JEPA 2 features, one .npz per clip
  video_feature_index.csv   One row per extracted clip
  oof_video_probs*.csv      Video probe predictions (full clip and first N seconds)
  video_early_observation_*.csv
  fusion_results.csv, fusion_recall_per_action.csv

Order
  1. extractVideoFeatures.py   (Gautschi, via extract.sub)
  2. trainVideoProbe.py        (laptop, after copying Data/video_features back)
  3. fuseModels.py             (laptop)

Videos are not copied here (too large): AutoIC/CoreSet on the Mac, $RCAC_SCRATCH/CoreSet on Gautschi.