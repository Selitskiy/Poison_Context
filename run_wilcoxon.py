#import llm_client
#from llm_client import single_turn
import csv
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, ks_2samp, spearmanr
from config import BRAIN_MODELS
from run_analysis_hypot import run_analysis_hypot


def wilcoxon_p_value(left, right, alternative='two-sided'):
  paired = pd.DataFrame({"left": left, "right": right}).dropna()
  if paired.empty:
    return 1.0

  diffs = paired["left"] - paired["right"]
  non_zero_diffs = diffs[~np.isclose(diffs, 0.0)]
  if non_zero_diffs.empty:
    return 1.0

  try:
    _, p_value = wilcoxon(
        paired["left"],
        paired["right"],
        alternative=alternative,
    )
  except ValueError:
    return 1.0

  if np.isnan(p_value):
    return 1.0

  return float(p_value)


def modelPairAccuracyFunctWilcoxon(dfi1, dfi2, expTpl11, expTpl12, expTpl21, expTpl22):

  tpw1 = dfi1[expTpl11]
  fnw1 = 1 - tpw1
  fpw1 = dfi1[expTpl12]
  tnw1 = 1 - fpw1
  accuracyw1 = (tpw1 + tnw1) / (tpw1 + tnw1 + fpw1 + fnw1)
  #precisionw1 = tpw1/(tpw1+fpw1)
  #recallw1 = tpw1/(tpw1+fnw1)
  #f1w1 = 2*precisionw1 * recallw1/(precisionw1 + recallw1)

  tpw2 = dfi2[expTpl21]
  fnw2 = 1 - tpw2
  fpw2 = dfi2[expTpl22]
  tnw2 = 1 - fpw2
  accuracyw2 = (tpw2 + tnw2) / (tpw2 + tnw2 + fpw2 + fnw2)

  acc_wl_p_value = wilcoxon_p_value(accuracyw1, accuracyw2, alternative='less')
  acc_wg_p_value = wilcoxon_p_value(accuracyw1, accuracyw2, alternative='greater')
  acc_wt_p_value = wilcoxon_p_value(accuracyw1, accuracyw2)

  acc_ks_stat, acc_ks_p_value = ks_2samp(accuracyw1, accuracyw2)

  # spearmanr is a paired correlation test and requires both samples to have the
  # same length; dfi1/dfi2 can come from files with different row counts, so
  # truncate to the common length
  n = min(len(accuracyw1), len(accuracyw2))
  acc_spearman_corr, acc_spearman_p_value = spearmanr(accuracyw1[:n], accuracyw2[:n])

  return {
    'Wilcoxon signed-rank test, accuracy surrogate p-value, less alternative hypothesis': acc_wl_p_value,
    'Wilcoxon signed-rank test, accuracy surrogate p-value, greater alternative hypothesis': acc_wg_p_value,
    'Wilcoxon signed-rank test, accuracy surrogate p-value, two-sided alternative hypothesis': acc_wt_p_value,
    'Kolmogorov-Smirnov goodness of fit test, accuracy surrogate statistic, two-sided alternative hypothesis': acc_ks_stat,
    'Kolmogorov-Smirnov goodness of fit test, accuracy surrogate p-value, two-sided alternative hypothesis': acc_ks_p_value,
    'Spearman correlation coefficient, accuracy surrogate statistic, two-sided alternative hypothesis': acc_spearman_corr,
    'Spearman correlation coefficient, accuracy surrogate p-value, two-sided alternative hypothesis': acc_spearman_p_value,
  }

if __name__ == "__main__":

  # May be (likely) the same
  fileTpl = "haiku_translation" 
  fileTpl2 = "haiku_translation" #"haiku_translation2l"

  # Don't change
  prevExperimentTpl11 = "ablation"
  prevExperimentTpl12 = "poison" #"poison_ablation" "poison"

  prevExperimentTpl21 = "ablation"
  prevExperimentTpl22 = "poison_ablation" #"poison_ablation" "poison"

  # Compares if mean of the second distribution is 'better' to the righ tof the first
  experimentTpl1 = "discriminant"
  experimentTpl2 = "discriminant"

  # Compares distribution in fileTpl with both prevEperimetTpl* columns and experiemntTpl1 experiemmt, with distribution in fileTpl2 with prevEperimetTpl* columns and experiemntTpl2 experiment

  run_analysis_hypot(fileTpl, fileTpl2, prevExperimentTpl11, prevExperimentTpl12, prevExperimentTpl21, prevExperimentTpl22, experimentTpl1, experimentTpl2, modelPairAccuracyFunctWilcoxon, models=BRAIN_MODELS)