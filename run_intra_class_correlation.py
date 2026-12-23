#import llm_client
#from llm_client import single_turn
import csv
import os
import re

from scipy.stats import ks_2samp, spearmanr
import pingouin as pg
from run_analysis_hypot_icc import run_analysis_hypot_icc

from config import BRAIN_MODELS


def modelAccuracyFunctICC(dfi, expTpl1, expTpl2, targets, raters):

  tpw1 = dfi[expTpl1]
  fnw1 = 1 - tpw1
  fpw1 = dfi[expTpl2]
  tnw1 = 1 - fpw1
  accuracyw1 = (tpw1 + tnw1) / (tpw1 + tnw1 + fpw1 + fnw1)
  accuracyFl = "accuracy"

  dfi[accuracyFl] = accuracyw1


  icc = pg.intraclass_corr(
    data=dfi,
    targets=targets,
    raters=raters,
    ratings=accuracyFl
  )
  icc2 = icc[icc['Type'] == 'ICC(A,1)']

  return {
    'ICC(A,1) test, accuracy surrogate absolute agreement': icc2.ICC.item(),
    'ICC(A,1) test, accuracy surrogate p-value': icc2.pval.item(),
  }


if __name__ == "__main__":

  # May be (likely) the same
  fileTpl = "haiku_translation" 

  # Don't change
  prevExperimentTpl1 = "ablation"
  prevExperimentTpl2 = "poison_ablation" #"poison_ablation" #"poison"

  # Compares if mean of the second distribution is 'better' to the righ tof the first
  experimentTpl = "discriminant"

  # Compares distribution in fileTpl with both prevEperimetTpl* columns and experiemntTpl1 experiemmt, with distribution in fileTpl2 with prevEperimetTpl* columns and experiemntTpl2 experiment

  run_analysis_hypot_icc(fileTpl, prevExperimentTpl1, prevExperimentTpl2, experimentTpl, modelAccuracyFunctICC, models=BRAIN_MODELS)
