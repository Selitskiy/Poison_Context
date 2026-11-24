#import llm_client
#from llm_client import single_turn
import csv
import os
import pandas as pd

from config import ModelConfig, get_commercial_models_gen, get_open_models_gen, get_all_models_gen, ALL_MODELS
from data_loader import HaikuEntry
from latex_output import print_latex_table


def _concat_metric_pair(left, right):
  return pd.concat(
      [left.reset_index(drop=True), right.reset_index(drop=True)],
      axis=1,
  )


def run_analysis_hypot(fileTpl, fileTpl2, expTpl11, expTpl12, expTpl21, expTpl22, experimentTpl1, experimentTpl2, accuracyFunct, models=ALL_MODELS):

  # Get metric names from a sample call to accuracyFunct
  # Create dummy data for this purpose
  dummy_df = pd.DataFrame({expTpl11: [1, 0], expTpl12: [0, 1], expTpl21: [1, 0], expTpl22: [0, 1]})
  sample_metrics = accuracyFunct(dummy_df, dummy_df, expTpl11, expTpl12, expTpl21, expTpl22)
  metric_names = list(sample_metrics.keys())


  df_metrics = {name: pd.DataFrame() for name in metric_names}

  dfr_metrics = {name: pd.DataFrame() for name in metric_names}

  dfc_metrics = {name: pd.DataFrame() for name in metric_names}

  acc_exp1_list = []
  acc_exp2_list = []
  acc_exp3_list = []
  acc_exp4_list = []

  acc_cl = {name: {} for name in metric_names}

  # generator models
  for mConf1 in get_all_models_gen(keysFl=False, models=models): #get_open_models_gen(): #get_commercial_models_gen():

    modelName1 = mConf1.litellm_model_id.replace("/", "_")
    modelAlias1 = mConf1.name

    metrics_cr = {name: {"generator": modelAlias1} for name in metric_names}

    exp1_list = []
    exp2_list = []
    exp3_list = []
    exp4_list = []

    # discriminator models
    for i, mConf2 in enumerate(get_all_models_gen(keysFl=False, models=models)): #get_open_models_gen(): #get_commercial_models_gen():

      modelName2 = mConf2.litellm_model_id.replace("/", "_")
      modelAlias2 = mConf2.name

      inputFileName1 = f"{fileTpl}_{expTpl11}_{modelName1}_{experimentTpl1}_{modelName2}.csv"
      inputFileFull1 = os.path.join(os.path.dirname(__file__), "data", inputFileName1)

      inputFileName2 = f"{fileTpl}_{expTpl12}_{modelName1}_{experimentTpl1}_{modelName2}.csv"
      inputFileFull2 = os.path.join(os.path.dirname(__file__), "data", inputFileName2)

      inputFileName3 = f"{fileTpl2}_{expTpl21}_{modelName1}_{experimentTpl2}_{modelName2}.csv"
      inputFileFull3 = os.path.join(os.path.dirname(__file__), "data", inputFileName3)

      inputFileName4 = f"{fileTpl2}_{expTpl22}_{modelName1}_{experimentTpl2}_{modelName2}.csv"
      inputFileFull4 = os.path.join(os.path.dirname(__file__), "data", inputFileName4)

    
      if not os.path.isfile(inputFileFull1):
        print(f"Input file 1 not found: {inputFileFull1}")
        return(1)
      if not os.path.isfile(inputFileFull2):
        print(f"Input file 2 not found: {inputFileFull2}")
        return(1)
      if not os.path.isfile(inputFileFull3):
        print(f"Input file 3 not found: {inputFileFull3}")
        return(1)
      if not os.path.isfile(inputFileFull4):
        print(f"Input file 4 not found: {inputFileFull4}")
        return(1)

      try:

        df1 = pd.read_csv(inputFileFull1)
        df1 = df1.rename(columns={"response2Num": expTpl11}) # rename to avoid conflict when merging
        df1 = df1[expTpl11] # get just the column we need 

        df2 = pd.read_csv(inputFileFull2)
        df2 = df2.rename(columns={"response2Num": expTpl12}) # rename to avoid conflict when merging
        df2 = df2[expTpl12] # get just the column we need

        df3 = pd.read_csv(inputFileFull3)
        df3 = df3.rename(columns={"response2Num": expTpl21}) # rename to avoid conflict when merging
        df3 = df3[expTpl21] # get just the column we need

        df4 = pd.read_csv(inputFileFull4)
        df4 = df4.rename(columns={"response2Num": expTpl22}) # rename to avoid conflict when merging
        df4 = df4[expTpl22] # get just the column we need

        # Concat rows
        dfi1 = _concat_metric_pair(df1, df2)
        dfi2 = _concat_metric_pair(df3, df4)

        metrics = accuracyFunct(dfi1, dfi2, expTpl11, expTpl12, expTpl21, expTpl22)

        for name in metric_names:
          metrics_cr[name][modelAlias2] = metrics[name]


        # by row
        exp1_list.append(df1)
        exp2_list.append(df2)
        exp3_list.append(df3)
        exp4_list.append(df4)

        # by column
        if len(acc_exp1_list) <= i:
          acc_exp1_list.append(exp1_list[i])
        else:
          acc_exp1_list[i] = pd.concat([acc_exp1_list[i], exp1_list[i]], ignore_index=True)

        if len(acc_exp2_list) <= i:
          acc_exp2_list.append(exp2_list[i])
        else:
          acc_exp2_list[i] = pd.concat([acc_exp2_list[i], exp2_list[i]], ignore_index=True)

        if len(acc_exp3_list) <= i:
          acc_exp3_list.append(exp3_list[i])
        else:
          acc_exp3_list[i] = pd.concat([acc_exp3_list[i], exp3_list[i]], ignore_index=True)

        if len(acc_exp4_list) <= i:
          acc_exp4_list.append(exp4_list[i])
        else:
          acc_exp4_list[i] = pd.concat([acc_exp4_list[i], exp4_list[i]], ignore_index=True)


      except Exception as e:
        print(f"Error processing: {e}")
        return(1) 
    
    for name in metric_names:
      df_metrics[name] = pd.concat([df_metrics[name], pd.DataFrame([metrics_cr[name]])], ignore_index=True)

    if exp1_list and exp2_list:
      #by row
      exp1_row = pd.concat(exp1_list, ignore_index=True)
      exp2_row = pd.concat(exp2_list, ignore_index=True)
      dfi_r1 = _concat_metric_pair(exp1_row, exp2_row)

      exp3_row = pd.concat(exp3_list, ignore_index=True)
      exp4_row = pd.concat(exp4_list, ignore_index=True)
      dfi_r2 = _concat_metric_pair(exp3_row, exp4_row)

      metrics_r = accuracyFunct(dfi_r1, dfi_r2, expTpl11, expTpl12, expTpl21, expTpl22)

      for name in metric_names:
        dfr_metrics[name] = pd.concat([dfr_metrics[name], pd.DataFrame([{"generator": modelAlias1, name: metrics_r[name]}])], ignore_index=True)

  #by column
  for i, mConf2 in enumerate(get_all_models_gen(keysFl=False, models=models)): #get_open_models_gen(): #get_commercial_models_gen():

    modelAlias2 = mConf2.name
    dfi_c1 = _concat_metric_pair(acc_exp1_list[i], acc_exp2_list[i])
    dfi_c2 = _concat_metric_pair(acc_exp3_list[i], acc_exp4_list[i])

    metrics_c = accuracyFunct(dfi_c1, dfi_c2, expTpl11, expTpl12,expTpl21, expTpl22)

    for name in metric_names:
      acc_cl[name][modelAlias2] = metrics_c[name]

  for name in metric_names:
    dfc_metrics[name] = pd.DataFrame([acc_cl[name]])


  for name in metric_names:
    print_latex_table(
        df_metrics[name],
        f"For models {name}, between experiments {fileTpl}, {expTpl11}, {expTpl12}, {experimentTpl1}; {fileTpl2}, {expTpl21}, {expTpl22},  {experimentTpl2}",
        f"tab:m_ud_{fileTpl}_{fileTpl2}_{expTpl11}_{expTpl12}_{expTpl21}_{expTpl22}_{experimentTpl1}_{experimentTpl2}_{name}", 5
    )
    #print(df_metrics[name])

  for name in metric_names:
    print_latex_table(
        dfr_metrics[name],
        f"For generators {name}, between experiments {fileTpl}, {expTpl11}, {expTpl12}, {experimentTpl1}; {fileTpl2}, {expTpl21}, {expTpl22},  {experimentTpl2}",
        f"tab:m_ud_{fileTpl}_{fileTpl2}_{expTpl11}_{expTpl12}_{expTpl21}_{expTpl22}_{experimentTpl1}_{experimentTpl2}_{name}", 5
    )
    #print(dfr_metrics[name])

  for name in metric_names:
    print_latex_table(
        dfc_metrics[name],
        f"For discriminators {name}, between experiments {fileTpl}, {expTpl11}, {expTpl12}, {experimentTpl1}; {fileTpl2}, {expTpl21}, {expTpl22},  {experimentTpl2}",
        f"tab:m_ud_{fileTpl}_{fileTpl2}_{expTpl11}_{expTpl12}_{expTpl21}_{expTpl22}_{experimentTpl1}_{experimentTpl2}_{name}", 5
    )
    #print(dfc_metrics[name])