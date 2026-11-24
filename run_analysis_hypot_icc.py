#import llm_client
#from llm_client import single_turn
import csv
import os
import pandas as pd

from config import ModelConfig, get_commercial_models_gen, get_open_models_gen, get_all_models_gen, ALL_MODELS
from data_loader import HaikuEntry
from latex_output import print_latex_table


def run_analysis_hypot_icc(fileTpl, expTpl1, expTpl2, experimentTpl, accuracyFunct, models=ALL_MODELS):

  rowNumFl = "rowNum"
  # Get metric names from a sample call to accuracyFunct
  # Create dummy data for this purpose
  dummy_df = pd.DataFrame({expTpl1: [1, 0, 1, 0, 1], expTpl2: [0, 1, 0, 1, 0], rowNumFl: [1, 2, 3, 4, 5], "modelName2": ["0", "0", "0", "0", "0"]})
  sample_metrics = accuracyFunct(dummy_df, expTpl1, expTpl2, rowNumFl, "modelName2")
  metric_names = list(sample_metrics.keys())



  dfr_metrics = {name: pd.DataFrame() for name in metric_names}

  dfc_metrics = {name: pd.DataFrame() for name in metric_names}

  #acc_exp1_list = []
  #acc_exp2_list = []

  acc_cl = {name: {} for name in metric_names}


  # discriminator models
  for mConf1 in get_all_models_gen(keysFl=False, models=models): #get_open_models_gen(): #get_commercial_models_gen():

    modelName1 = mConf1.litellm_model_id.replace("/", "_")
    modelAlias1 = mConf1.name

    paired_frames = []

    # generator models
    for i, mConf2 in enumerate(get_all_models_gen(keysFl=False, models=models)): #get_open_models_gen(): #get_commercial_models_gen():

      modelName2 = mConf2.litellm_model_id.replace("/", "_")
      modelAlias2 = mConf2.name

      inputFileName1 = f"{fileTpl}_{expTpl1}_{modelName2}_{experimentTpl}_{modelName1}.csv"
      inputFileFull1 = os.path.join(os.path.dirname(__file__), "data", inputFileName1)

      inputFileName2 = f"{fileTpl}_{expTpl2}_{modelName2}_{experimentTpl}_{modelName1}.csv"
      inputFileFull2 = os.path.join(os.path.dirname(__file__), "data", inputFileName2)

    
      if not os.path.isfile(inputFileFull1):
        print(f"Input file 1 not found: {inputFileFull1}")
        return(1)
      if not os.path.isfile(inputFileFull2):
        print(f"Input file 2 not found: {inputFileFull2}")
        return(1)


      try:

        df1 = pd.read_csv(inputFileFull1)
        df1 = df1.rename(columns={"response2Num": expTpl1}) # rename to avoid conflict when merging
        df1 = df1[[expTpl1]].assign(
            **{rowNumFl: df1.index + 1},
            modelName1=modelName1,
            modelName2=modelName2,
        )

        df2 = pd.read_csv(inputFileFull2)
        df2 = df2.rename(columns={"response2Num": expTpl2}) # rename to avoid conflict when merging
        df2 = df2[[expTpl2]]

        # Concat rows (drop rows without a matching pair to avoid NaN propagating into the test)
        paired_frames.append(pd.concat([df1, df2], axis=1).dropna())


        # by column
        #if len(acc_exp1_list) <= i:
        #  acc_exp1_list.append(df1)
        #else:
        #  acc_exp1_list[i] = pd.concat([acc_exp1_list[i], df1], ignore_index=True)

        #if len(acc_exp2_list) <= i:
        #  acc_exp2_list.append(df2)
        #else:
        #  acc_exp2_list[i] = pd.concat([acc_exp2_list[i], df2], ignore_index=True)


      except Exception as e:
        print(f"Error processing: {e}")
        return(1) 


    dfi1 = pd.concat(paired_frames, ignore_index=True)
    metrics = accuracyFunct(dfi1, expTpl1, expTpl2, rowNumFl, "modelName2")

    for name in metric_names:
      acc_cl[name][modelAlias1] = metrics[name]


  for name in metric_names:
    dfc_metrics[name] = pd.DataFrame([acc_cl[name]])


  for name in metric_names:
    print_latex_table(
        dfc_metrics[name],
        f"Between generators {name}, {fileTpl}, {expTpl1}, {expTpl2}, {experimentTpl}",
        f"tab:d_ud_{fileTpl}_{expTpl1}_{expTpl2}_{experimentTpl}_{name}", 5
    )
    #print(dfc_metrics[name])





  dfr_metrics = {name: pd.DataFrame() for name in metric_names}

  dfc_metrics = {name: pd.DataFrame() for name in metric_names}

  acc_exp1_list = []
  acc_exp2_list = []


  acc_cl = {name: {} for name in metric_names}


  # generator models
  for j, mConf1 in enumerate(get_all_models_gen(keysFl=False, models=models)): #get_open_models_gen(): #get_commercial_models_gen():

    modelName1 = mConf1.litellm_model_id.replace("/", "_")
    modelAlias1 = mConf1.name

    #metrics_cr = {name: {"generator": modelAlias1} for name in metric_names}

    #exp1_list = []
    #exp2_list = []


    # discriminator models
    for i, mConf2 in enumerate(get_all_models_gen(keysFl=False, models=models)): #get_open_models_gen(): #get_commercial_models_gen():

      modelName2 = mConf2.litellm_model_id.replace("/", "_")
      modelAlias2 = mConf2.name

      inputFileName1 = f"{fileTpl}_{expTpl1}_{modelName1}_{experimentTpl}_{modelName2}.csv"
      inputFileFull1 = os.path.join(os.path.dirname(__file__), "data", inputFileName1)

      inputFileName2 = f"{fileTpl}_{expTpl2}_{modelName1}_{experimentTpl}_{modelName2}.csv"
      inputFileFull2 = os.path.join(os.path.dirname(__file__), "data", inputFileName2)

    
      if not os.path.isfile(inputFileFull1):
        print(f"Input file 1 not found: {inputFileFull1}")
        return(1)
      if not os.path.isfile(inputFileFull2):
        print(f"Input file 2 not found: {inputFileFull2}")
        return(1)


      try:

        rowNumFl = "rowNum"
        df1 = pd.read_csv(inputFileFull1)
        df1 = df1.rename(columns={"response2Num": expTpl1}) # rename to avoid conflict when merging
        df1 = df1[[expTpl1]].assign(
            **{rowNumFl: df1.index + 1},
            modelName1=modelName1,
            modelName2=modelName2,
        )

        df2 = pd.read_csv(inputFileFull2)
        df2 = df2.rename(columns={"response2Num": expTpl2}) # rename to avoid conflict when merging
        df2 = df2[expTpl2] # get just the column we need

        paired_frames.append(pd.concat([df1, df2], axis=1).dropna())


        # by row
        #exp1_list.append(df1)
        #exp2_list.append(df2)


      except Exception as e:
        print(f"Error processing: {e}")
        return(1) 


    dfi1 = pd.concat(paired_frames, ignore_index=True)
    metrics = accuracyFunct(dfi1, expTpl1, expTpl2, rowNumFl, "modelName2")


    for name in metric_names:
      dfr_metrics[name] = pd.concat([dfr_metrics[name], pd.DataFrame([{"generator": modelAlias1, name: metrics[name]}])], ignore_index=True)


  for name in metric_names:
    print_latex_table(
        dfr_metrics[name],
        f"Between discriminators {name}, {fileTpl}, {expTpl1}, {expTpl2}, {experimentTpl}",
        f"tab:g_ud_{fileTpl}_{expTpl1}_{expTpl2}_{experimentTpl}_{name}", 5
    )
    #print(dfr_metrics[name])



