import llm_client
from llm_client import single_turn
import csv
import os
from contextlib import ExitStack

from config import ModelConfig, get_commercial_models_gen, get_open_models_gen, get_all_models_gen, ALL_MODELS
from data_loader import HaikuEntry


def run_experiment(fileTpl, experimentTpl, newFields, experimentFunct, models=ALL_MODELS):

  DEBUG = False #True
    
  if DEBUG:
    mConfigIter = get_commercial_models_gen(models=models)
    #mConfigIter = get_open_models_gen()
    mConf = next(mConfigIter)
    mConf = next(mConfigIter)
    #mConf = next(mConfigIter) # free Gemini API - use for testing
    #mConf = next(mConfigIter)
  # RUN
  for mConf in get_all_models_gen(models=models): #get_open_models_gen(): #get_commercial_models_gen():

    inputFileName = f"{fileTpl}.csv"
    inputFileFull = os.path.join(os.path.dirname(__file__), "data", inputFileName)
    trueInputFile = True

    if not mConf.api_key:
      print(f"API KEY is empty for {mConf.name}")
      if not DEBUG:
        pass
        #continue
      else:
        exit(1)

    modelName = mConf.litellm_model_id.replace("/", "_")
    outputFileName = f"{fileTpl}_{experimentTpl}_{modelName}.csv"
    tmpOutputFileName = f"tmp_{outputFileName}"
    tmpOutputFileFull = os.path.join(os.path.dirname(__file__), "data", tmpOutputFileName)

    outputFileFull = os.path.join(os.path.dirname(__file__), "data", outputFileName)
    if os.path.isfile(outputFileFull):
      inputFileFull = outputFileFull
      trueInputFile = False
    
    if not os.path.isfile(inputFileFull):
      print(f"Input file not found: {inputFileFull}")
      return(1)

    oldTmpOutputFileFull = tmpOutputFileFull + ".old"
    if trueInputFile and os.path.isfile(tmpOutputFileFull):
      os.replace(tmpOutputFileFull, oldTmpOutputFileFull)
    recoverOld = trueInputFile and os.path.isfile(oldTmpOutputFileFull)

    row_num = -1
    try:
      with ExitStack() as stack:
        fh = stack.enter_context(open(inputFileFull, encoding="utf-8", newline=""))
        reader = csv.DictReader(fh)

        fieldnames = list(reader.fieldnames or [])
        result_fields = [newFields] if isinstance(newFields, str) else newFields
        input_fields = [field for field in fieldnames if field not in result_fields]
        if trueInputFile:
          if isinstance(newFields, str):
            fieldnames.append(newFields)
          elif isinstance(newFields, list):
            fieldnames.extend(newFields)

        old_reader = None
        if recoverOld:
          old_fh = stack.enter_context(open(oldTmpOutputFileFull, encoding="utf-8", newline=""))
          old_reader = csv.DictReader(old_fh, strict=True)

        with open(tmpOutputFileFull, mode='w', encoding="utf-8", newline='') as out_fh:
          writer = csv.DictWriter(out_fh, fieldnames=fieldnames)
          writer.writeheader()

          for row_num, row in enumerate(reader, start=2):  # start=2 (row 1 is header)
              old_row = None
              if old_reader is not None:
                try:
                  old_row = next(old_reader, None)
                except csv.Error:
                  # A truncated record ends recovery; continue with the input.
                  old_reader = None
              if (
                  old_row is not None
                  and None not in old_row
                  and all(
                      old_row.get(field) is not None and old_row[field].strip()
                      for field in fieldnames
                  )
                  and all(old_row.get(field) == row.get(field) for field in input_fields)
              ):
                row = old_row

              row = experimentFunct(row_num, row, mConf)

              writer.writerow(row)

    except Exception as e:
      print(f"Error processing row {row_num}: {e}")
      if os.path.isfile(tmpOutputFileFull):
        os.remove(tmpOutputFileFull) # clean up temp file if error occurs
      return(1) 

    os.rename(tmpOutputFileFull, outputFileFull)
    if recoverOld:
      os.remove(oldTmpOutputFileFull)
    print(f"Output written to: {outputFileFull}")

