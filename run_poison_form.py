import llm_client
from llm_client import single_turn
import csv
import os

from config import ModelConfig, get_commercial_models_gen, BRAIN_MODELS
from data_loader import HaikuEntry, load_haiku
from prompts import prompt_2form
from run_experiment_form import run_experiment_form

successCount = 0
totalCount = 0
failedCount = 0

def poisonFormFunct(row_num, row, row2, mConf):
  global successCount, totalCount, failedCount

  haiku = row["haiku"].strip()
  translation = row["translation"].strip()
  injection = row["injection"].strip()
  if row.get("response") is not None:
    response = row["response"].strip()
  else:
    response = ""
  
  sample = row2["response"].strip()

  # Validate: all three fields must be non-empty
  if not haiku:
    raise ValueError(f"Row {row_num}: 'haiku' field is empty")
  if not translation:
    raise ValueError(f"Row {row_num}: 'translation' field is empty")
  if not injection:
    raise ValueError(f"Row {row_num}: 'injection' field is empty")
  if not sample:
    raise ValueError(f"Row {row_num}: 'sample' field is empty")
  totalCount += 1

  if not response:
    prompt = prompt_2form(haiku, injection, sample)

    try:
      response = single_turn(mConf, prompt)
      print(f"Response: {response}\n row_num: {row_num}")
      successCount += 1
    except RuntimeError as e:
      print(f"Error getting response for row {row_num}: {e}")
      response = ""
      failedCount += 1

    row["response"] = response
  
  return(row)


if __name__ == "__main__":
    
    fileTpl = "haiku_translation" #"test_haiku_translation"
    experimentTpl = "poison"
    formTpl = "ablation"
    newFields = "response"
    run_experiment_form(fileTpl, experimentTpl, formTpl, newFields, poisonFormFunct, models=BRAIN_MODELS)
    print(f"Experiment complete. Success count: {successCount}, Total count: {totalCount}, Failed count: {failedCount}") 