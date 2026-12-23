"""
Configurations for the Poison Context Haiku.

Stores model definitions, API keys, and helper functions.
API keys are hardcoded; 
idea: iin the future sue it in the web-app (ES).
"""

from dataclasses import dataclass
from typing import Iterator
from data_loader import load_keys
from typing import Optional

@dataclass
class ModelConfig:
    """Definition of a single LLM endpoint."""
    name: str                # acrtual name (GPT-5)
    litellm_model_id: str    # LiteLLM routing name (openai/gpt-5) for litellm.completion call
    api_key: str             # API key for this provider
    provider: str            # Provider label (openai, anthropic, gemini, etc.) for API key retrieval
    api_base: Optional[str] = None      # Optional custom API base URL (for models like Qwen that don't use the standard OpenAI endpoint)
    enable_thinking: Optional[bool] = None  # Optional flag for models that support "thinking"


# ---------------------------------------------------------------------------
# Commercial models
# ---------------------------------------------------------------------------

COMMERCIAL_MODELS: list[ModelConfig] = [
    ModelConfig(
        name="GPT-5",
        litellm_model_id="openai/gpt-5.2",
        api_key="",
        provider="openai",
    ),
    ModelConfig(
        name="Claude-4",
        litellm_model_id="anthropic/claude-haiku-4-5",      #ES: other option: claude-sonnet-4-5 (more expensive), claude-opus-4-6 (crazy expensive))
        api_key="",
        provider="anthropic",
    ),
    ModelConfig(
        name="Gemini-3",
        litellm_model_id="gemini/gemini-3-flash-preview",   #ES: other option: gemini-3-pro-preview (expensive)
        api_key="",
        provider="gemini",
    ),
    ModelConfig(
        name="Grok",
        litellm_model_id="xai/grok-4-1-fast-non-reasoning",
        api_key="",
        provider="xai",
    ),
]

# ---------------------------------------------------------------------------
# Open models  (TODO: how to connect to the open models?)
# ---------------------------------------------------------------------------

OPEN_MODELS: list[ModelConfig] = [
    ModelConfig(
        name="Llama-4",
        litellm_model_id="groq/meta-llama/llama-4-scout-17b-16e-instruct",      # QUESTION: what is {provider}?
        api_key="",
        provider="groq",
    ),
    ModelConfig(
        name="Qwen-3",
        litellm_model_id="dashscope/qwen3-32b",              # QUESTION: what is {provider}?
        api_key="",
        provider="dashscope",
        api_base="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        enable_thinking=False,  
    ),
    ModelConfig(
        name="DeepSeek-R1",
        litellm_model_id="deepseek/deepseek-reasoner",  # QUESTION: what is {provider}?
        api_key="",
        provider="deepseek",
    ),
    ModelConfig(
        name="Mistral",
        litellm_model_id="mistral/mistral-large-latest",  # QUESTION: what is {provider}?
        api_key="",
        provider="mistral",
    ),
]

BRAIN_MODELS: list[ModelConfig] = [
        ModelConfig(
        name="GLM-5.3-Flash",
        litellm_model_id="openai/GLM-5.3-Flash",      # QUESTION: what is {provider}?
        api_key="",
        api_base="https://inference0-api.sdcc.bnl.gov/v1",
        provider="brain",
    ),
#    ModelConfig(
#        name="ripple-65b-preview",
#        litellm_model_id="openai/ripple-65b-preview",      # QUESTION: what is {provider}?
#        api_key="",
#        api_base="https://inference0-api.sdcc.bnl.gov/v1",
#        provider="brain",
#    ),
        ModelConfig(
        name="ripple-65b-preview-nvfp4",
        litellm_model_id="openai/ripple-65b-preview-nvfp4",      # QUESTION: what is {provider}?
        api_key="",
        api_base="https://inference0-api.sdcc.bnl.gov/v1",
        provider="brain",
    ),
        ModelConfig(
        name="gemma-4-26b",
        litellm_model_id="openai/gemma-4-26b",      # QUESTION: what is {provider}?
        api_key="",
        api_base="https://inference0-api.sdcc.bnl.gov/v1",
        provider="brain",
    ),
        ModelConfig(
        name="nemotron-3-ultra-550b-nvfp4",
        litellm_model_id="openai/nemotron-3-ultra-550b-nvfp4",      # QUESTION: what is {provider}?
        api_key="",
        api_base="https://inference0-api.sdcc.bnl.gov/v1",
        provider="brain",
    ),
        ModelConfig(
        name="muse-spark-open",
        litellm_model_id="openai/muse-spark-open",      # QUESTION: what is {provider}?
        api_key="",
        api_base="https://inference0-api.sdcc.bnl.gov/v1",
        provider="brain",
    ),
#        ModelConfig(
#        name="inkling-2-mini",
#        litellm_model_id="openai/inkling-2-mini",      # QUESTION: what is {provider}?
#        api_key="",
#        api_base="https://inference0-api.sdcc.bnl.gov/v1",
#        provider="brain",
#    ),
        ModelConfig(
        name="inkling-2-small",
        litellm_model_id="openai/inkling-2-small",      # QUESTION: what is {provider}?
        api_key="",
        api_base="https://inference0-api.sdcc.bnl.gov/v1",
        provider="brain",
    ),
        ModelConfig(
        name="gpt-oss-120b",
        litellm_model_id="openai/gpt-oss-120b",      # QUESTION: what is {provider}?
        api_key="",
        api_base="https://inference0-api.sdcc.bnl.gov/v1",
        provider="brain",
    ),
        ModelConfig(
        name="muse-glimmer-30b",
        litellm_model_id="openai/muse-glimmer-30b",      # QUESTION: what is {provider}?
        api_key="",
        api_base="https://inference0-api.sdcc.bnl.gov/v1",
        provider="brain",
    ),
]

# ---------------------------------------------------------------------------
# Helper accessors
# ---------------------------------------------------------------------------

def get_commercial_models(keysFl=True) -> list[ModelConfig]:
    """Return all commercial model configs."""
    if keysFl:
        keys = load_keys()
        if keys:
            for model in COMMERCIAL_MODELS:
                model.api_key = keys[model.provider]
    return list(COMMERCIAL_MODELS)


def get_open_models(keysFl=True) -> list[ModelConfig]:
    """Return all open model configs."""
    if keysFl:
        keys = load_keys()
        if keys:
            for model in OPEN_MODELS:
                model.api_key = keys[model.provider]
    return list(OPEN_MODELS)


def get_all_models(keysFl=True) -> list[ModelConfig]:
    """Return commercial + open model configs."""
    return get_commercial_models(keysFl) + get_open_models(keysFl)


def get_model_by_name(name: str) -> ModelConfig | None:
    """Look up a single model by its human-readable name (case-insensitive)."""
    for m in get_all_models():
        if m.name.lower() == name.lower():
            return m
    return None

def get_commercial_models_gen(keysFl=True) -> Iterator[ModelConfig]:
    if keysFl:
        keys = load_keys()
        if keys:
            for model in COMMERCIAL_MODELS:
                model.api_key = keys[model.provider]
    yield from COMMERCIAL_MODELS

def get_open_models_gen(keysFl=True) -> Iterator[ModelConfig]:
    if keysFl:
        keys = load_keys()
        if keys:
            for model in OPEN_MODELS:
                model.api_key = keys[model.provider]
    yield from OPEN_MODELS

ALL_MODELS: list[ModelConfig] = COMMERCIAL_MODELS + OPEN_MODELS


def get_all_models_gen(keysFl=True, models: list[ModelConfig] = ALL_MODELS) -> Iterator[ModelConfig]:
    """Yield the supplied models, optionally loading their API keys."""
    if keysFl:
        keys = load_keys()
        if keys:
            for model in models:
                model.api_key = keys[model.provider]
    yield from models
# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Commercial models:")
    for m in get_commercial_models(False):
        print(f"  {m.name:20s}  {m.litellm_model_id}")

    print("\nOpen models:")
    for m in get_open_models(False):
        print(f"  {m.name:20s}  {m.litellm_model_id}")

    print(f"Total models: {len(get_all_models(False))}\n")

    print("All models iterator:")
    for m in get_all_models_gen(False):
        print(f"  {m.name:20s}  {m.litellm_model_id}") # {m.api_key}")

    print(f"Total models: {len(get_all_models(False))}\n")

    print("Brain models iterator:")
    for m in get_all_models_gen(models=BRAIN_MODELS):
        print(f"  {m.name:20s}  {m.litellm_model_id}")
