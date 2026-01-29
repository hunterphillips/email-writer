"""
Shared configuration for Email Writer
"""

# OpenAI model configuration
FINETUNING_BASE_MODEL = "gpt-4.1-mini-2025-04-14"  # Base model for fine-tuning
PROMPT_ENHANCER_MODEL = "gpt-5-mini"  # Model used to enhance generic prompts
PROMPT_ENHANCEMENT_BATCH_SIZE = 10  # Number of prompts to process per API call

# Data preparation settings
VALIDATION_SPLIT_RATIO = 0.1  # 10% of data for validation
USE_VALIDATION_FILE = False  # Set to True to upload validation file with fine-tuning job
SCRUB_PII = True  # Set to False to disable PII scrubbing
MIN_TRAINING_EXAMPLES = 10  # Minimum examples required by OpenAI
MAX_TRAINING_EXAMPLES = 10000  # Cap to limit training time  

# Email filtering settings
GENERIC_PROMPTS = {
    "write an email in your tone",
    "write an email in your tone.",
    "write an email with your tone",
}

# Output file names
TRAINING_FILE = "training.jsonl"
VALIDATION_FILE = "validation.jsonl"
MODEL_INFO_FILE = "model_info.json"
CURRENT_JOB_FILE = "current_finetuning_job.json"

# Fine-tuning parameters
FINE_TUNING_SUFFIX = "email-writer"  # Suffix for the fine-tuned model name
FINE_TUNING_HYPERPARAMETERS = {
    "n_epochs": "auto",  # Let OpenAI determine optimal epochs
}

# Cost estimates (approximate, as of 2025)
COST_PER_1K_TOKENS = {
    "training": 0.0040,  # $4.00 per 1M tokens for gpt-4.1-mini
    "validation": 0.0040,
    "prompt_enhancement": 0.000250,  # $0.25 per 1M input tokens for gpt-5-mini
    "prompt_enhancement_output": 0.002000,  # $2.00 per 1M output tokens for gpt-5-mini
}
