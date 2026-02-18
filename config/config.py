EMBEDDING_MODEL_NAME = "bkai-foundation-models/vietnamese-bi-encoder"
LLM_MODEL_NAME = "lmsys/vicuna-7b-v1.5"

CHUNK_CONFIG = {
    "min_chunk_size": 500,
    "buffer_size": 1,
    "breakpoint_threshold_type": "percentile",
    "breakpoint_threshold_amount": 95
}

LLM_CONFIG = {
    "max_new_tokens": 512,
    "temperature": 0.7,
    "top_p": 0.95,
}

QUANTIZATION_CONFIG = {
    "load_in_4bit": True,
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": "bfloat16",
    "bnb_4bit_quant_type": "nf4",
}

APP_CONFIG = {
    "title": "RAG Chatbot",
    "page_icon": "🤖",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
}
