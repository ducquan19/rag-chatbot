"""Language model module."""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    pipeline,
    BitsAndBytesConfig,
)
from langchain_huggingface.llms import HuggingFacePipeline
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)


class LanguageModel:
    """Wrapper for the language model."""

    def __init__(
        self,
        model_name: str,
        llm_config: Dict[str, Any],
        quantization_config: Dict[str, Any],
    ):
        """Initialize the language model.

        Args:
            model_name (str): The name of the model to load.
            llm_config (Dict[str, Any]): Configuration for the language model.
            quantization_config (Dict[str, Any]): Configuration for quantization.
        """

        self.model_name = model_name
        self.llm_config = llm_config
        self.quantization_config = quantization_config
        self._llm: Optional[HuggingFacePipeline] = None

    def load(self) -> HuggingFacePipeline:
        """Load the language model.
        Returns:
            HuggingFacePipeline: The loaded language model pipeline.
        """

        if self._llm is not None:
            logger.info("Language model already loaded.")
            return self._llm

        try:

            logger.info(f"Loading language model: {self.model_name}")
            bnb_config = BitsAndBytesConfig(**self.quantization_config)

            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
            )

            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=True
            )

            model_pipeline = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=self.llm_config.get("max_new_tokens", 512),
                temperature=self.llm_config.get("temperature", 0.7),
                top_p=self.llm_config.get("top_p", 0.9),
                do_sample=self.llm_config.get("do_sample", True),
                pad_token_id=tokenizer.eos_token_id,
                device_map="auto",
            )

            self._llm = HuggingFacePipeline(pipeline=model_pipeline)
            logger.info("Language model loaded successfully.")

        except Exception as e:
            logger.error(f"Error loading language model: {e}")
            raise e

        return self._llm

    @property
    def llm(self) -> HuggingFacePipeline:
        """Get the language model pipeline.

        Returns:
            HuggingFacePipeline: The language model pipeline.
        """
        if self._llm is None:
            return self.load()
        return self._llm
