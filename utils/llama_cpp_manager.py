"""
Llama.cpp integration for local inference.
Provides efficient text generation using GGUF-quantized models.
"""

import importlib.util
import os
import urllib.request
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, ClassVar


@dataclass
class LlamaConfig:
    """Configuration for Llama.cpp model."""

    model_path: str
    context_length: int = 4096
    max_tokens: int = 1024
    temperature: float = 0.3
    top_p: float = 0.95
    top_k: int = 40
    n_gpu_layers: int = 0  # 0 = CPU only, -1 = use all available
    n_threads: int = 4
    verbose: bool = False


class LlamaCppManager:
    """
    Manages Llama.cpp model loading and inference.
    Supports GGUF format models from Hugging Face and other sources.
    """

    # Popular small GGUF models (4-7B range suitable for local inference)
    RECOMMENDED_MODELS: ClassVar[dict[str, dict[str, Any]]] = {
        "qwen2.5-7b-instruct": {
            "url": "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m.gguf",
            "size_gb": 4.6,
            "description": "Qwen 2.5 7B Instruct - Good all-rounder, ~4.6GB Q4_K_M",
        },
        "mistral-7b-instruct": {
            "url": "https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.1/resolve/main/Mistral-7B-Instruct-v0.1.Q4_K_M.gguf",
            "size_gb": 4.9,
            "description": "Mistral 7B Instruct - Fast and capable, ~4.9GB Q4_K_M",
        },
        "llama2-7b-chat": {
            "url": "https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGUF/resolve/main/llama-2-7b-chat.Q4_K_M.gguf",
            "size_gb": 3.8,
            "description": "Llama 2 7B Chat - Reliable classic, ~3.8GB Q4_K_M",
        },
    }

    def __init__(self, config: LlamaConfig):
        """
        Initialize Llama.cpp manager.

        Args:
            config: LlamaConfig instance
        """
        self.config = config
        self.model = None
        self._check_dependencies()

    @staticmethod
    def _check_dependencies() -> None:
        """Check if llama-cpp-python is installed."""
        if importlib.util.find_spec("llama_cpp") is None:
            raise ImportError(
                "llama-cpp-python not found.\n\n"
                "Option 1 (recommended): Use Ollama instead\n"
                "  - Install Ollama from https://ollama.com\n"
                "  - Run: ollama pull qwen2.5:7b\n"
                '  - Set "llm_backend": "ollama" in config.json\n\n'
                "Option 2: Install llama-cpp-python from source\n"
                "  pip install llama-cpp-python --force-reinstall --no-cache-dir\n\n"
                "Option 3: Install pre-built wheel for your platform\n"
                "  See: https://github.com/abetlen/llama-cpp-python#installation"
            )

    def load_model(self) -> None:
        """
        Load the GGUF model into memory.

        Raises:
            FileNotFoundError: If model file doesn't exist
            Exception: If model loading fails
        """
        if not os.path.exists(self.config.model_path):
            raise FileNotFoundError(f"Model not found: {self.config.model_path}")

        try:
            from llama_cpp import Llama

            print(f"Loading model from {self.config.model_path}...")
            print(f"Context: {self.config.context_length}, GPU layers: {self.config.n_gpu_layers}")

            self.model = Llama(
                model_path=self.config.model_path,
                n_ctx=self.config.context_length,
                n_threads=self.config.n_threads,
                n_gpu_layers=self.config.n_gpu_layers,
                verbose=self.config.verbose,
            )

            print("✓ Model loaded successfully")

        except Exception as e:
            raise Exception(f"Failed to load model: {e!s}") from e

    def unload_model(self) -> None:
        """Unload the model to free memory."""
        if self.model is not None:
            del self.model
            self.model = None
            print("✓ Model unloaded")

    def generate(self, prompt: str, stop_sequences: list[str] | None = None) -> str:
        """
        Generate text using the loaded model.

        Args:
            prompt: Input prompt
            stop_sequences: List of sequences where generation should stop

        Returns:
            Generated text

        Raises:
            RuntimeError: If model is not loaded
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        try:
            response = self.model(
                prompt,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
                stop=stop_sequences or [],
            )

            return response["choices"][0]["text"].strip()

        except Exception as e:
            raise Exception(f"Error during generation: {e!s}") from e

    def stream_generate(self, prompt: str, stop_sequences: list[str] | None = None):
        """
        Generate text with streaming output.

        Args:
            prompt: Input prompt
            stop_sequences: List of sequences where generation should stop

        Yields:
            Generated text chunks
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        try:
            response = self.model(
                prompt,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
                stop=stop_sequences or [],
                stream=True,
            )

            for chunk in response:
                if "choices" in chunk and len(chunk["choices"]) > 0:
                    delta = chunk["choices"][0].get("text", "")
                    if delta:
                        yield delta

        except Exception as e:
            raise Exception(f"Error during streaming: {e!s}") from e

    def download_model(self, model_key: str, output_dir: str = "models") -> str:
        """
        Download a recommended model from Hugging Face.

        Args:
            model_key: Key from RECOMMENDED_MODELS
            output_dir: Directory to save the model

        Returns:
            Path to downloaded model file

        Raises:
            ValueError: If model_key not recognized
            Exception: If download fails
        """
        if model_key not in self.RECOMMENDED_MODELS:
            raise ValueError(f"Unknown model: {model_key}\nAvailable: {', '.join(self.RECOMMENDED_MODELS.keys())}")

        model_info = self.RECOMMENDED_MODELS[model_key]
        os.makedirs(output_dir, exist_ok=True)

        file_name = model_info["url"].split("/")[-1]
        output_path = os.path.join(output_dir, file_name)

        if os.path.exists(output_path):
            print(f"✓ Model already exists at {output_path}")
            return output_path

        print(f"Downloading {model_key} ({model_info['size_gb']}GB)...")
        print(f"Description: {model_info['description']}")

        try:

            def download_progress_hook(block_num, block_size, total_size):
                downloaded = block_num * block_size
                percent = min(downloaded * 100 // total_size, 100)
                print(f"  Progress: {percent}%", end="\r")

            urllib.request.urlretrieve(model_info["url"], output_path, download_progress_hook)

            print(f"\n✓ Model downloaded to {output_path}")
            return output_path

        except Exception as e:
            if os.path.exists(output_path):
                os.remove(output_path)
            raise Exception(f"Failed to download model: {e!s}") from e

    @staticmethod
    def list_available_models() -> None:
        """Print list of available models."""
        print("\nAvailable recommended models:\n")
        for key, info in LlamaCppManager.RECOMMENDED_MODELS.items():
            print(f"  {key}")
            print(f"    {info['description']}")
            print()

    def get_model_info(self) -> dict[str, Any]:
        """Get information about the loaded model."""
        if self.model is None:
            return {"status": "not_loaded"}

        return {
            "status": "loaded",
            "model_path": self.config.model_path,
            "context_length": self.config.context_length,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
        }

    def stream_chat(self, messages: list[dict[str, str]]) -> Generator[str, None, None]:
        """
        Chat completion with streaming output via llama.cpp.
        Yields text chunks as they are generated.

        Args:
            messages: List of message dicts

        Yields:
            Generated text chunks

        Raises:
            RuntimeError: If model is not loaded
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        try:
            response = self.model.create_chat_completion(
                messages,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
                stream=True,
            )

            for chunk in response:
                if "choices" in chunk and len(chunk["choices"]) > 0:
                    delta = chunk["choices"][0].get("delta", {}).get("content", "")
                    if delta:
                        yield delta

        except Exception as e:
            raise Exception(f"Error during chat streaming: {e!s}") from e

    def chat(self, messages: list[dict[str, str]]) -> str:
        """
        Chat completion using the loaded model.
        Accepts a list of messages with 'role' and 'content' keys.

        Args:
            messages: List of message dicts, e.g.:
                [{"role": "system", "content": "..."},
                 {"role": "user", "content": "..."}]

        Returns:
            Generated response text
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        try:
            response = self.model.create_chat_completion(
                messages,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
            )
            return response["choices"][0]["message"]["content"].strip()
        except Exception as e:
            raise Exception(f"Error during chat completion: {e!s}") from e


class LlamaCppContextManager:
    """Context manager for safe model loading/unloading."""

    def __init__(self, config: LlamaConfig):
        """Initialize context manager."""
        self.manager = LlamaCppManager(config)

    def __enter__(self):
        """Load model on context entry."""
        self.manager.load_model()
        return self.manager

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Unload model on context exit."""
        self.manager.unload_model()
        return False
