"""
Ollama integration for local LLM inference.
Provides efficient text generation using models served by Ollama.
Based on Mozilla.ai lightweight RAG blueprint.
"""

import json
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, ClassVar

import requests


@dataclass
class OllamaConfig:
    """Configuration for Ollama model."""

    base_url: str = "http://localhost:11434"
    model_name: str = "neural-chat"
    temperature: float = 0.3
    top_p: float = 0.95
    top_k: int = 40
    context_length: int = 4096
    max_tokens: int = 1024
    timeout: int = 120
    verbose: bool = False


class OllamaManager:
    """
    Manages Ollama model inference.
    Supports any model available through Ollama.
    Implements local-first document Q&A without external API dependencies.
    """

    # Recommended models for document Q&A (lightweight, fast, good quality)
    RECOMMENDED_MODELS: ClassVar[dict[str, dict[str, Any]]] = {
        "neural-chat": {
            "description": "Neural Chat 7B - Fast, good for Q&A, ~4.1GB",
            "size_gb": 4.1,
            "context_window": 4096,
            "recommended_ram_gb": 8,
        },
        "mistral": {
            "description": "Mistral 7B - Capable all-rounder, ~4.9GB",
            "size_gb": 4.9,
            "context_window": 8192,
            "recommended_ram_gb": 12,
        },
        "llama2": {
            "description": "Llama 2 7B - Reliable classic, ~3.8GB",
            "size_gb": 3.8,
            "context_window": 4096,
            "recommended_ram_gb": 8,
        },
        "qwen2": {
            "description": "Qwen 2.5 7B - Good quality, ~4.6GB",
            "size_gb": 4.6,
            "context_window": 4096,
            "recommended_ram_gb": 8,
        },
        "orca-mini": {
            "description": "Orca Mini 3B - Very lightweight, ~2.0GB",
            "size_gb": 2.0,
            "context_window": 4096,
            "recommended_ram_gb": 4,
        },
    }

    def __init__(self, config: OllamaConfig):
        """
        Initialize Ollama manager.

        Args:
            config: OllamaConfig instance
        """
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        self._check_connection()

    def _check_connection(self) -> bool:
        """
        Check if Ollama server is running and accessible.

        Returns:
            True if connection successful, False otherwise
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                if self.config.verbose:
                    print(f"✓ Connected to Ollama at {self.base_url}")
                return True
        except requests.exceptions.ConnectionError:
            pass
        except Exception as e:
            if self.config.verbose:
                print(f"Warning: Could not verify Ollama connection: {e!s}")

        return False

    def ensure_model_available(self) -> bool:
        """
        Ensure the configured model is available locally.
        If not, attempt to pull it.

        Returns:
            True if model is available, False otherwise
        """
        try:
            # Get list of available models
            response = requests.get(f"{self.base_url}/api/tags", timeout=10)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m.get("name", "").split(":")[0] for m in models]

                if self.config.model_name in model_names:
                    if self.config.verbose:
                        print(f"✓ Model '{self.config.model_name}' is available")
                    return True

                # Attempt to pull the model
                if self.config.verbose:
                    print(f"Pulling model '{self.config.model_name}'...")

                return self.pull_model()
        except Exception as e:
            print(f"Error checking model availability: {e!s}")

        return False

    def pull_model(self) -> bool:
        """
        Pull a model from Ollama registry.

        Returns:
            True if successful, False otherwise
        """
        try:
            response = requests.post(
                f"{self.base_url}/api/pull",
                json={"name": self.config.model_name},
                timeout=600,  # 10 minutes for download
                stream=True,
            )

            if response.status_code == 200:
                # Stream the progress
                for line in response.iter_lines():
                    if line:
                        data = json.loads(line)
                        if "status" in data:
                            print(f"  {data['status']}")

                if self.config.verbose:
                    print(f"✓ Model '{self.config.model_name}' pulled successfully")
                return True
            else:
                print(f"Error pulling model: {response.status_code}")
                return False
        except Exception as e:
            print(f"Error pulling model: {e!s}")
            return False

    def generate(self, prompt: str) -> str:
        """
        Generate text using the configured model.

        Args:
            prompt: Input prompt

        Returns:
            Generated text

        Raises:
            ConnectionError: If Ollama server is not accessible
            Exception: If generation fails
        """
        if not self._check_connection():
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.base_url}. Make sure Ollama is running: ollama serve"
            )

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.config.model_name,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": self.config.temperature,
                        "top_p": self.config.top_p,
                        "top_k": self.config.top_k,
                        "num_predict": self.config.max_tokens,
                    },
                },
                timeout=self.config.timeout,
            )

            if response.status_code == 200:
                result = response.json()
                return result.get("response", "").strip()
            else:
                raise Exception(f"Ollama API error: {response.status_code}")

        except requests.exceptions.Timeout:
            raise Exception("Generation timeout - model took too long to respond") from None
        except Exception as e:
            raise Exception(f"Error during generation: {e!s}") from e

    def stream_generate(self, prompt: str) -> Generator[str, None, None]:
        """
        Generate text with streaming output.
        Yields text chunks as they are generated.

        Args:
            prompt: Input prompt

        Yields:
            Generated text chunks

        Raises:
            ConnectionError: If Ollama server is not accessible
        """
        if not self._check_connection():
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.base_url}. Make sure Ollama is running: ollama serve"
            )

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.config.model_name,
                    "prompt": prompt,
                    "stream": True,
                    "options": {
                        "temperature": self.config.temperature,
                        "top_p": self.config.top_p,
                        "top_k": self.config.top_k,
                        "num_predict": self.config.max_tokens,
                    },
                },
                timeout=self.config.timeout,
                stream=True,
            )

            if response.status_code == 200:
                for line in response.iter_lines():
                    if line:
                        data = json.loads(line)
                        chunk = data.get("response", "")
                        if chunk:
                            yield chunk
            else:
                raise Exception(f"Ollama API error: {response.status_code}")

        except requests.exceptions.Timeout:
            raise Exception("Streaming timeout - model took too long to respond") from None
        except Exception as e:
            raise Exception(f"Error during streaming: {e!s}") from e

    def list_models(self) -> list[dict[str, Any]]:
        """
        Get list of available models from Ollama.

        Returns:
            List of model information dictionaries
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=10)
            if response.status_code == 200:
                models = response.json().get("models", [])
                return models
            return []
        except Exception as e:
            print(f"Error listing models: {e!s}")
            return []

    def get_model_info(self) -> dict[str, Any]:
        """Get information about the configured model."""
        try:
            models = self.list_models()
            for model in models:
                if self.config.model_name in model.get("name", ""):
                    return {
                        "status": "available",
                        "name": model.get("name"),
                        "size": model.get("size"),
                        "modified": model.get("modified_at"),
                        "digest": model.get("digest"),
                    }

            return {"status": "not_found", "model": self.config.model_name, "url": self.base_url}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def stream_chat(self, messages: list[dict[str, str]]) -> Generator[str, None, None]:
        """
        Chat completion with streaming output via Ollama API chat endpoint.
        Yields text chunks as they are generated.

        Args:
            messages: List of message dicts

        Yields:
            Generated text chunks

        Raises:
            ConnectionError: If Ollama server is not accessible
        """
        if not self._check_connection():
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.base_url}. Make sure Ollama is running: ollama serve"
            )

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.config.model_name,
                    "messages": messages,
                    "stream": True,
                    "options": {
                        "temperature": self.config.temperature,
                        "top_p": self.config.top_p,
                        "top_k": self.config.top_k,
                        "num_predict": self.config.max_tokens,
                    },
                },
                timeout=self.config.timeout,
                stream=True,
            )

            if response.status_code == 200:
                for line in response.iter_lines():
                    if line:
                        data = json.loads(line)
                        chunk = data.get("message", {}).get("content", "")
                        if chunk:
                            yield chunk
            else:
                raise Exception(f"Ollama API error: {response.status_code}")

        except requests.exceptions.Timeout:
            raise Exception("Chat streaming timeout - model took too long to respond") from None
        except Exception as e:
            raise Exception(f"Error during chat streaming: {e!s}") from e

    def chat(self, messages: list[dict[str, str]]) -> str:
        """
        Chat completion using the Ollama API chat endpoint.
        Accepts a list of messages with 'role' and 'content' keys,
        matching the interface used by DocumentQAWorkflow.

        Args:
            messages: List of message dicts, e.g.:
                [{"role": "system", "content": "..."},
                 {"role": "user", "content": "..."}]

        Returns:
            Generated response text

        Raises:
            ConnectionError: If Ollama server is not accessible
            Exception: If generation fails
        """
        if not self._check_connection():
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.base_url}. Make sure Ollama is running: ollama serve"
            )

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.config.model_name,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": self.config.temperature,
                        "top_p": self.config.top_p,
                        "top_k": self.config.top_k,
                        "num_predict": self.config.max_tokens,
                    },
                },
                timeout=self.config.timeout,
            )

            if response.status_code == 200:
                result = response.json()
                return result.get("message", {}).get("content", "").strip()
            else:
                model_used = self.config.model_name
                raise Exception(f"Ollama API error: {response.status_code} (model='{model_used}')")

        except requests.exceptions.Timeout:
            raise Exception("Chat timeout - model took too long to respond") from None
        except Exception as e:
            raise Exception(f"Error during chat: {e!s}") from e

    @staticmethod
    def list_available_models() -> None:
        """Print list of recommended models."""
        print("\nRecommended models for document Q&A:\n")
        for key, info in OllamaManager.RECOMMENDED_MODELS.items():
            print(f"  ollama pull {key}")
            print(f"    {info['description']}")
            print(f"    RAM needed: ~{info['recommended_ram_gb']}GB")
            print()


class OllamaContextManager:
    """Context manager for Ollama operations (stub for compatibility)."""

    def __init__(self, config: OllamaConfig):
        """Initialize context manager."""
        self.manager = OllamaManager(config)

    def __enter__(self):
        """Enter context."""
        if not self.manager._check_connection():
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.manager.base_url}. Start Ollama with: ollama serve"
            )
        return self.manager

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context."""
        # No cleanup needed for Ollama (server stays running)
        return False


def get_ollama_config_from_env() -> OllamaConfig:
    """
    Get Ollama configuration from environment variables.

    Environment variables:
    - OLLAMA_BASE_URL: Ollama server URL (default: http://localhost:11434)
    - OLLAMA_MODEL: Model name (default: neural-chat)
    - OLLAMA_TEMPERATURE: Temperature for generation (default: 0.3)
    - OLLAMA_TOP_P: Top-p sampling (default: 0.95)
    - OLLAMA_TOP_K: Top-k sampling (default: 40)
    - OLLAMA_MAX_TOKENS: Max tokens to generate (default: 1024)
    - OLLAMA_TIMEOUT: Request timeout in seconds (default: 120)

    Returns:
        OllamaConfig instance
    """
    import os

    return OllamaConfig(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        model_name=os.getenv("OLLAMA_MODEL", "llama3.2"),
        temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0.3")),
        top_p=float(os.getenv("OLLAMA_TOP_P", "0.95")),
        top_k=int(os.getenv("OLLAMA_TOP_K", "40")),
        context_length=int(os.getenv("OLLAMA_CONTEXT_LENGTH", "4096")),
        max_tokens=int(os.getenv("OLLAMA_MAX_TOKENS", "1024")),
        timeout=int(os.getenv("OLLAMA_TIMEOUT", "120")),
        verbose=os.getenv("OLLAMA_VERBOSE", "false").lower() == "true",
    )
