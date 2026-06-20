#!/usr/bin/env python3
"""
Setup script for local-first document Q&A with Ollama.
Installs dependencies, checks Ollama, and pulls recommended models.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def print_header(text):
    """Print a formatted header."""
    print(f"\n{'=' * 60}")
    print(f"  {text}")
    print(f"{'=' * 60}\n")


def check_python_version():
    """Check Python version."""
    print(f"✓ Python {sys.version.split()[0]}")


def install_dependencies():
    """Install required Python packages."""
    print_header("Installing Python Dependencies")

    try:
        # Core dependencies for local RAG
        requirements = [
            "streamlit>=1.28.0",
            "ollama>=0.0.1",
            "requests>=2.31.0",
            "pymupdf>=1.23.0",
            "pymupdf4llm>=0.13.0",
            "python-dotenv>=1.0.0",
            "pydantic>=2.0.0",
        ]

        print("Installing core packages...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])

        subprocess.check_call([sys.executable, "-m", "pip", "install", *requirements])

        print("✓ Dependencies installed successfully")
        return True

    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing dependencies: {e}")
        return False


def check_ollama_installed():
    """Check if Ollama is installed."""
    try:
        result = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            print(f"✓ Ollama installed: {result.stdout.strip()}")
            return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    return False


def check_ollama_running():
    """Check if Ollama server is running."""
    try:
        import requests

        response = requests.get("http://localhost:11434/api/tags", timeout=3)
        if response.status_code == 200:
            print("✓ Ollama server is running")
            return True
    except Exception:
        pass

    return False


def display_ollama_install_instructions():
    """Display Ollama installation instructions."""
    print_header("Ollama Installation Required")

    system = sys.platform
    instructions = {
        "darwin": """
macOS Installation:
1. Download from https://ollama.ai/download/mac
2. Run the installer
3. Start Ollama (it will run in the background by default)
4. Or manually start with: ollama serve
        """,
        "linux": """
Linux Installation:
1. curl -fsSL https://ollama.ai/install.sh | sh
2. Start Ollama with: ollama serve
        """,
        "win32": """
Windows Installation:
1. Download from https://ollama.ai/download/windows
2. Run the installer
3. Start Ollama from the Start menu
4. Or manually start Command Prompt and run: ollama serve
        """,
    }

    print(instructions.get(system, instructions["linux"]))


def pull_model(model_name):
    """Pull a model from Ollama registry."""
    try:
        print(f"\nPulling {model_name}...")
        subprocess.run(["ollama", "pull", model_name], check=True)
        print(f"✓ {model_name} pulled successfully")
        return True
    except subprocess.CalledProcessError:
        print(f"❌ Failed to pull {model_name}")
        return False
    except FileNotFoundError:
        print("❌ Ollama command not found")
        return False


def setup_directories():
    """Create necessary directories."""
    print_header("Setting Up Directories")

    dirs = ["documents", "uploads", "data", "models"]

    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True)
        print(f"✓ Created directory: {dir_name}")


def create_env_file():
    """Create .env file with Ollama configuration."""
    print_header("Creating Configuration Files")

    env_content = """# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=neural-chat
OLLAMA_TEMPERATURE=0.3
OLLAMA_TOP_P=0.95
OLLAMA_TOP_K=40
OLLAMA_MAX_TOKENS=1024
OLLAMA_CONTEXT_LENGTH=4096
OLLAMA_TIMEOUT=120
OLLAMA_VERBOSE=false

# Document Processing
CHUNK_SIZE=1000
MIN_SECTION_SIZE=100

# RAG Configuration
RETRIEVAL_TOP_K=5
CONTEXT_MAX_LENGTH=4000
"""

    env_path = ".env"
    if not os.path.exists(env_path):
        with open(env_path, "w") as f:
            f.write(env_content)
        print(f"✓ Created {env_path}")
    else:
        print(f"i {env_path} already exists")


def create_startup_script():
    """Create a startup script for convenience."""
    print_header("Creating Startup Scripts")

    # Bash script for Unix-like systems
    if sys.platform != "win32":
        script_content = """#!/bin/bash
# Startup script for Ollama and Streamlit

echo "Starting Ollama server..."
ollama serve &
OLLAMA_PID=$!

sleep 3

echo "Pulling recommended model if needed..."
ollama pull neural-chat

echo ""
echo "Starting Streamlit app..."
streamlit run app_ollama.py

# Cleanup on exit
trap "kill $OLLAMA_PID" EXIT
"""

        script_path = "start.sh"
        with open(script_path, "w") as f:
            f.write(script_content)
        os.chmod(script_path, 0o755)
        print(f"✓ Created {script_path}")
        print("  Run with: ./start.sh")

    # Batch script for Windows
    else:
        script_content = """@echo off
REM Startup script for Ollama and Streamlit on Windows

echo Starting Ollama server...
start ollama serve

timeout /t 3

echo Pulling recommended model if needed...
ollama pull neural-chat

echo.
echo Starting Streamlit app...
streamlit run app_ollama.py

pause
"""

        script_path = "start.bat"
        with open(script_path, "w") as f:
            f.write(script_content)
        print(f"✓ Created {script_path}")
        print(f"  Run by double-clicking {script_path}")


def main():
    """Main setup function."""
    parser = argparse.ArgumentParser(description="Setup local document Q&A with Ollama")
    parser.add_argument("--model", default="neural-chat", help="Model to pull from Ollama (default: neural-chat)")
    parser.add_argument("--skip-model", action="store_true", help="Skip pulling model")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  Local Document Q&A with Ollama - Setup")
    print("=" * 60)

    # 1. Check Python
    print_header("Checking Python Version")
    check_python_version()

    # 2. Install dependencies
    if not install_dependencies():
        print("\n❌ Failed to install dependencies")
        sys.exit(1)

    # 3. Setup directories
    setup_directories()

    # 4. Create configuration files
    create_env_file()
    create_startup_script()

    # 5. Check Ollama
    print_header("Checking Ollama Installation")

    if not check_ollama_installed():
        print("❌ Ollama is not installed")
        display_ollama_install_instructions()
        print("\nAfter installing Ollama, run this script again.")
        sys.exit(1)

    # 6. Check if Ollama server is running
    if not check_ollama_running():
        print("⚠ Ollama server is not running")
        print("\nStart Ollama with: ollama serve")
        print("Then run this script again to continue setup.")
        sys.exit(1)

    # 7. Pull recommended model
    if not args.skip_model:
        print_header("Setting Up Model")

        print(f"Model to use: {args.model}")

        try:
            import requests

            response = requests.get("http://localhost:11434/api/tags", timeout=5)
            models = response.json().get("models", [])
            model_names = [m.get("name", "").split(":")[0] for m in models]

            if args.model in model_names:
                print(f"✓ {args.model} is already available locally")
            else:
                print(f"\n{args.model} not found locally. Pulling...")
                if not pull_model(args.model):
                    print("\n⚠ Could not pull model. You can manually pull with:")
                    print(f"  ollama pull {args.model}")
        except Exception as e:
            print(f"⚠ Could not check models: {e}")
            print("\nYou can manually pull a model with:")
            print(f"  ollama pull {args.model}")

    # 8. Final instructions
    print_header("Setup Complete! 🎉")
    print("""
Next steps:

1. Make sure Ollama is running:
   ollama serve

2. In another terminal, start the Streamlit app:
   streamlit run app_ollama.py

3. Upload documents in the web interface
4. Ask questions about your documents!

For more information, see README_OLLAMA.md
    """)


if __name__ == "__main__":
    main()
