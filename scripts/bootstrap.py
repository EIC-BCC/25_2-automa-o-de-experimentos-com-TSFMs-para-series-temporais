#!/usr/bin/env python3
"""
Bootstrap Script for LLM Prediction Project

Simple sequential setup:
1. Check system prerequisites
2. Install Chronos dependencies
3. Install Lag-Llama dependencies  
4. Download models
5. Create output directories
6. Verify installation
"""

import sys
import argparse
from pathlib import Path

# Add scripts directory to path
sys.path.insert(0, str(Path(__file__).parent))

from lib import (
    print_section, print_success, print_error, print_warning,
    get_project_root, check_python_version, check_command_exists,
    ensure_directory, run_command, get_os_info
)


# ============================================================================
# Configuration
# ============================================================================

arg_parser = argparse.ArgumentParser(
    description="Bootstrap Script for LLM Prediction Project",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter
)

arg_parser.add_argument("--no-env", action="store_true", help="Don't use virtual environment", default=False)

args = arg_parser.parse_args()

NO_ENV = args.no_env

MIN_PYTHON_VERSION = (3, 8)

OS_INFO = get_os_info()
    

# Chronos
CHRONOS_GIT_URL = "https://github.com/amazon-science/chronos-forecasting.git"

# Lag-Llama
LLAMA_GIT_URL = "https://github.com/time-series-foundation-models/lag-llama.git"
LAG_LLAMA_MODEL_REPO = "time-series-foundation-models/Lag-Llama"
LAG_LLAMA_MODEL_FILE = "lag-llama.ckpt"

# Output directories
OUTPUT_DIRS = [
    "llama/outputs/predictions",
    "llama/outputs/checkpoints", 
    "llama/outputs/logs",
    "chronos/outputs/predictions",
    "chronos/outputs/checkpoints",
    "chronos/outputs/logs",
]


# ============================================================================
# Step 1: Check Prerequisites
# ============================================================================

def check_prerequisites() -> bool:
    """Check if system meets requirements."""
    print_section("Step 1: Checking Prerequisites")
    
    # Check Python version
    if not check_python_version(MIN_PYTHON_VERSION):
        return False
    
    # Check pip
    if not (check_command_exists("pip") or check_command_exists("pip3")):
        print_error("pip not found")
        return False
    print_success("pip found")
    
    # Check R
    if not (check_command_exists("R") or check_command_exists("Rscript")):
        print_warning("R not found - will attempt to install")
    else:
        print_success("R found")
    
    # Check git (optional)
    if check_command_exists("git"):
        print_success("git found")
    else:
        print_warning("git not found (optional)")
    
    return True


# ============================================================================
# Optional Step: Create Virtual Environment
# ============================================================================

def create_virtual_environment(OS_INFO: dict[str, str], python_cmd: str, pip_cmd: str) -> tuple[str, str]:
    """Create virtual environment and return path to its Python executable."""
    print_section("Optional Step: Creating Virtual Environment")

    venv_path = Path.cwd() / ".venv"
    
    # Get requested Python version
    import subprocess
    try:
        result = subprocess.run([python_cmd, "--version"], capture_output=True, text=True, check=True)
        requested_version = result.stdout.strip()
    except Exception:
        requested_version = "unknown"

    # Check if venv exists and verify Python version matches
    if venv_path.exists():
        # Get venv Python path
        if OS_INFO["system"] == "Linux" or OS_INFO["system"] == "macOS" or OS_INFO["system"] == "Darwin":
            venv_python = Path.cwd() / ".venv" / "bin" / "python"
        else:
            venv_python = Path.cwd() / ".venv" / "Scripts" / "python.exe"
        
        if venv_python.exists():
            try:
                result = subprocess.run([str(venv_python), "--version"], capture_output=True, text=True, check=True)
                venv_version = result.stdout.strip()
                
                # Check if versions match (compare major.minor)
                requested_major_minor = '.'.join(requested_version.split()[1].split('.')[:2])
                venv_major_minor = '.'.join(venv_version.split()[1].split('.')[:2])
                
                if requested_major_minor != venv_major_minor:
                    print_warning(f"Existing venv uses Python {venv_version}, but requested Python {requested_version}")
                    print(f"Recreating venv with Python {requested_version}...")
                    import shutil
                    shutil.rmtree(venv_path)
                    run_command([python_cmd, "-m", "venv", ".venv"])
                else:
                    print(f"Using existing venv with Python {venv_version}")
            except Exception as e:
                print_warning(f"Could not verify venv Python version: {e}")
                print("Recreating venv...")
                import shutil
                shutil.rmtree(venv_path)
                run_command([python_cmd, "-m", "venv", ".venv"])
        else:
            # Venv directory exists but Python executable missing, recreate
            print_warning("Venv directory exists but Python executable not found. Recreating...")
            import shutil
            shutil.rmtree(venv_path)
            run_command([python_cmd, "-m", "venv", ".venv"])
    else:
        print(f"Creating new venv with Python {requested_version}...")
        run_command([python_cmd, "-m", "venv", ".venv"])
    
    # Get path to venv Python
    if OS_INFO["system"] == "Linux" or OS_INFO["system"] == "macOS" or OS_INFO["system"] == "Darwin":
        python_cmd = str(Path.cwd() / ".venv" / "bin" / "python")
        pip_cmd = str(Path.cwd() / ".venv" / "bin" / "pip")
    else:
        python_cmd = str(Path.cwd() / ".venv" / "Scripts" / "python.exe")
        pip_cmd = str(Path.cwd() / ".venv" / "Scripts" / "pip.exe")

    print_warning("Note: To use this venv in your shell, activate it with:")
    if OS_INFO["system"] == "Windows":
        print("      .venv\\Scripts\\activate")
    else:
        print("      source .venv/bin/activate")
    
    return python_cmd, pip_cmd


# ============================================================================
# Step 2: Install Chronos
# ============================================================================

def install_chronos(python_cmd: str, pip_cmd: str) -> bool:
    """Install Chronos and its dependencies."""
    print_section("Step 3: Installing Chronos")

    # Install Chronos from GitHub
    try:
        if not Path("chronos/aws_chronos").exists():
            print("Cloning Chronos from GitHub...")
            run_command(["git", "clone", CHRONOS_GIT_URL, "chronos/aws_chronos"])

        print("Installing Chronos dependencies...") 
        run_command([
            pip_cmd, "install", "-e", "chronos/aws_chronos[all]"
        ])

        print_success("Chronos installed successfully!")
        return True
    except Exception as e:
        print_error(f"Failed to install Chronos: {e}")
        return False


# ============================================================================
# Step 3: Install Lag-Llama
# ============================================================================

def install_lag_llama(python_cmd: str, pip_cmd: str) -> bool:
    """Install Lag-Llama dependencies."""
    print_section("Step 3: Installing Lag-Llama")
    
    try:
        if not Path("llama/lag_llama").exists():
            print("Cloning lag-llama from GitHub...")
            run_command(["git", "clone", LLAMA_GIT_URL, "llama/lag_llama"])
        
        # Install pandas>=2.2.0 first for Python 3.13 compatibility
        # Older pandas versions don't support Python 3.13
        print("Installing pandas (Python 3.13 compatible version)...")
        try:
            run_command([pip_cmd, "install", "--upgrade", "pandas>=2.2.0"])
        except Exception as e:
            print_warning(f"Failed to install pandas>=2.2.0: {e}")
            print("Continuing with requirements.txt installation...")
    
        # Install dependencies
        print("Installing lag-llama dependencies...")
        run_command([
            pip_cmd, "install", "-r", "llama/lag_llama/requirements.txt"
        ])

        run_command([
            pip_cmd, "install", "-e", "llama/lag_llama"
        ])

        print_success("Lag-Llama installed successfully!")
        return True
    except Exception as e:
        print_error(f"Failed to install Lag-Llama: {e}")
        return False


# ============================================================================
# Step 4: Download Models
# ============================================================================

def download_models(python_cmd: str, pip_cmd: str) -> bool:
    """Download pre-trained models."""
    print_section("Step 4: Downloading Models")

    model_path = Path(f"llama/models/{LAG_LLAMA_MODEL_FILE}")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Check if model already exists
    if model_path.exists():
        print_warning(f"Lag-Llama model already exists")
        print("Note: Chronos models will be downloaded automatically on first use")
        return True
    
    try:
        print("Downloading Lag-Llama model from HuggingFace...")
        print("This may take several minutes...")

        run_command([
            pip_cmd, "install", "-r", "requirements.txt"
        ])
        
        run_command([
            python_cmd, "scripts/download_model.py",
            "--repo-id", LAG_LLAMA_MODEL_REPO,
            "--filename", LAG_LLAMA_MODEL_FILE,
            "--local-dir", str(model_path.parent.resolve())
        ])
        
        print_success("Lag-Llama model downloaded successfully!")
        print("Note: Chronos models will be downloaded automatically on first use")
        return True
    except Exception as e:
        print(e)
        print_error(f"Failed to download model: {e}")
        print(f"You can manually download from: https://huggingface.co/{LAG_LLAMA_MODEL_REPO}")
        return False


# ============================================================================
# Step 5: Install R and R Packages
# ============================================================================

def install_r_packages() -> bool:
    """Install R packages: daltoolbox and tspredit."""
    print_section("Step 5: Installing R Packages")
    
    # Check if R is available
    r_cmd = None
    if check_command_exists("Rscript"):
        r_cmd = "Rscript"
    elif check_command_exists("R"):
        r_cmd = "R"
    else:
        print_error("R not found. Please install R first.")
        print("Installation instructions:")
        print("  macOS: brew install r")
        print("  Linux: sudo apt-get install r-base")
        print("  Windows: Download from https://cran.r-project.org/")
        return False
    
    try:
        print("Note: R package installation can take 10-30 minutes, especially for GitHub packages.")
        print("This is normal - they need to download, compile, and install many dependencies.")
        print()
        
        # Install remotes package if not available
        print("Checking remotes package...")
        run_command([
            r_cmd, "--vanilla", "-e",
            "if (!require('remotes', quietly=TRUE)) install.packages('remotes', repos='https://cloud.r-project.org/')"
        ])
        
        # Install daltoolbox from GitHub (this can take 10-20 minutes)
        print("Installing daltoolbox from GitHub...")
        print("  This may take 10-20 minutes - downloading and compiling dependencies...")
        run_command([
            r_cmd, "--vanilla", "-e",
            "remotes::install_github('cefet-rj-dal/daltoolbox', upgrade='never', quiet=FALSE)"
        ])
        
        # Install tspredit from GitHub (this can take 5-10 minutes)
        print("Installing tspredit from GitHub...")
        print("  This may take 5-10 minutes - downloading and compiling...")
        run_command([
            r_cmd, "--vanilla", "-e",
            "remotes::install_github('cefet-rj-dal/tspredit', upgrade='never', quiet=FALSE)"
        ])
        
        # Install other required R packages
        print("Installing additional R packages...")
        required_packages = [
            "dplyr", "ggplot2", "stringi", "stringr"
        ]
        for pkg in required_packages:
            print(f"  Installing {pkg}...")
            run_command([
                r_cmd, "--vanilla", "-e",
                f"if (!require('{pkg}', quietly=TRUE)) install.packages('{pkg}', repos='https://cloud.r-project.org/', quiet=FALSE)"
            ])
        
        print_success("R packages installed successfully!")
        return True
    except Exception as e:
        print_error(f"Failed to install R packages: {e}")
        print_warning("You can install R packages manually later if needed:")
        print("  Rscript -e \"remotes::install_github('cefet-rj-dal/daltoolbox')\"")
        print("  Rscript -e \"remotes::install_github('cefet-rj-dal/tspredit')\"")
        return False


# ============================================================================
# Step 6: Create Output Directories
# ============================================================================

def create_output_directories() -> bool:
    """Create necessary output directories."""
    print_section("Step 6: Creating Output Directories")
    
    for idx, dir_path in enumerate(OUTPUT_DIRS):
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print_success(f"✅ {idx}/{len(OUTPUT_DIRS)} Created:  {dir_path}")
    
    return True

# ============================================================================
# Main Bootstrap Flow
# ============================================================================

def main():
    """Main Bootstrap Flow."""
    try:

        # Use the Python executable that's running this script
        pip_cmd = "pip"
        python_cmd = sys.executable  # Use the Python that's running this script
        
        print_section("LLM Prediction Project Bootstrap")
        print(f"Project: {Path.cwd()}")
        print(f"OS: {OS_INFO['system']} {OS_INFO['release']}")
        print(f"Python: {OS_INFO['python_version']}")
        
        if not check_prerequisites():
            raise Exception("Missing prerequisites")

        if not NO_ENV:
            python_cmd, pip_cmd = create_virtual_environment(OS_INFO, python_cmd, pip_cmd)
            if not python_cmd or not pip_cmd:
                raise Exception("Failed to create virtual environment")
        
        if not install_chronos(python_cmd, pip_cmd):
            raise Exception("Failed to install Chronos")
        
        if not install_lag_llama(python_cmd, pip_cmd):
            raise Exception("Failed to install Lag-Llama")

        if not download_models(python_cmd, pip_cmd):
            print_warning("Model download failed, but continuing...")
        
        if not install_r_packages():
            print_warning("R package installation failed or skipped, but continuing...")
            print_warning("You can install R packages manually later if needed for experiments.")
        
        if not create_output_directories():
            raise Exception("Failed to create output directories")
        
        print_section("✅ Bootstrap Complete!")
        print("\nYou're ready to go!")
        sys.exit(0)

    except Exception as e:
        print_error("\n❌ Bootstrap failed:")
        print_error(f"{e}")
        raise e
        sys.exit(1)


if __name__ == "__main__":
    main()

