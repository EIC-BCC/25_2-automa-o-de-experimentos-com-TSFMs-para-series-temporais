"""
Common Library Functions for Time Series Forecasting
OS-agnostic utility functions for both Chronos and Lag-Llama
"""

import os
import sys
import platform
import subprocess
from pathlib import Path
from typing import Optional, List, Dict, Any
import json


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent.absolute()


def get_python_executable() -> str:
    """Get the appropriate Python executable for the current OS."""
    return sys.executable


def get_os_info() -> Dict[str, str]:
    """Get information about the current operating system."""
    return {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version()
    }


def print_section(title: str, width: int = 70):
    """Print a formatted section title."""
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width + "\n")


def print_success(message: str):
    """Print a success message."""
    print(f"✅ {message}")


def print_error(message: str):
    """Print an error message."""
    print(f"❌ {message}")


def print_warning(message: str):
    """Print a warning message."""
    print(f"⚠️ {message}")


def check_python_version(min_version: tuple = (3, 8)) -> bool:
    """Check if Python version meets minimum requirement."""
    current = sys.version_info[:2]
    if current >= min_version:
        print_success(f"Python {'.'.join(map(str, current))} detected")
        return True
    else:
        print_error(f"Python {'.'.join(map(str, min_version))}+ required, found {'.'.join(map(str, current))}")
        return False


def check_command_exists(command: str) -> bool:
    """Check if a command exists in the system PATH."""
    try:
        if platform.system() == "Windows":
            subprocess.run(
                ["where", command],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True
            )
        else:
            subprocess.run(
                ["which", command],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True
            )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def run_command(
    command: List[str],
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    capture_output: bool = False,
    check: bool = True
) -> subprocess.CompletedProcess:
    """
    Run a command in a cross-platform way.
    
    Args:
        command: Command and arguments as list
        cwd: Working directory
        env: Environment variables
        capture_output: Capture stdout/stderr
        check: Raise exception on non-zero exit
    
    Returns:
        CompletedProcess object
    """
    if cwd:
        cwd = Path(cwd).absolute()
    
    # Merge environment variables
    cmd_env = os.environ.copy()
    if env:
        cmd_env.update(env)
    
    return subprocess.run(
        command,
        cwd=cwd,
        env=cmd_env,
        capture_output=capture_output,
        text=True,
        check=check
    )


def create_virtualenv(venv_path: Path, python_exe: Optional[str] = None) -> bool:
    """
    Create a Python virtual environment.
    
    Args:
        venv_path: Path where venv should be created
        python_exe: Python executable to use (default: current)
    
    Returns:
        True if successful, False otherwise
    """
    if python_exe is None:
        python_exe = get_python_executable()
    
    venv_path = Path(venv_path).absolute()
    
    if venv_path.exists():
        print_warning(f"Virtual environment already exists at {venv_path}")
        return True
    
    try:
        print(f"Creating virtual environment at {venv_path}...")
        run_command([python_exe, "-m", "venv", str(venv_path)])
        print_success(f"Virtual environment created")
        return True
    except subprocess.CalledProcessError as e:
        print_error(f"Failed to create virtual environment: {e}")
        return False


def get_venv_python(venv_path: Path) -> Path:
    """Get the Python executable from a virtual environment."""
    venv_path = Path(venv_path).absolute()
    
    if platform.system() == "Windows":
        python_exe = venv_path / "Scripts" / "python.exe"
    else:
        python_exe = venv_path / "bin" / "python"
    
    if not python_exe.exists():
        raise FileNotFoundError(f"Python executable not found in venv: {python_exe}")
    
    return python_exe


def get_venv_pip(venv_path: Path) -> Path:
    """Get the pip executable from a virtual environment."""
    venv_path = Path(venv_path).absolute()
    
    if platform.system() == "Windows":
        pip_exe = venv_path / "Scripts" / "pip.exe"
    else:
        pip_exe = venv_path / "bin" / "pip"
    
    if not pip_exe.exists():
        raise FileNotFoundError(f"pip executable not found in venv: {pip_exe}")
    
    return pip_exe


def install_requirements(
    requirements_file: Path,
    venv_path: Optional[Path] = None,
    upgrade: bool = False
) -> bool:
    """
    Install Python packages from requirements file.
    
    Args:
        requirements_file: Path to requirements.txt
        venv_path: Virtual environment to use (None for current environment)
        upgrade: Whether to upgrade packages
    
    Returns:
        True if successful, False otherwise
    """
    requirements_file = Path(requirements_file).absolute()
    
    if not requirements_file.exists():
        print_error(f"Requirements file not found: {requirements_file}")
        return False
    
    # Get pip executable
    if venv_path:
        try:
            pip_exe = str(get_venv_pip(venv_path))
        except FileNotFoundError as e:
            print_error(str(e))
            return False
    else:
        pip_exe = "pip"
    
    # Build command
    cmd = [pip_exe, "install", "-r", str(requirements_file)]
    if upgrade:
        cmd.append("--upgrade")
    
    try:
        print(f"Installing packages from {requirements_file.name}...")
        run_command(cmd)
        print_success("Packages installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print_error(f"Failed to install packages: {e}")
        return False


def check_cuda_available() -> bool:
    """Check if CUDA is available for PyTorch."""
    try:
        import torch
        available = torch.cuda.is_available()
        if available:
            device_count = torch.cuda.device_count()
            device_name = torch.cuda.get_device_name(0)
            print_success(f"CUDA available: {device_count} device(s)")
            print(f"  Primary device: {device_name}")
        else:
            print_warning("CUDA not available, will use CPU")
        return available
    except ImportError:
        print_warning("PyTorch not installed yet")
        return False


def load_config(config_path: Path) -> Optional[Dict[str, Any]]:
    """Load configuration from JSON or YAML file."""
    config_path = Path(config_path).absolute()
    
    if not config_path.exists():
        print_error(f"Config file not found: {config_path}")
        return None
    
    try:
        if config_path.suffix == '.json':
            with open(config_path, 'r') as f:
                return json.load(f)
        elif config_path.suffix in ['.yaml', '.yml']:
            import yaml
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        else:
            print_error(f"Unsupported config format: {config_path.suffix}")
            return None
    except Exception as e:
        print_error(f"Failed to load config: {e}")
        return None


def save_config(config: Dict[str, Any], config_path: Path) -> bool:
    """Save configuration to JSON or YAML file."""
    config_path = Path(config_path).absolute()
    
    try:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        if config_path.suffix == '.json':
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
        elif config_path.suffix in ['.yaml', '.yml']:
            import yaml
            with open(config_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False)
        else:
            print_error(f"Unsupported config format: {config_path.suffix}")
            return False
        
        print_success(f"Config saved to {config_path}")
        return True
    except Exception as e:
        print_error(f"Failed to save config: {e}")
        return False


def ensure_directory(path: Path) -> bool:
    """Ensure a directory exists, creating it if necessary."""
    path = Path(path).absolute()
    try:
        path.mkdir(parents=True, exist_ok=True)
        return True
    except Exception as e:
        print_error(f"Failed to create directory {path}: {e}")
        return False


def download_file(url: str, destination: Path, show_progress: bool = True) -> bool:
    """
    Download a file from URL to destination.
    
    Args:
        url: URL to download from
        destination: Destination file path
        show_progress: Show download progress
    
    Returns:
        True if successful, False otherwise
    """
    try:
        import requests
        from tqdm import tqdm
        
        destination = Path(destination).absolute()
        destination.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"Downloading from {url}...")
        
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(destination, 'wb') as f:
            if show_progress and total_size > 0:
                with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))
            else:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
        
        print_success(f"Downloaded to {destination}")
        return True
    except Exception as e:
        print_error(f"Failed to download file: {e}")
        return False


def get_device() -> str:
    """Get the appropriate device for PyTorch (cuda/cpu/mps)."""
    try:
        import torch
        
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    except ImportError:
        return "cpu"


if __name__ == "__main__":
    # Display system information
    print_section("System Information")
    info = get_os_info()
    for key, value in info.items():
        print(f"{key}: {value}")
    
    print(f"\nProject root: {get_project_root()}")
    print(f"Python executable: {get_python_executable()}")
    print(f"Device: {get_device()}")

