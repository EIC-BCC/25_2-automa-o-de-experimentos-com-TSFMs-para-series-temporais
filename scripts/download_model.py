import argparse
from huggingface_hub import hf_hub_download

arg_parser = argparse.ArgumentParser(
    description="Bootstrap Script for LLM Prediction Project",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter
)
arg_parser.add_argument("--repo-id", type=str, help="Huggingface repo id", required=True)
arg_parser.add_argument("--filename", type=str, help="Huggingface filename", required=True)
arg_parser.add_argument("--local-dir", type=str, help="Local directory to download the model", required=True)
args = arg_parser.parse_args()

LAG_LLAMA_MODEL_REPO = args.repo_id
LAG_LLAMA_MODEL_FILE = args.filename
MODEL_PATH = args.local_dir

hf_hub_download(
    repo_id=LAG_LLAMA_MODEL_REPO,
    filename=LAG_LLAMA_MODEL_FILE,
    local_dir=MODEL_PATH
)