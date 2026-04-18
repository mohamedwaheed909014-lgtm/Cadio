import os
import sys
from pathlib import Path

from huggingface_hub import HfApi


PROJECT_DIR = Path(r"C:\Users\ADMIN\mistral-openscad-chat")
IGNORE_PATTERNS = [
    ".git/*",
    ".venv/*",
    "backend/.venv/*",
    "**/__pycache__/*",
    "*.pyc",
    "*.pyo",
    "*.pyd",
    "*.log",
]


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python deploy_to_hf_space.py YOUR_USERNAME/SPACE_NAME")
        return 1

    space_id = sys.argv[1].strip()
    token = os.getenv("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set.")
        print("Set it first in PowerShell, then rerun:")
        print('$env:HF_TOKEN = "hf_your_token_here"')
        return 1

    api = HfApi(token=token)

    print(f"Creating or reusing Hugging Face Space: {space_id}")
    api.create_repo(
        repo_id=space_id,
        repo_type="space",
        space_sdk="docker",
        private=False,
        exist_ok=True,
    )

    openai_api_key = os.getenv("OPENAI_API_KEY")
    if openai_api_key:
        print("Setting OPENAI_API_KEY secret in the Space...")
        api.add_space_secret(space_id, "OPENAI_API_KEY", openai_api_key)
    else:
        print("OPENAI_API_KEY is not set locally, so no Space secret was created.")

    print("Uploading project files...")
    api.upload_folder(
        repo_id=space_id,
        repo_type="space",
        folder_path=str(PROJECT_DIR),
        ignore_patterns=IGNORE_PATTERNS,
    )

    print("")
    print("Deployment submitted successfully.")
    print(f"Space page: https://huggingface.co/spaces/{space_id}")
    print(f"Public app URL: https://{space_id.replace('/', '-')}.hf.space")
    print("The first build can take a few minutes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
