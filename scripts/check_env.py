"""Check that the .env file is set up correctly WITHOUT printing the secret."""
from pathlib import Path
import os
import sys

from dotenv import load_dotenv

# The project root is one folder above this "scripts" folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"

# The placeholder text from .env.example - it must have been replaced
PLACEHOLDER = "replace_with_your_private_api_key"
REQUIRED = ["ROBOFLOW_API_KEY", "ROBOFLOW_WORKSPACE", "ROBOFLOW_PROJECT"]


def main() -> int:
    """Return 0 if everything is fine, 1 otherwise."""
    if not ENV_FILE.exists():
        print("FAIL: .env not found at", ENV_FILE)
        return 1

    load_dotenv(ENV_FILE)
    all_ok = True

    for name in REQUIRED:
        value = os.getenv(name, "").strip()
        if not value:
            print(f"FAIL: {name} is missing or empty")
            all_ok = False
        elif name == "ROBOFLOW_API_KEY":
            if value == PLACEHOLDER:
                print("FAIL: ROBOFLOW_API_KEY still has the placeholder value")
                all_ok = False
            else:
                # Only the length is shown - the key itself is never printed
                print(f"OK  : ROBOFLOW_API_KEY is set (length {len(value)})")
        else:
            print(f"OK  : {name} = {value}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
