import os
import sys
import requests

def main():
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    dest_path = "data/raw/tinyshakespeare.txt"

    print(f"Downloading Tiny Shakespeare dataset from {url}...")
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
    except Exception as e:
        print(f"Error: Failed to download dataset. Details: {e}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    with open(dest_path, "w", encoding="utf-8") as f:
        f.write(response.text)

    print(f"Dataset downloaded successfully and saved to {dest_path}")

if __name__ == "__main__":
    main()
