from pathlib import Path

PROJECT_STRUCTURE = [
    "src",
    "src/core",
    "src/adapters",
    "src/adapters/line",
    "src/analytics",
    "src/report",
    "src/ui",
    "data",
    "data/samples",
    "notebooks",
    "tests",
]

def main():
    root = Path(__file__).parent

    for rel_path in PROJECT_STRUCTURE:
        path = root / rel_path
        path.mkdir(parents=True, exist_ok=True)
        print(f"✓ created: {path}")

    print("\nProject structure initialized.")

if __name__ == "__main__":
    main()
