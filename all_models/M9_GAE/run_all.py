import argparse
import os
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing .pkl datasets")
    parser.add_argument("--python", type=str, default=sys.executable, help="Python executable")
    args, unknown = parser.parse_known_args()

    # only SemanticGraph datasets
    pkl_files = sorted(
        os.path.join(args.data_dir, f)
        for f in os.listdir(args.data_dir)
        if f.startswith("SemanticGraph_delta_") and f.endswith(".pkl")
    )

    if not pkl_files:
        raise FileNotFoundError(f"No SemanticGraph_delta_*.pkl files found in {args.data_dir}")

    for path in pkl_files:
        print("\n" + "=" * 80)
        print(f"Running: {os.path.basename(path)}")
        print("=" * 80)

        cmd = [args.python, os.path.join("all_models", "M9_GAE", "train_eval.py"), "--data_path", path] + unknown
        proc = subprocess.run(cmd)

        if proc.returncode != 0:
            print(f"[ERROR] Failed on {os.path.basename(path)} (returncode={proc.returncode})")
            continue

    print("\nDone.")

if __name__ == "__main__":
    main()
