"""Chạy ma trận experiment; chuyển các hyperparameter của từng dòng vào train.py."""
import argparse, subprocess, yaml

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--base-config", default="configs/base.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    for exp in cfg["experiments"]:
        run_name = f'{exp["id"]}_{exp["model"]}_{exp["purpose"]}_seed{exp["seed"]}'
        cmd = ["python", "scripts/train.py", "--config", args.base_config,
               "--model", exp["model"], "--run-name", run_name,
               "--seed", str(exp["seed"]), "--learning-rate", str(exp["learning_rate"]),
               "--batch-size", str(exp["batch_size"]), "--epochs", str(exp["epochs"])]
        print("RUN:", " ".join(cmd))
        subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()
