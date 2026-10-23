"""All analysis settings, including action, are supplied by one config file."""
import argparse
from .analysis import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg, tables = run(args.config)
    print(f"{cfg['name']}: {len(tables['inputs'])} maps; {len(tables['pairs'])} pairs")
    print(f"Action: {cfg.get('action', 'compute')}; output: {cfg['output_dir']}")


if __name__ == "__main__":
    main()
