"""Unified entry for the two original, distinct ablation protocols."""
import sys

def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python -m experiments.run_ablation {l2,l4} [original options]")
        print("Use l2 --help or l4 --help for protocol-specific arguments.")
        return
    mode = sys.argv.pop(1)
    if mode == "l2":
        from experiments._ablation_l2 import main as run
    elif mode == "l4":
        from experiments._ablation_l4 import main as run
    else:
        raise SystemExit("Expected ablation protocol l2 or l4")
    run()

if __name__ == "__main__":
    main()
