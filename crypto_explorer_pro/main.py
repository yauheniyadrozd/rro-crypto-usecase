import sys

if __name__ == "__main__":
    if "--check" in sys.argv[1:]:
        from crypto_explorer_pro.selfcheck import main as run_checks

        raise SystemExit(run_checks())

    from crypto_explorer_pro.app import run

    run()
