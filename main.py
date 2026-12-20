import argparse


def _ask(prompt, default):
    val = input(f"{prompt} [{default}]: ").strip()
    return val or default


def menu():
    from src.residency import ensure_generator, ensure_judge
    from src.chat import run as chat_run
    from demo import run as demo_run
    from src.generate import run as gen_run
    from src.evaluate import run as judge_run
    from src.report import run as report_run

    while True:
        print("\n=== Stardew Valley RAG ===")
        print("1. Chat (interactive)")
        print("2. Demo (A vs E showcase)")
        print("3. Generate answers (Phase 1)")
        print("4. Judge & Report (Phase 2)")
        print("5. Report only")
        print("0. Exit")
        try:
            choice = input("\nSelect> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if choice == "0" or choice.lower() in ("exit", "quit"):
            break
        try:
            if choice == "1":
                cfg = _ask("Config (A-E)", "E").upper()
                rw = _ask("Rewrite follow-ups? (y/N)", "n").lower().startswith("y")
                ensure_generator()
                chat_run(cfg, rw)
            elif choice == "2":
                cfgs = _ask("Configs (comma-separated)", "A,E").upper()
                demo_run(tuple(c.strip() for c in cfgs.split(",") if c.strip()))
            elif choice == "3":
                cfgs = _ask("Configs", "ABCDE").upper()
                ensure_generator()
                gen_run(cfgs)
            elif choice == "4":
                cfgs = _ask("Configs", "ABCDE").upper()
                ensure_judge()
                judge_run(cfgs)
                report_run()
            elif choice == "5":
                report_run()
            else:
                print("Invalid option. Enter 0-5.")
        except SystemExit as e:
            print(e)
        except KeyboardInterrupt:
            print("\nInterrupted; returning to menu.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Stardew RAG CLI")
    p.add_argument("--chat", action="store_true", help="Jump straight into chat")
    p.add_argument("--config", default="E")
    p.add_argument("--rewrite", action="store_true")
    a = p.parse_args()
    if a.chat:
        from src.chat import run as chat_run

        chat_run(a.config, a.rewrite)
    else:
        menu()
