import json, time
from src.generate import answer
from src.config import RESULTS

def run(cfg="E", rewrite=False):
    cfg, show_ctx, history = cfg, rewrite, []
    log = (RESULTS / "chat_log.jsonl").open("a", encoding="utf-8")
    print(f"Stardew RAG chat · config {cfg} · /help for commands")
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q in ("/quit", "/exit"):
            break
        if q == "/help":
            print("/config A-E · /ctx · /quit")
            continue
        if q.startswith("/config"):
            cfg = q.split()[-1].upper()
            print("config:", cfg)
            continue
        if q == "/ctx":
            show_ctx = not show_ctx
            print("show contexts:", show_ctx)
            continue
        rq = q
        if cfg.rewrite and history:  # optional follow-up handling
            from src.llm import chat

            rq = chat(
                [
                    {
                        "role": "system",
                        "content": "Rewrite the follow-up as a standalone "
                        "Stardew Valley question. Output only the question.",
                    },
                    {
                        "role": "user",
                        "content": f"Previous Q: {history[-1][0]}\n"
                        f"Previous A: {history[-1][1][:300]}\nFollow-up: {q}",
                    },
                ],
                temperature=0,
            )
            print("(rewritten:", rq.strip(), ")")
        t0 = time.time()
        text, contexts, hits = answer(rq, config=cfg)
        dt = time.time() - t0
        print(f"\n[{cfg} · {dt:.1f}s]\n{text}")
        print("sources:", hits)
        if show_ctx:
            for i, c in enumerate(contexts):
                print(f"--- ctx{i+1} ---\n{c[:400]}")
        history.append((q, text))
        log.write(
            json.dumps(
                {
                    "config": cfg,
                    "q": q,
                    "rewritten": rq,
                    "answer": text,
                    "hit_ids": hits,
                    "seconds": round(dt, 1),
                }
            )
            + "\n"
        )
        log.flush()
    log.close()
