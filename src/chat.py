import json, time
from src.generate import answer
from src.config import RESULTS, CONFIGS

def run(cfg="E", rewrite=False):
    RESULTS.mkdir(parents=True, exist_ok=True)
    show_ctx, history = False, []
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
            parts = q.split()
            if len(parts) == 2 and parts[1].upper() in CONFIGS:
                cfg = parts[1].upper()
                print("config:", cfg)
            else:
                print(f"usage: /config <{'|'.join(CONFIGS)}>")
            continue
        if q == "/ctx":
            show_ctx = not show_ctx
            print("show contexts:", show_ctx)
            continue
        rq = q
        if rewrite and history: 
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
