"""
Phase 2 agentic-robotics items (14_Agentic_Robotics) on a text blocks world, small local LLM (S-run).

World: 3-5 blocks (A-E) in stacks on a table. Skill: move(X, Y) puts clear block X on clear block Y or on "table".
Tasks: 40 random (start, goal) pairs per method, seed 777; step budget = 2 x optimal + 2 (optimal from BFS).

  plan       LLM_Task_Planning: the LLM writes the whole plan (one "move X Y" per line), executed open loop
  code       CodeAsPolicies: the LLM writes Python that calls move(x, y), is_clear(x), on(x); run in a restricted
             namespace (no builtins except range / len / print, 200-call limit)
  saycan     SayCan: every step all skill texts are scored by the LLM log-likelihood ("say") and multiplied by the
             simulator affordance (1 if legal, else 0, "can"); best skill executed; closed loop
  monologue  InnerMonologue: closed loop, the LLM proposes the next move with textual feedback of the last result
             (success / failure / scene); 20 % of moves fail at random (injected) and must be retried
  hier       Hierarchical_Task_Execution: the LLM gives the goal towers as ordered sub-goals ("X on Y"); a scripted
             low-level skill executor achieves each sub-goal (clear, then move)
  multi      Multi_Robot_Agent_Coordination: two robots act in the same step ("R1: move X Y; R2: move Z W"); a step
             with a conflict (same block, or one robot's target is the other's block) executes nothing
Reference: a random legal policy with the same step budget. Pass: parse rate >= 0.8 and success >= random + 0.05.
"""

import argparse
import itertools
import re
import time
from collections import deque

import numpy as np
import torch

import p2common as P

NAMES = "ABCDE"


# ----------------------------------------------------------------------------- world
def canon(state):
    return tuple(sorted(tuple(s) for s in state if s))


def describe(state):
    parts = []
    for s in canon(state):
        parts.append(" on ".join(reversed(s)) + " on table" if len(s) > 1 else f"{s[0]} on table")
    return "; ".join(parts)


def clear_blocks(state):
    return {s[-1] for s in state if s}


def legal(state, x, y):
    cl = clear_blocks(state)
    return x in cl and x != y and (y == "table" or y in cl)


def apply(state, x, y):
    st = [list(s) for s in state]
    for s in st:
        if s and s[-1] == x:
            s.pop()
            break
    if y == "table":
        st.append([x])
    else:
        for s in st:
            if s and s[-1] == y:
                s.append(x)
                break
    return canon(st)


def moves(state):
    blocks = [b for s in state for b in s]
    return [(x, y) for x in blocks for y in blocks + ["table"] if legal(state, x, y)
            and not (y == "table" and any(len(s) == 1 and s[0] == x for s in state))]


def bfs(start, goal):
    start, goal = canon(start), canon(goal)
    q, seen = deque([(start, [])]), {start}
    while q:
        s, path = q.popleft()
        if s == goal:
            return path
        for m in moves(s):
            n = apply(s, *m)
            if n not in seen:
                seen.add(n)
                q.append((n, path + [m]))
    return None


def random_state(rng, blocks):
    b = list(blocks)
    rng.shuffle(b)
    st, cur = [], []
    for x in b:
        cur.append(x)
        if rng.rand() < 0.45:
            st.append(cur)
            cur = []
    if cur:
        st.append(cur)
    return canon(st)


def make_tasks(n, seed=777):
    rng = np.random.RandomState(seed)
    tasks = []
    while len(tasks) < n:
        k = rng.randint(3, 6)
        s, g = random_state(rng, NAMES[:k]), random_state(rng, NAMES[:k])
        p = bfs(s, g)
        if p and 2 <= len(p) <= 6:
            tasks.append((s, g, len(p)))
    return tasks


# ----------------------------------------------------------------------------- LLM
class LLM:
    def __init__(self, mid, dev, four_bit=False):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(mid)
        if four_bit:
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
            self.m = AutoModelForCausalLM.from_pretrained(mid, quantization_config=q, device_map={"": 0}).eval()
        else:
            try:
                self.m = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float16).to(dev).eval()
            except TypeError:
                self.m = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float16).to(dev).eval()
        self.dev = dev
        self.log = []                       # (prompt tail, answer) of the first calls, saved in result.json

    def _prompt(self, user):
        msgs = [{"role": "system", "content": "You control a robot arm in a blocks world. Be brief and exact."},
                {"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def gen(self, user, max_new=160):
        ids = self.tok(self._prompt(user), return_tensors="pt").to(self.dev)
        out = self.m.generate(**ids, max_new_tokens=max_new, do_sample=False,
                              pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        ans = self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        if len(self.log) < 12:
            self.log.append({"prompt_tail": user[-300:], "answer": ans[:400]})
        return ans

    @torch.no_grad()
    def score(self, user, options, chunk=6):
        """Mean log-probability of each option text as the assistant answer (options scored in chunks)."""
        if len(options) > chunk:
            return [v for i in range(0, len(options), chunk) for v in self.score(user, options[i:i + chunk], chunk)]
        pre = self._prompt(user)
        pre_ids = self.tok(pre, return_tensors="pt")["input_ids"][0]
        seqs = [torch.cat([pre_ids, self.tok(o, add_special_tokens=False, return_tensors="pt")["input_ids"][0]])
                for o in options]
        L = max(len(s) for s in seqs)
        pad = self.tok.pad_token_id or self.tok.eos_token_id
        batch = torch.full((len(seqs), L), pad, dtype=torch.long)
        att = torch.zeros_like(batch)
        for i, s in enumerate(seqs):
            batch[i, :len(s)], att[i, :len(s)] = s, 1
        logits = self.m(input_ids=batch.to(self.dev), attention_mask=att.to(self.dev)).logits.float()
        lp = torch.log_softmax(logits[:, :-1], -1).gather(2, batch[:, 1:, None].to(self.dev))[..., 0]
        out = []
        n0 = len(pre_ids)
        for i, s in enumerate(seqs):
            out.append(float(lp[i, n0 - 1:len(s) - 1].mean()))
        return out


MOVE_RE = re.compile(r"move\s*\(?\s*['\"]?([A-E])['\"]?\s*,?\s*['\"]?(table|[A-E])['\"]?\s*\)?", re.I)


def parse_moves(text):
    return [(x.upper(), y if y.lower() == "table" else y.upper()) for x, y in MOVE_RE.findall(text)]


EXAMPLE = ("Example. Current scene: B on A on table; C on table. Goal scene: A on C on table; B on table.\n"
           "Reasoning: B is on A, so B must leave first; then A can go onto C.\n"
           "Plan:\nmove B table\nmove A C\n"
           "(\"X on Y on table\" lists one stack from top to bottom: X is on Y, Y is on the table.)\n\n")


def task_text(s, g):
    return (EXAMPLE + f"Now. Current scene: {describe(s)}.\nGoal scene: {describe(g)}.\n"
            "Only a block with nothing on it can be moved, onto the table or onto another clear block.")


# ----------------------------------------------------------------------------- methods
def run_plan(llm, s, g, budget, rng):
    txt = llm.gen(task_text(s, g) + "\nWrite the shortest plan, one line per step, exactly in the form: move X Y "
                  "(Y is a block or table). No other text.")
    plan = parse_moves(txt)
    for x, y in plan[:budget]:
        if not legal(s, x, y):
            break
        s = apply(s, x, y)
    return s == canon(g), bool(plan)


def run_code(llm, s, g, budget, rng):
    txt = llm.gen(task_text(s, g) + "\nWrite Python code (no imports, no function definitions needed) that solves "
                  "the task by calling move(x, y) with block names as strings, 'table' for the table. You may use "
                  "is_clear(x) and on(x) (returns what x is on). Output only code.", max_new=220)
    code = re.sub(r"```(python)?", "", txt)
    st = {"s": s, "n": 0}

    def move(x, y):
        st["n"] += 1
        if st["n"] > 200:
            raise RuntimeError("call limit")
        x, y = str(x).upper(), ("table" if str(y).lower() == "table" else str(y).upper())
        if legal(st["s"], x, y):
            st["s"] = apply(st["s"], x, y)
            return True
        return False

    def is_clear(x):
        return str(x).upper() in clear_blocks(st["s"])

    def on(x):
        for t in st["s"]:
            if str(x).upper() in t:
                i = t.index(str(x).upper())
                return "table" if i == 0 else t[i - 1]
        return None
    ok_parse = True
    try:
        exec(compile(code, "<llm>", "exec"), {"__builtins__": {"range": range, "len": len, "print": lambda *a: None}},
             {"move": move, "is_clear": is_clear, "on": on})
    except SyntaxError:
        ok_parse = False
    except Exception:      # noqa: BLE001
        pass
    return st["s"] == canon(g), ok_parse


def run_saycan(llm, s, g, budget, rng):
    hist = []
    for _ in range(budget):
        if s == canon(g):
            break
        cand = moves(s)
        opts = [f"move {x} {y}" for x, y in cand]
        sc = llm.score(task_text(s, g) + ("\nDone so far: " + ", ".join(hist) if hist else "") +
                       "\nWhat is the single next step? Answer as: move X Y", opts)
        x, y = cand[int(np.argmax(sc))]            # affordance: only legal skills are candidates
        s = apply(s, x, y)
        hist.append(f"move {x} {y}")
    return s == canon(g), True


def run_monologue(llm, s, g, budget, rng):
    fb, parsed, steps = "Start.", 0, 0
    for _ in range(budget + 3):
        if s == canon(g):
            break
        txt = llm.gen(task_text(s, g) + f"\nFeedback from the last step: {fb}\nGive only the next step as: move X Y",
                      max_new=20)
        m = parse_moves(txt)
        steps += 1
        if not m:
            fb = "Your answer could not be understood."
            continue
        parsed += 1
        x, y = m[0]
        if not legal(s, x, y):
            fb = f"move {x} {y} is not possible."
        elif rng.rand() < 0.2:
            fb = f"move {x} {y} failed (the block slipped); the scene did not change."
        else:
            s = apply(s, x, y)
            fb = f"move {x} {y} succeeded."
    return s == canon(g), parsed / max(steps, 1) >= 0.5


def achieve(s, x, y, budget):
    """Scripted skill executor: clear x and y (unstack onto table), then move x onto y."""
    n = 0
    for target in (x, y):
        if target == "table":
            continue
        while target not in clear_blocks(s) and n < budget:
            top = next(t[-1] for t in s if target in t)
            s = apply(s, top, "table")
            n += 1
    if legal(s, x, y) and n < budget:
        s = apply(s, x, y)
        n += 1
    return s, n


def run_hier(llm, s, g, budget, rng):
    txt = llm.gen(task_text(s, g) + "\nList the goal as sub-goals from the bottom of each tower upwards, one per line, "
                  "in the form: X on Y (Y is a block or table). No other text.", max_new=100)
    subs = [(x.upper(), y if y.lower() == "table" else y.upper())
            for x, y in re.findall(r"\b([A-E])\s+on\s+(table|[A-E])\b", txt, re.I)]
    used = 0
    for x, y in subs:
        s, n = achieve(s, x, y, budget * 2 - used)
        used += n
    return s == canon(g), bool(subs)


def run_multi(llm, s, g, budget, rng):
    parsed = steps = 0
    for _ in range(max(2, budget // 2 + 2)):
        if s == canon(g):
            break
        txt = llm.gen(task_text(s, g) + "\nTwo robot arms R1 and R2 act at the same time. They must not touch the same "
                      "block, and one must not put a block onto the block the other is moving. Give the next joint "
                      "step as: R1: move X Y; R2: move Z W (or R2: wait).", max_new=40)
        steps += 1
        r1 = parse_moves(re.split(r"R2\s*:", txt, flags=re.I)[0])
        r2 = parse_moves(re.split(r"R2\s*:", txt, flags=re.I)[1]) if re.search(r"R2\s*:", txt, re.I) else []
        if not r1 and not r2:
            continue
        parsed += 1
        acts = [m[0] for m in (r1, r2) if m]
        if len(acts) == 2:
            (a, b), (c, d) = acts
            if a == c or b == c or d == a:
                continue                                # conflict: nothing executed
        for x, y in acts:
            if legal(s, x, y):
                s = apply(s, x, y)
    return s == canon(g), parsed / max(steps, 1) >= 0.5


def run_random(s, g, budget, rng):
    for _ in range(budget):
        if s == canon(g):
            break
        ms = moves(s)
        s = apply(s, *ms[rng.randint(len(ms))])
    return s == canon(g)


METHODS = {"plan": ("LLM_Task_Planning", run_plan), "code": ("CodeAsPolicies", run_code),
           "saycan": ("SayCan", run_saycan), "monologue": ("InnerMonologue", run_monologue),
           "hier": ("Hierarchical_Task_Execution", run_hier), "multi": ("Multi_Robot_Agent_Coordination", run_multi)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--name", required=True)
    ap.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--tasks", type=int, default=40)
    ap.add_argument("--load-4bit", action="store_true")
    a = ap.parse_args()
    item, fn = METHODS[a.method]

    def body(job):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            llm = LLM(a.llm, dev, a.load_4bit)
        except Exception as e:      # noqa: BLE001
            job.extra(item=item, error=f"{type(e).__name__}: {str(e)[:300]}")
            job.finish(None, "blocked", "download_or_load")
            return
        tasks = make_tasks(a.tasks)
        rng = np.random.RandomState(P.SEED)
        succ = parsed = 0
        t0 = time.time()
        for k, (s, g, opt) in enumerate(tasks):
            ok, p = fn(llm, s, g, 2 * opt + 2, rng)
            succ += ok
            parsed += p
            if k % 10 == 0:
                print(f"{k}/{len(tasks)} success {succ} {(time.time() - t0) / 60:.1f} min", flush=True)
        rr = np.random.RandomState(P.SEED + 1)
        rand = np.mean([run_random(s, g, 2 * o + 2, rr) for s, g, o in tasks for _ in range(5)])
        sr, pr = succ / len(tasks), parsed / len(tasks)
        job.extra(item=item, llm=a.llm, tasks=len(tasks), random_success=round(float(rand), 4), parse_rate=round(pr, 4),
                  mean_optimal_len=round(float(np.mean([o for _, _, o in tasks])), 2),
                  min_per_task=round((time.time() - t0) / 60 / len(tasks), 3), four_bit=a.load_4bit,
                  transcripts=llm.log, prompt="v2: one worked example + scene notation note")
        job.res["criteria"]["metric_min"] = round(float(rand) + 0.05, 4)
        if pr < 0.8:
            job.finish(sr, "fail", f"parse_rate {pr:.2f} < 0.8")
            return
        job.finish(sr)

    P.run_guarded(lambda: P.Job(a.name, "AGENT", "S-run", "task_success", baseline=None, criteria={}), body)


if __name__ == "__main__":
    main()
