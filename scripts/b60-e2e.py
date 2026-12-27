#!/usr/bin/env python3
"""e2e only: the Arc Pro B60 test run, not for upstream.

sudo python3 scripts/b60-e2e.py build     # production keeps running
sudo python3 scripts/b60-e2e.py ops default glimmer headroom models draft

Every step except build stops HomeBrain's llama-server and starts it again at the end. Results: b60-results/<time>/
"""

import argparse, base64, glob, json, os, re, shlex, signal, subprocess, sys, threading, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN  = os.environ.get("B60_BIN", ROOT + "/build/bin")
HB   = os.environ.get("B60_HOMEBRAIN", "/opt/homebrain")
LOCK = os.environ.get("B60_LOCK", "/home/admin/using_test_target")
VRAM = os.environ.get("B60_VRAM", "/sys/kernel/debug/dri/*/**/vram*_mm")
PORT = int(os.environ.get("B60_PORT", "8099"))
URL  = f"http://127.0.0.1:{PORT}"

GLIMMER = "Muse-Glimmer-1.5-30B-UD-Q5_K_M"
DEPTHS  = [int(d) for d in os.environ.get("B60_DEPTHS", "2048,8192,32768,131072,190000").split(",")]
CODES   = ["48213", "90577", "31846"]

ROWS_OFF = {"GGML_SYCL_FA_DPAS_F16_ROWS": "0"}
PIPE_OFF = {"GGML_SYCL_FA_DPAS_PIPE": "0"}


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def say(text=""):
    print(text, flush=True)
    with open(OUT + "/summary.md", "a") as f:
        f.write(text + "\n")


def table(head, rows):
    say()
    say("| " + " | ".join(head) + " |")
    say("|" + "---|" * len(head))
    for r in rows:
        say("| " + " | ".join(f"{c:.2f}" if isinstance(c, float) else str(c) for c in r) + " |")
    say()


# --- the box

def vram(path):
    """(total, free) in MiB, free: not clear_free:"""
    with open(path) as f:
        m = re.search(r"total:\s*(\d+)\s*MiB,\s*free:\s*(\d+)\s*MiB", f.read())
    return (int(m[1]), int(m[2])) if m else (0, 0)


def free_mib():
    return vram(VRAM_FILE)[1]


class Production:
    """paths and flags of the installed llama-server"""

    def __init__(self):
        with open(HB + "/config/platform_models.json") as f:
            self.models = {m["id"]: m for m in json.load(f)["models"]}
        spec = sh("systemctl", "show", "-p", "ExecStart", "--value", "llama-server")
        path = re.search(r"path=([^ ;]+)", spec)
        model = re.search(r"--model (\S+)", spec)
        if not path or not model:
            sys.exit("llama-server's unit was not found, is this the B60 box?")
        self.dir    = os.path.dirname(path[1])
        self.models_dir = os.path.dirname(model[1])
        self.env_sh = self.dir + "/sycl-env.sh"

    def args(self, model_id):
        m = self.models[model_id]
        p = m.get("profiles", {}).get("x86_64-sycl-xe", {})
        get = lambda k: p.get(k, m.get(k))
        path = lambda k: f"{self.models_dir}/{get(k)}"
        a = ["--model", path("filename"), "--ctx-size", str(get("context_window"))] + shlex.split(get("extra_flags"))
        if get("mmproj_filename"):
            a += ["--mmproj", path("mmproj_filename")]
        if get("ple_filename"):
            a += ["--ple", path("ple_filename")]
        return a


def with_flags(args, **new):
    """replace the value of --flag-name (or -x) options, or add them; None drops the option"""
    a = list(args)
    for k, v in new.items():
        k = "-" + k if len(k) <= 2 else "--" + k.replace("_", "-")
        if k in a:
            i = a.index(k)
            del a[i:i + 2]
        if v is not None:
            a += [k, str(v)]
    return a


# --- one llama-server

class Server:
    def __init__(self, name, binary, args, env=None):
        self.name, self.min_free, self.proc = name, None, None
        self.log = f"{OUT}/{name}.log"
        self.cmd = [PROD.env_sh, binary] + args + ["--host", "127.0.0.1", "--port", str(PORT), "--cache-ram", "0"]
        self.env = dict(os.environ, **(env or {}))
        if binary.startswith(PROD.dir):
            self.env["LD_LIBRARY_PATH"] = PROD.dir

    def __enter__(self):
        with open(self.log, "w") as f:
            f.write(shlex.join(self.cmd) + "\n")
            f.flush()
            self.proc = subprocess.Popen(self.cmd, stdout=f, stderr=f, env=self.env, start_new_session=True)
        try:
            for _ in range(600):
                if self.proc.poll() is not None:
                    raise RuntimeError(f"{self.name}: llama-server exited, see {self.log}")
                try:
                    if get("/health").get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f"{self.name}: llama-server did not come up, see {self.log}")
        except BaseException:
            self.stop()
            raise
        self.loaded = self.min_free = free_mib()
        self.sampling = True
        threading.Thread(target=self.sample, daemon=True).start()
        return self

    def sample(self):
        while self.sampling:
            self.min_free = min(self.min_free, free_mib())
            time.sleep(0.2)

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()

    def __exit__(self, *_):
        self.sampling = False
        self.stop()


def get(path):
    with urllib.request.urlopen(URL + path, timeout=5) as r:
        return json.load(r)


def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{path}: {e.code} {e.read().decode()[:300]}")


def tokens(text, special=False):
    return post("/tokenize", {"content": text, "add_special": special})["tokens"]


def corpus(n):
    """at least n tokens of real text: this repository's documentation and sources"""
    files = sorted(glob.glob(ROOT + "/docs/**/*.md", recursive=True)) + sorted(glob.glob(ROOT + "/src/*.cpp"))
    text = ""
    for path in files:
        with open(path, encoding="utf-8", errors="replace") as f:
            text += f.read()
        if len(text) > 6 * n + 10000:
            break
    t = tokens(text)
    while len(t) < n:
        t += t
    return t


def complete(prompt, n=96, **kw):
    r = post("/completion", dict({"prompt": prompt, "n_predict": n, "temperature": 0, "ignore_eos": True,
                                  "cache_prompt": True, "return_tokens": True}, **kw))
    return r, r["timings"]


def image_probe():
    """the front page of 1969-07-21, returns seconds and whether the headline was read"""
    with open(ROOT + "/tools/mtmd/test-1.jpeg", "rb") as f:
        data = base64.b64encode(f.read()).decode()
    t = time.time()
    try:
        r = post("/v1/chat/completions", {"temperature": 0, "max_tokens": 1024, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "What is the main headline of this newspaper page?"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}]}]})
    except RuntimeError as e:
        return f"FAILED: {e}"
    m = r["choices"][0]["message"]
    text = (m.get("content") or "") + (m.get("reasoning_content") or "")
    return f"{time.time() - t:.1f} s, " + ("ok" if "moon" in text.lower() else "WRONG")


def binaries():
    return [("production", PROD.dir + "/llama-server"), ("e2e", BIN + "/llama-server")]


# --- steps

def step_build():
    with open(HB + "/config/versions.json") as f:
        spec = json.load(f)["llama_cpp"]["source_build"]["x86_64-sycl"]
    subprocess.run(["bash", "-c", f"set +u; source {shlex.quote(spec['oneapi']['setvars'])} > /dev/null; set -e; "
                    f"cmake -S {shlex.quote(ROOT)} -B {shlex.quote(ROOT)}/build {spec['cmake_flags']}; cmake --build {shlex.quote(ROOT)}/build "
                    f"--target llama-server llama-batched-bench test-backend-ops -j6"], check=True)


def run_tool(name, cmd, env=None):
    path = f"{OUT}/{name}.log"
    with open(path, "w") as f:
        rc = subprocess.run([PROD.env_sh] + cmd, stdout=f, stderr=f, env=dict(os.environ, **(env or {}))).returncode
    with open(path, errors="replace") as f:
        return rc, re.sub(r"\x1b\[[0-9;]*m", "", f.read())


def step_ops():
    say("## ops: results against the CPU backend")
    rows = []
    for op, pattern, env in [
        ("FLASH_ATTN_EXT", None, {}),
        ("FLASH_ATTN_EXT", "hs=128,.*n_cells=.*nb=1,", {"GGML_SYCL_FA_DPAS_F16_MIN_KEYS": "0"}),
        ("FLASH_ATTN_EXT", "hs=128,.*n_cells=.*type_KV=q8_0", PIPE_OFF),
        ("MUL_MAT,MUL_MAT_ID", None, {}),
        ("ggml_internal_top_k_rows,TOPK_QSA,TOPK_MOE,MOE_REDUCE,MOE_DOWN_SUM,DEPTH_MIX,OUT_PROD_EPILOGUE,UNARY_SCALE_FUSION,SOFTCAP,.*TANH.*", None, {}),
    ]:
        cmd = [BIN + "/test-backend-ops", "test", "-b", "SYCL0", "-o", op] + (["-p", pattern] if pattern else [])
        t = time.time()
        rc, out = run_tool(f"ops-{len(rows)}", cmd, env)
        n = re.search(r"(\d+/\d+) tests passed", out)
        rows.append([op.replace(",", " "), pattern or "all", " ".join(f"{k}={v}" for k, v in env.items()), n[1] if n else "no result", rc, int(time.time() - t)])
    table(["op", "filter", "env", "passed", "exit code", "s"], rows)


def step_default():
    say("## default: unified cache, as llama-server without --parallel (4 slots)")

    # the kernels alone, one flash attention of Glimmer's shape
    res = {}
    arms = [("tile / no PIPE", dict(ROWS_OFF, **PIPE_OFF)), ("DPAS", {"GGML_SYCL_FA_DPAS_F16_MIN_KEYS": "0"})]
    for name, env in arms + [(a + " again", e) for a, e in arms]:
        _, out = run_tool("default-op-" + re.sub(r"\W+", "-", name), [BIN + "/test-backend-ops", "perf", "-b", "SYCL0", "-o", "FLASH_ATTN_EXT",
                                                                     "-p", "hs=128,nh=2,gqa=16,n_cells"], env)
        for m in re.finditer(r"kv=(\d+),nb=1,n_slices=(\d+),type_KV=(\w+).*?([\d.]+) us/run", out):
            res.setdefault((m[3], int(m[2]), int(m[1])), {}).setdefault(name.replace(" again", ""), []).append(float(m[4]))
    rows = []
    for key, r in sorted(res.items()):
        old, new = (min(r.get(a, [0])) for a, _ in arms)
        rows.append([*key, old, new, f"{old / new:.2f}x" if new else "-"])
    say("One op, us, best of 2. f16: tile kernel -> new DPAS decode. q8_0: DPAS before #34832 -> with it.")
    table(["K/V", "active slots", "cached tokens", "before", "after", "speedup"], rows)

    # the model, shared prompt, 1 and 4 active slots
    model = PROD.args(GLIMMER)[1]
    rows = []
    for kv, name, env in [("f16", "dense mask (before #33487)", {"LLAMA_KV_ROWS_DISABLE": "1"}), ("f16", "rows, tile kernel (master)", ROWS_OFF),
                          ("f16", "rows, DPAS", {}), ("q8_0", "rows, no PIPE (before #34832)", PIPE_OFF), ("q8_0", "rows, PIPE (master)", {})]:
        _, out = run_tool(f"default-model-{len(rows)}", [BIN + "/llama-batched-bench", "-m", model, "-ngl", "99", "--fit", "off", "-fa", "on", "-c", "36864",
                                                        "-b", "2048", "-ub", "512", "-kvu", "-pps", "-npp", "8192,32768", "-ntg", "64", "-npl", "1,4",
                                                        "-ctk", kv, "-ctv", kv, "--output-format", "jsonl"], env)
        r = {(j["pp"], j["pl"]): j["speed_tg"] for j in (json.loads(l) for l in out.splitlines() if l.startswith('{"n_kv_max'))}
        rows.append([kv, name] + [r.get(k, "-") for k in [(8192, 1), (8192, 4), (32768, 1), (32768, 4)]])
    say("Glimmer decode, t/s over all slots:")
    table(["K/V", "path", "8K, 1 slot", "8K, 4 slots", "32K, 1 slot", "32K, 4 slots"], rows)

    # the real server
    rows = []
    args = with_flags(PROD.args(GLIMMER), parallel=None, ctx_size=131072)
    for name, env in [("tile (master)", ROWS_OFF), ("DPAS", {})]:
        with Server(f"default-server-{len(rows)}", BIN + "/llama-server", args, env) as s:
            n_slots = len(get("/slots"))
            text = corpus(4 * 20000)
            prompts = [text[i * 20000:][:16384] for i in range(4)]
            for i, p in enumerate(prompts):
                complete(p, 1, id_slot=i)
            one = complete(prompts[0], 96, id_slot=0)[1]["predicted_per_second"]
            four = [0.0] * 4

            def work(i):
                four[i] = complete(prompts[i], 96, id_slot=i)[1]["predicted_per_second"]
            threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
            [t.start() for t in threads]
            [t.join() for t in threads]
            rows.append([name, n_slots, one, sum(four), s.loaded, s.min_free])
    say("llama-server with production's flags but no --parallel, ctx 131072, a 16K chat in each slot:")
    table(["kernel", "slots", "1 request t/s", "4 requests t/s, sum", "free MiB loaded", "free MiB lowest"], rows)


def step_glimmer():
    say(f"## glimmer: production flags, {GLIMMER}")
    speed, info = {}, []
    for name, binary in binaries():
        with Server("glimmer-" + name, binary, PROD.args(GLIMMER)) as s:
            pre, post_ = post("/apply-template", {"messages": [{"role": "user", "content": "@@@"}]})["prompt"].split("@@@")
            text = corpus(max(DEPTHS))
            for at, code in zip((0.08, 0.5, 0.92), CODES):
                i = int(at * min(max(DEPTHS), len(text)))
                text[i:i] = tokens(f"\n\nNote: one of the three vault codes is {code}.\n\n")
            hist, used = tokens(pre, True), 0
            for d in DEPTHS:
                n = d - len(hist)
                hist, used = hist + text[used:used + n], used + n
                r, t = complete(hist)
                hist += r["tokens"]
                r2, t2 = complete(hist + text[used:used + 1])
                hist, used = hist + text[used:used + 1] + r2["tokens"], used + 1
                speed[(name, d)] = (t["prompt_n"], t["prompt_per_second"], t["predicted_per_second"], t2["predicted_per_second"])
            r, _ = complete(hist + tokens("\n\nList the three vault codes from the notes above." + post_), 600, ignore_eos=False)
            found = sum(c in r["content"] for c in CODES)
            image = image_probe()
            info.append([name, f"{found}/3", image, s.loaded, s.min_free])
    rows = []
    for d in DEPTHS:
        a, b = speed[("production", d)], speed[("e2e", d)]
        rows.append([d, b[0], a[1], b[1], f"{100 * (b[1] / a[1] - 1):+.1f}%", f"{a[2]:.2f} / {a[3]:.2f}", f"{b[2]:.2f} / {b[3]:.2f}",
                     f"{100 * ((b[2] + b[3]) / (a[2] + a[3]) - 1):+.1f}%"])
    table(["cached tokens", "tokens read", "prefill production", "prefill e2e", "", "decode production, 2 runs", "decode e2e, 2 runs", ""], rows)
    table(["build", "codes found", "image", "free MiB loaded", "free MiB lowest"], info)


def step_headroom():
    say(f"## headroom: {GLIMMER}, production flags except as named, whisper {sh('systemctl', 'is-active', 'whisper-server')}")
    rows = []
    base = PROD.args(GLIMMER)
    for kv, ub, env in [("f16", 512, {}), ("f16", 256, {}), ("f16", 1024, {}), ("q8_0", 512, {}), ("q8_0", 1024, {}), ("q8_0", 2048, {}),
                        ("f16", 512, {"GGML_SYCL_DENSE_ESIMD_MAX_COLS": "0"}), ("f16", 512, {"GGML_SYCL_DENSE_ESIMD_MAX_COLS": "512"})]:
        name = f"headroom-{kv}-ub{ub}" + "".join(f"-cols{v}" for v in env.values())
        try:
            with Server(name, BIN + "/llama-server", with_flags(base, ub=ub, cache_type_k=kv, cache_type_v=kv), env) as s:
                text = corpus(40000)
                complete(text[:256], 8)
                short = max(complete(text[i:i + 2048], 1, cache_prompt=False)[1]["prompt_per_second"] for i in (3000, 6000))
                _, t = complete(text[:30000], 96)
                image = image_probe()
                rows.append([kv, ub, " ".join(f"{k[10:]}={v}" for k, v in env.items()), short, t["prompt_per_second"], t["predicted_per_second"],
                             image, s.loaded, s.min_free])
        except RuntimeError as e:
            rows.append([kv, ub, "", str(e)] + ["-"] * 5)
    table(["K/V", "-ub", "env", "prefill 2K", "prefill 30K", "decode at 30K", "image", "free MiB loaded", "free MiB lowest"], rows)


def step_models():
    say("## models: production build against e2e, catalog flags")
    rows = []
    for model in ("Qwen4-35B-A3B-UD-Q4_K_M", "Inkling-2-Mini-UD-Q4_K_XL"):
        args = PROD.args(model)
        if not os.path.exists(args[1]):
            say(f"{model}: not on this box, skipped")
            continue
        for name, binary in binaries():
            try:
                with Server(f"models-{model}-{name}", binary, args) as s:
                    text = corpus(40000)
                    complete(text[:256], 32)
                    short = max(complete(text[i:i + 256], 128)[1]["predicted_per_second"] for i in (1000, 2000))
                    _, a = complete(text[5000:11000], 1, cache_prompt=False)
                    _, b = complete(text[11000:31000], 128, cache_prompt=False)
                    image = image_probe()
                    rows.append([model.split("-UD")[0], name, short, a["prompt_per_second"], b["prompt_per_second"], b["predicted_per_second"],
                                 image, s.min_free])
            except RuntimeError as e:
                rows.append([model.split("-UD")[0], name, str(e)] + ["-"] * 5)
    table(["model", "build", "decode short", "prefill 6K", "prefill 20K", "decode at 20K", "image", "free MiB lowest"], rows)


def step_draft():
    """a DFlash drafter next to Glimmer 1.5 UD-Q4_K_XL, B60_DRAFT=<drafter.gguf>"""
    draft, model = os.environ.get("B60_DRAFT", ""), "Muse-Glimmer-1.5-30B-UD-Q4_K_XL"
    args = PROD.args(model)
    if not os.path.exists(draft) or not os.path.exists(args[1]):
        say(f"draft: skipped, needs B60_DRAFT=<drafter.gguf> and {model} on this box")
        return
    say("## draft: Glimmer 1.5 Q4 with the DFlash drafter, production sampling")
    prompts = ["Explain how a home network with a router, a switch and two access points works.",
               "Write a Python function that merges two sorted lists, with a short docstring.",
               "Erstelle eine Einkaufsliste mit Mengen fuer ein Abendessen mit sechs Personen."]
    rows = []
    for name, extra in [("no drafter", []), ("DFlash", ["-md", draft, "--spec-type", "draft-dflash"])]:
        try:
            with Server("draft-" + name.replace(" ", "-"), BIN + "/llama-server", with_flags(args, ub=512) + extra) as s:
                t = [post("/v1/chat/completions", {"seed": 1, "max_tokens": 384, "messages": [{"role": "user", "content": p}]})["timings"] for p in prompts]
                acc = sum(x.get("draft_n_accepted", 0) for x in t) / max(1, sum(x.get("draft_n", 0) for x in t))
                rows.append([name] + [x["predicted_per_second"] for x in t] + [f"{100 * acc:.0f}%", s.loaded, s.min_free])
        except RuntimeError as e:
            rows.append([name, str(e)] + ["-"] * 5)
    table(["", "network", "code", "German", "drafts accepted", "free MiB loaded", "free MiB lowest"], rows)


STEPS = ["ops", "default", "glimmer", "headroom", "models", "draft"]


def main():
    global OUT, PROD, VRAM_FILE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=["build"] + STEPS)
    steps = ap.parse_args().steps
    if "build" in steps:
        step_build()
        steps.remove("build")
    if not steps:
        return
    if os.geteuid() != 0:
        sys.exit("run with sudo: it reads the free VRAM from debugfs and stops llama-server")

    PROD = Production()
    OUT = f"{ROOT}/b60-results/{time.strftime('%m%d-%H%M%S')}"
    if os.path.exists(LOCK):
        sys.exit(f"{LOCK} exists, the box is in use: {open(LOCK).read().strip()}")
    if sh("pgrep", "-f", r"scripts/(deploy|provision|nuclear_reset|restore|update)\.sh"):
        sys.exit("a HomeBrain update or deploy is running")
    if sh("systemctl", "is-active", "llama-server") != "active":
        sys.exit("llama-server is not running: a picture job may own the GPU")
    files = glob.glob(VRAM, recursive=True)
    VRAM_FILE = max(files, key=vram) if files else None
    if not files or not vram(VRAM_FILE)[0]:
        sys.exit(f"free VRAM not found under {VRAM}, set B60_VRAM")
    os.makedirs(OUT)
    with open(LOCK, "w") as f:
        f.write("holder: b60-e2e.py (GPU benchmarks, llama-server stopped)\n")
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: sys.exit(1))
    try:
        subprocess.run(["systemctl", "stop", "llama-server"], check=True)
        time.sleep(3)
        with open(HB + "/.installed_versions.json") as f:
            prod_tag = json.load(f).get("llama_cpp", {}).get("tag", "?")
        say(f"# B60 {time.strftime('%Y-%m-%d %H:%M')}, e2e {sh('git', '-c', 'safe.directory=*', '-C', ROOT, 'rev-parse', '--short', 'HEAD')}, "
            f"production {prod_tag}, free {free_mib()} MiB with llama-server stopped")
        for s in steps:
            t = time.time()
            try:
                globals()["step_" + s]()
            except Exception as e:
                say(f"**{s} failed: {type(e).__name__}: {e}**")
            say(f"({s}: {(time.time() - t) / 60:.1f} min)\n")
    finally:
        subprocess.run(["systemctl", "start", "llama-server"])
        os.remove(LOCK)
        print(f"\nllama-server is {sh('systemctl', 'is-active', 'llama-server')} again. Results: {OUT}/summary.md")


if __name__ == "__main__":
    main()
