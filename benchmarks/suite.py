"""Public regression prompts and small, bounded graders. Model code is never run."""
import argparse
import ast
import csv
import hashlib
import io
import json
import operator
from pathlib import Path
import re
from urllib.parse import urlsplit
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
FIXTURES = json.loads((HERE / "workloads.json").read_text(encoding="utf-8"))
DATASETS = json.loads((HERE / "datasets.json").read_text(encoding="utf-8"))
# TMMLU+ row numbers start at 1 after the CSV header. Other IDs come from the datasets.
PUBLIC = {
    "logic": ("logic_reasoning.csv", 49, 24120),
    "predict": ("cruxeval.jsonl", "sample_466", 24160),
    "format": ("ifeval.jsonl", 1897, 24180),
    "cs": ("computer_science.csv", 118, 24100),
    "statistics": ("statistics_and_machine_learning.csv", 91, 24140),
    "unix": ("computer_science.csv", 77, 22150),
}
NAMES = tuple(FIXTURES) + tuple(PUBLIC)
TARGETS = {"tool": {"name": "get_detail", "arguments": {"id": "W26", "revision": 9}},
           "ledger": {"A17": 31, "C03": 10, "F84": 0, "total": 41}}
MAX_FILE = 1_400_000


def checked(name, data):
    if hashlib.sha256(data).hexdigest() != DATASETS[name]["sha256"]:
        raise ValueError("Unexpected dataset bytes: " + name)
    return data


def fetch(destination):
    """Download only the five pinned public files, into a new directory, on request."""
    if destination.exists() or destination.is_symlink():
        raise ValueError("Choose a new --fetch directory")
    blobs = {}
    for filename, info in DATASETS.items():
        url = urlsplit(info["url"])
        if (url.scheme != "https" or url.netloc not in ("huggingface.co", "raw.githubusercontent.com")
                or not re.fullmatch(r"[a-z_]+\.(?:csv|jsonl)", filename)):
            raise ValueError("Unexpected source")
        with urlopen(info["url"], timeout=45) as f:
            blobs[filename] = checked(filename, f.read(MAX_FILE + 1))
    destination.mkdir(mode=0o700)
    for name, data in blobs.items():
        with (destination / name).open("xb") as f:
            f.write(data)
        print("Verified", name, len(data), "bytes")


def workload(name, directory=None):
    if name in FIXTURES:
        return dict(FIXTURES[name])
    if name not in PUBLIC or directory is None:
        raise ValueError("Provide --data with the pinned datasets for this task")
    filename, ref, seed = PUBLIC[name]
    with (directory / filename).open("rb") as f:
        text = checked(filename, f.read(MAX_FILE + 1)).decode("utf-8-sig")
    if filename.endswith(".csv"):
        row = list(csv.DictReader(io.StringIO(text)))[ref - 1]
        prompt = (row["question"] + "\n" + "\n".join(k + ". " + row[k] for k in "ABCD")
                  + "\n請用繁體中文說明解題依據，並在最後一行依照「答案：X」的格式寫出一個選項字母。")
        return dict(prompt=prompt, seed=seed, target=row["answer"])
    rows = [json.loads(line) for line in text.splitlines()]
    key = "id" if name == "predict" else "key"
    row, = (r for r in rows if r[key] == ref)
    if name == "format":
        return dict(prompt=row["prompt"], seed=seed)
    prompt = ("Read the following Python 3 code and predict the return value of the call below.\n\n"
              + row["code"] + "\n\nCall: f(" + row["input"] + ")\n"
              + "Give only the returned value as a Python literal, including quotes around a string.")
    return dict(prompt=prompt, seed=seed, target=ast.literal_eval(row["output"]))


def unique(items):
    value = dict(items)
    if len(value) != len(items):
        raise ValueError("duplicate JSON key")
    return value


def same_json(text, target):
    obj = json.loads(text, object_pairs_hook=unique)
    if not isinstance(obj, dict) or ("total" in target and list(target) != list(obj)):
        return False
    return json.dumps(obj, sort_keys=True, allow_nan=False) == json.dumps(target, sort_keys=True)


OPS = {ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Lt: operator.lt,
       ast.LtE: operator.le, ast.Eq: operator.eq, ast.NotEq: operator.ne}


def interpret(x, env, edit=False):
    if type(x) is ast.Name:
        return env[x.id]
    if type(x) is ast.Constant:
        if edit and type(x.value) in (int, bool, str):
            return x.value
        if type(x.value) is int and x.value >= 0:
            return x.value
    if type(x) is ast.Compare:
        values = [interpret(y, env, edit) for y in [x.left, *x.comparators]]
        return all(OPS[type(op)](values[i], values[i + 1]) for i, op in enumerate(x.ops))
    if type(x) is ast.UnaryOp and type(x.op) is ast.Not:
        return not interpret(x.operand, env, edit)
    if type(x) is ast.BoolOp:
        parts = [interpret(y, env, edit) for y in x.values]
        if edit and not all(type(y) is bool for y in parts):
            raise ValueError("non-boolean edit")
        for part in parts[:-1]:
            if bool(part) == isinstance(x.op, ast.Or):
                return part
        return parts[-1]
    if edit and type(x) is ast.IfExp:
        return interpret(x.body if interpret(x.test, env, True) else x.orelse, env, True)
    if edit and type(x) is ast.Call and ast.unparse(x) == "expired(now, deadline)":
        return env["expired"]
    raise ValueError("outside expression grammar")


def boundary(t):
    if len(t) > 256 or len(t.splitlines()) != 1 or not t.startswith("return ") or "#" in t:
        return False
    node = ast.parse(t[7:].strip(), mode="eval").body
    if len(list(ast.walk(node))) > 50:
        return False
    for limit in (1, 7, 12, 30):
        for n in range(-3, 33):
            for paused in (False, True):
                if interpret(node, dict(n=n, paused=paused, LIMIT=limit)) is not (not paused and 0 <= n < limit):
                    return False
    return True


def edit_files(t):
    entries = json.loads(t, object_pairs_hook=unique)
    if type(entries) is not dict or set(entries) != {"policy.py", "jobs.py", "display.py"}:
        return False
    bodies = []
    for key, name in (("policy.py", "expired"), ("jobs.py", "accept"), ("display.py", "label")):
        line = entries[key]
        if type(line) is not str or len(line) > 300 or len(line.splitlines()) != 1:
            return False
        fn, = ast.parse(line).body
        if (type(fn) is not ast.FunctionDef or fn.name != name or fn.decorator_list or fn.returns
                or ast.unparse(fn.args) != "now, deadline" or getattr(fn, "type_params", None)):
            return False
        ret, = fn.body
        if type(ret) is not ast.Return:
            return False
        if name != "expired" and not any(type(x) is ast.Call and ast.unparse(x) == "expired(now, deadline)"
                                         for x in ast.walk(ret)):
            return False
        bodies.append(ret.value)
    for now in (0, 1, 2, 59, 60, 3600):
        for deadline in (0, 1, 2, 59, 60, 3600):
            env = dict(now=now, deadline=deadline)
            env["expired"] = interpret(bodies[0], env, True)
            if (env["expired"] is not (now >= deadline)
                    or interpret(bodies[1], env, True) is not (now < deadline)
                    or interpret(bodies[2], env, True) != ("ready" if now < deadline else "expired")):
                return False
    return True


def grade(name, task, text):
    """Return a rule result only. Open answers require separate human review."""
    t = text.strip()
    if not t or len(t) > 60_000:
        return "unscored"
    try:
        if name in TARGETS:
            ok = same_json(t, TARGETS[name])
        elif name == "boundary":
            ok = boundary(t)
        elif name == "edit":
            ok = edit_files(t)
        elif name == "format":
            ok = "," not in t and len(re.findall(r"(?<![\\*])\*(?![\s*])([^*\n]*?\S)\*(?!\*)", t)) >= 10
        elif name == "predict":
            node = ast.parse(t, mode="eval").body if len(t) < 512 else None
            ok = type(node) is ast.Constant and node.value == task["target"]
        elif name in PUBLIC:
            lines = t.splitlines()
            ok = len(lines) >= 2 and lines[-1] == "答案：" + task["target"]
        elif name in ("memo", "phone-demo"):
            return "review"
        else:
            raise ValueError("unknown task")
        return "pass" if ok else "fail"
    except (ValueError, SyntaxError, TypeError, KeyError, RecursionError, OverflowError):
        return "fail"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", type=Path, help="explicitly retrieve the five public test files")
    p.add_argument("--data", type=Path, help="verify previously downloaded datasets")
    args = p.parse_args()
    if args.fetch:
        fetch(args.fetch)
    for key in NAMES:
        if key in FIXTURES or args.data or args.fetch:
            task = workload(key, args.data or args.fetch)
            print(f"{key:<12} seed={task['seed']}  prompt chars={len(task['prompt'])}")
