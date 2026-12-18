"""Check that a rewrite dropped nothing.
Compares every numeric token, citation key, label and number-provenance comment of the old text with the new text.
Run: python3 report/scripts/style_diff_check.py OLD_DIR NEW_DIR   (each holds main.tex, agent_log.tex, graveyard.tex)
The old text is the version at the commit before the rewrite (git show <commit>:report/<file>)."""
import collections, re, sys

OLD, NEW = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/"


def body(t):
    i = t.find("\\title")
    t = t[i:] if i >= 0 else t
    return re.sub(r"width=[0-9.]+\\linewidth", "", t)


def nums(t):
    c = collections.Counter(re.findall(r"[+-]?\d[\d,{}]*(?:\.\d+)?(?:\\?%)?", body(t).replace("$-$", "-").replace("$+$", "+")))
    d = collections.Counter()
    for k, v in c.items():
        d[k.replace("{,}", ",").rstrip(",")] += v
    return d


def cites(t):
    c = collections.Counter()
    for m in re.findall(r"\\cite[tp]?\{([^}]*)\}", t):
        for k in m.split(","):
            c[k.strip()] += 1
    return c


def labels(t):
    return set(re.findall(r"\\label\{([^}]*)\}", t))


def comments(t):
    return [l.strip() for l in t.split("\n") if l.strip().startswith("% ") and re.search(r"\d", l)]


for f in ("main.tex", "agent_log.tex", "graveyard.tex"):
    o, n = open(OLD + f).read(), open(NEW + f).read()
    on, nn = nums(o), nums(n)
    fewer = {k: (v, nn.get(k, 0)) for k, v in on.items() if nn.get(k, 0) < v}
    oc, nc = cites(o), cites(n)
    print("== %s ==" % f)
    print("numeric tokens in old: %d distinct, %d occurrences; in new: %d distinct, %d occurrences" % (len(on), sum(on.values()), len(nn), sum(nn.values())))
    print("tokens that occur fewer times in new than in old (token: old, new): " + (", ".join("%s: %d, %d" % (k, a, b) for k, (a, b) in sorted(fewer.items())) or "NONE"))
    print("cite keys missing in new: " + (", ".join(sorted(k for k in oc if k not in nc)) or "NONE") + "; keys added: " + (", ".join(sorted(k for k in nc if k not in oc)) or "none"))
    print("labels removed: " + (", ".join(sorted(labels(o) - labels(n))) or "NONE") + "; labels added: " + (", ".join(sorted(labels(n) - labels(o))) or "none"))
    mc = [c for c in comments(o) if c not in n]
    print("provenance comments (lines that start with %% and hold a number) missing in new: %d of %d" % (len(mc), len(comments(o))))
    for c in mc:
        print("   " + c[:110])
    print("todo marks old: %d, new: %d" % (o.count("\\todo{"), n.count("\\todo{")))
