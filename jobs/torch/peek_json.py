"""Print the structure of JSON files: nested keys to a depth, with short values. Usage: peek_json.py DEPTH WIDTH FILE [FILE ...]"""
import json
import sys

depth, width = int(sys.argv[1]), int(sys.argv[2])


def short(v):
    if isinstance(v, float):
        return "%.3g" % v
    if isinstance(v, list):
        if v and all(isinstance(x, (int, float)) for x in v):
            return "[" + " ".join("%.3g" % x for x in v[:12]) + (" ..." if len(v) > 12 else "") + "]"
        return "list[%d] %s" % (len(v), json.dumps(v[0])[:width] if v else "")
    return json.dumps(v)[:width]


def show(x, ind, d):
    if isinstance(x, dict):
        flat = {k: v for k, v in x.items() if not isinstance(v, dict)}
        if flat:
            print(" " * ind + ("  ".join("%s=%s" % (k, short(v)) for k, v in flat.items()))[: width * 6])
        for k, v in x.items():
            if isinstance(v, dict):
                if d >= depth:
                    print(" " * ind + "%s: {%d keys: %s}" % (k, len(v), " ".join(list(v)[:10])))
                else:
                    print(" " * ind + str(k) + ":")
                    show(v, ind + 2, d + 1)
    else:
        print(" " * ind + short(x))


for f in sys.argv[3:]:
    print("=== " + f.split("/")[-1])
    try:
        show(json.load(open(f)), 2, 1)
    except Exception as e:
        print("  could not read:", e)
