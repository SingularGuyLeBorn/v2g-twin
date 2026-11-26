"""Lightweight LaTeX structure check without a TeX installation."""

import pathlib
import re


def main():
    main = pathlib.Path("main.tex")
    text = main.read_text(encoding="utf-8")
    tex = [main] + sorted(pathlib.Path("sections").glob("*.tex"))

    for name in re.findall(r"\\input\{([^}]+)\}", text):
        print("input", name, pathlib.Path(name + ".tex").exists())

    joined = "\n".join(p.read_text(encoding="utf-8") for p in tex)
    pattern = r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}"
    for name in re.findall(pattern, joined):
        print("figure", name, pathlib.Path(name).exists())

    keys = set(re.findall(r"@\w+\{([^,]+),",
                          pathlib.Path("references.bib").read_text(encoding="utf-8")))
    cites = set()
    for path in tex:
        for group in re.findall(r"\\cite\{([^}]+)\}",
                                path.read_text(encoding="utf-8")):
            cites.update(x.strip() for x in group.split(","))
    print("missing citation keys", sorted(cites - keys))
    print("unused citation keys", sorted(keys - cites))

    for path in tex:
        content = path.read_text(encoding="utf-8")
        if content.count("{") != content.count("}"):
            print("brace mismatch", path, content.count("{"), content.count("}"))


if __name__ == "__main__":
    main()
