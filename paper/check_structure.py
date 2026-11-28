"""Lightweight LaTeX structure and figure integrity check without a TeX installation."""

import pathlib
import re
import sys


def main():
    main = pathlib.Path("main.tex")
    text = main.read_text(encoding="utf-8")
    tex = [main] + sorted(pathlib.Path("sections").glob("*.tex"))

    missing_inputs = []
    for name in re.findall(r"\\input\{([^}]+)\}", text):
        exists = pathlib.Path(name + ".tex").exists()
        print("input", name, exists)
        if not exists:
            missing_inputs.append(name)

    joined = "\n".join(p.read_text(encoding="utf-8") for p in tex)
    pattern = r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}"
    referenced_figs = []
    missing_figs = []
    for name in re.findall(pattern, joined):
        exists = pathlib.Path(name).exists()
        print("figure", name, exists)
        referenced_figs.append(pathlib.Path(name).name)
        if not exists:
            missing_figs.append(name)

    fig_dir_files = sorted(p.name for p in pathlib.Path("figures").glob("*.png"))
    unreferenced = sorted(set(fig_dir_files) - set(referenced_figs))
    print("unreferenced figures", unreferenced)

    labels = set(re.findall(r"\\label\{([^}]+)\}", joined))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", joined))
    missing_refs = sorted(refs - labels)
    print("missing cross-refs", missing_refs)

    keys = set(re.findall(r"@\w+\{([^,]+),",
                          pathlib.Path("references.bib").read_text(encoding="utf-8")))
    cites = set()
    for path in tex:
        for group in re.findall(r"\\cite\{([^}]+)\}",
                                path.read_text(encoding="utf-8")):
            cites.update(x.strip() for x in group.split(","))
    missing_cites = sorted(cites - keys)
    print("missing citation keys", missing_cites)
    print("unused citation keys", sorted(keys - cites))

    brace_errors = []
    version_jargon = []
    jargon_re = re.compile(r"\bV[1-5]\b|V1/|Imp-\d+")
    for path in tex:
        content = path.read_text(encoding="utf-8")
        if content.count("{") != content.count("}"):
            print("brace mismatch", path, content.count("{"), content.count("}"))
            brace_errors.append(str(path))
        # Strip image paths so filenames alone don't trigger version-tag warnings
        prose = re.sub(r"\\includegraphics(?:\[[^]]*\])?\{[^}]+\}", "", content)
        for idx, line in enumerate(prose.splitlines(), 1):
            if jargon_re.search(line):
                version_jargon.append(f"{path}:{idx}: {line.strip()}")
    print("version jargon hits", version_jargon)

    if missing_inputs or missing_figs or missing_refs or missing_cites or brace_errors or version_jargon:
        sys.exit(1)


if __name__ == "__main__":
    main()
