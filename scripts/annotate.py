"""按 AST 定位缺 docstring 的函数/类，在函数体首行插入中文 docstring。

用法：在 DOCSTRINGS 中登记 {文件: {函数名或 类名.方法名: docstring}}，运行后写回。
只插入、不改动任何已有代码行。
"""

import ast
import pathlib
import sys


def insert_docstrings(path: pathlib.Path, mapping: dict) -> int:
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines(keepends=True)
    tree = ast.parse(src)

    inserts = []  # (lineno_to_insert_before, indent, text)

    def visit(node, prefix=""):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qual = prefix + child.name
                if qual in mapping and not ast.get_docstring(child):
                    first_body = child.body[0]
                    indent = " " * first_body.col_offset
                    doc = mapping[qual]
                    if "\n" in doc:
                        body = ('\n' + indent).join(['"""' + doc.split("\n")[0]] + doc.split("\n")[1:])
                        text = indent + body + '\n' + indent + '"""\n'
                    else:
                        text = indent + '"""' + doc + '"""\n'
                    inserts.append((first_body.lineno, text))
                visit(child, qual + ".")

    visit(tree)
    for lineno, text in sorted(inserts, reverse=True):
        lines.insert(lineno - 1, text)
    if inserts:
        path.write_text("".join(lines), encoding="utf-8")
    return len(inserts)


def main(mapping):
    total = 0
    for f, m in mapping.items():
        n = insert_docstrings(pathlib.Path(f), m)
        print(f, "->", n, "docstrings")
        total += n
    print("total", total)


if __name__ == "__main__":
    sys.exit("作为模块导入使用：from annotate import main")
