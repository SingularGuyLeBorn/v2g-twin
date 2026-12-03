"""架构依赖方向 AST 强制测试：core <- problem <- solvers <- runtime <- experiments。"""

import ast
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "v2g_v2"

LAYER_ORDER = ["core", "problem", "solvers", "runtime", "experiments"]


def _imports_of(py_file: Path):
    """返回文件内所有 import 的 (绝对化后的) 模块名，相对导入按包路径解析。"""
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    rel_parts = list(py_file.relative_to(SRC.parent).with_suffix("").parts)
    pkg_parts = rel_parts[:-1] if py_file.name != "__init__.py" else rel_parts[:-1]
    mods = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                mods.append(node.module or "")
            else:
                base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                mods.append(".".join(base + ([node.module] if node.module else [])))
    return mods


def _layer_of(module: str):
    parts = module.split(".")
    if parts[0] == "v2g_v2" and len(parts) > 1 and parts[1] in LAYER_ORDER:
        return LAYER_ORDER.index(parts[1])
    return None


class ArchitectureDependencyTest(unittest.TestCase):
    def test_no_upward_or_legacy_imports(self):
        violations = []
        for layer_name in LAYER_ORDER:
            layer_dir = SRC / layer_name
            if not layer_dir.is_dir():
                continue
            own = LAYER_ORDER.index(layer_name)
            for py in layer_dir.rglob("*.py"):
                for mod in _imports_of(py):
                    if mod == "v2g" or mod.startswith("v2g."):
                        violations.append(f"{py.name} 导入非架构包 {mod}")
                    tgt = _layer_of(mod)
                    if tgt is not None and tgt > own:
                        violations.append(f"{layer_name}/{py.name} 向上依赖 {mod}")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_core_has_no_internal_layer_imports(self):
        for py in (SRC / "core").rglob("*.py"):
            for mod in _imports_of(py):
                self.assertIsNone(_layer_of(mod) if not mod.startswith("v2g_v2.core") else None,
                                  f"{py.name} 依赖 {mod}")
                self.assertFalse(mod.startswith("v2g_v2.problem") or mod.startswith("v2g_v2.solvers"), py.name)

    def test_problem_never_imports_solvers(self):
        for py in (SRC / "problem").rglob("*.py"):
            for mod in _imports_of(py):
                self.assertNotIn("solvers", mod.split("."), f"{py.name} 导入 {mod}")


if __name__ == "__main__":
    unittest.main()
