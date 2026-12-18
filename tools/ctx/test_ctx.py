#!/usr/bin/env python3
"""Unit tests for tools/ctx/ctx.py.  Run: python3 tools/ctx/test_ctx.py"""

import sys

sys.dont_write_bytecode = True  # repo hygiene forbids __pycache__ in the tree

import contextlib  # noqa: E402
import io  # noqa: E402
import os  # noqa: E402
import tempfile  # noqa: E402
import textwrap  # noqa: E402
import unittest  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ctx  # noqa: E402


def defs(code, kind="function"):
    syms, _ = ctx.scan_cpp(textwrap.dedent(code))
    return [(s[1], s[2], s[3], s[4]) for s in syms if s[0] == kind]


class ScannerTests(unittest.TestCase):
    def test_masking_preserves_layout(self):
        src = 'int a = 1; // c { }\nconst char* s = "}{";\n/* {\n} */ int b;\n'
        masked = ctx.mask_source(src)
        self.assertEqual(len(masked), len(src))
        self.assertEqual(masked.count("\n"), src.count("\n"))
        self.assertNotIn("{", masked)
        self.assertNotIn("}", masked)

    def test_else_branch_masked_keeps_braces_balanced(self):
        code = """
        #if COSMOSIM_ENABLE_MPI
        void exchange(Buffers& b, MPI_Comm comm) {
        #else
        void exchange(Buffers& b) {
        #endif
          run(b);
        }
        void after() {}
        """
        names = [d[0] for d in defs(code)]
        self.assertEqual(names, ["exchange", "after"])

    def test_if_zero_takes_else(self):
        code = "#if 0\nvoid dead() {\n#else\nvoid live() {\n#endif\n}\n"
        self.assertEqual([d[0] for d in defs(code)], ["live"])

    def test_class_members_and_qualification(self):
        code = """
        namespace cosmosim::mhd {
        struct alignas(64) Face final : public Base<int> {
          double bx{0.0};
          void reset() noexcept { bx = 0; }
          Face(int a, int b) : m_a(a), m_b{b} { if (a) { } }
          ~Face() override {}
          bool operator==(const Face& o) const { return true; }
          explicit operator bool() const { return true; }
          [[nodiscard]] double get() const;
        };
        double Face::get() const { return bx; }
        }
        """
        got = {d[1]: (d[2], d[3]) for d in defs(code)}
        self.assertIn("cosmosim::mhd::Face::reset", got)
        self.assertIn("cosmosim::mhd::Face::Face", got)
        self.assertIn("cosmosim::mhd::Face::~Face", got)
        self.assertIn("cosmosim::mhd::Face::operator==", got)
        self.assertIn("cosmosim::mhd::Face::operator bool", got)
        self.assertEqual(got["cosmosim::mhd::Face::get"], (12, 12))
        structs = defs(code, "struct")
        self.assertEqual(structs[0][1], "cosmosim::mhd::Face")
        self.assertEqual((structs[0][2], structs[0][3]), (3, 11))
        decls = defs(code, "decl")
        self.assertEqual([d[0] for d in decls], ["get"])

    def test_templates_lambdas_and_initialisers(self):
        code = """
        template <typename T, typename = std::enable_if_t<(sizeof(T) > 4)>>
        auto blend(T a, T b) -> decltype(a + b) {
          auto lam = [](int x) { return x; };
          return a + b;
        }
        const auto kTable = std::array<int, 3>{1, 2, 3};
        static int helper(std::vector<int> v = {1, 2}) { return 0; }
        std::function<void(int)> makeCb(int x) { return {}; }
        int k = 1'000'000;
        void last() {}
        """
        got = [(d[0], d[2], d[3]) for d in defs(code)]
        self.assertEqual(got, [("blend", 2, 6), ("helper", 8, 8), ("makeCb", 9, 9), ("last", 11, 11)])

    def test_aliases_and_extern_c(self):
        code = 'using Fn = void (*)(int);\nextern "C" { int c_api(int x) { return x; } }\n'
        self.assertEqual([d[0] for d in defs(code, "alias")], ["Fn"])
        self.assertEqual([d[0] for d in defs(code)], ["c_api"])

    def test_defaulted_definition_is_declaration(self):
        code = "Foo::~Foo() = default;\nvoid Foo::run() {}\n"
        self.assertEqual([d[0] for d in defs(code)], ["run"])
        self.assertEqual([d[0] for d in defs(code, "decl")], ["~Foo"])


MINI_REPO = {
    "AGENTS.md": "# agents\n",
    "CMakeLists.txt": textwrap.dedent("""
        add_library(foo src/foo/grid.cpp)
        if(COSMOSIM_ENABLE_TESTS)
          add_executable(test_unit_grid tests/unit/test_grid.cpp)
          add_test(NAME unit_grid COMMAND test_unit_grid)
          cosmosim_mark_runtime_truth_test(unit_grid foo)
          if(COSMOSIM_ENABLE_MPI)
            foreach(np IN ITEMS 2 4)
              add_executable(test_grid_mpi_${np} tests/unit/test_grid.cpp)
              add_test(NAME grid_mpi_${np}_rank COMMAND mpiexec -n ${np} $<TARGET_FILE:test_grid_mpi_${np}>)
            endforeach()
          endif()
          add_executable(test_unit_other tests/unit/test_other.cpp)
          add_test(NAME unit_other COMMAND test_unit_other)  # unrelated
        endif()
    """),
    "include/cosmosim/foo/grid.hpp": textwrap.dedent("""
        #pragma once
        #include <vector>
        namespace cosmosim::foo {
        struct Grid {
          std::size_t nx = 0;
          std::vector<double> cells;
          [[nodiscard]] std::size_t cellIndex(std::size_t i) const noexcept { return i; }
          double sampleCell(std::size_t i) const;
        };
        void rebuildGrid(Grid& g, std::size_t n);
        }  // namespace cosmosim::foo
    """),
    "src/foo/grid.cpp": textwrap.dedent("""
        #include "cosmosim/foo/grid.hpp"
        namespace cosmosim::foo {
        double Grid::sampleCell(std::size_t i) const {
          // reads one past the end when i == nx
          return cells[cellIndex(i + 1)];
        }
        void rebuildGrid(Grid& g, std::size_t n) {
          g.nx = n;
          g.cells.resize(n);
        }
        double driver(Grid& g) {
          rebuildGrid(g, 8);
          return g.sampleCell(7);  // rebuildGrid( in a comment is not a call
        }
        }  // namespace cosmosim::foo
    """),
    "tests/unit/test_grid.cpp": '#include "cosmosim/foo/grid.hpp"\nint main() { cosmosim::foo::Grid g; '
                                'cosmosim::foo::rebuildGrid(g, 2); return g.sampleCell(0) > 0; }\n',
    "tests/unit/test_other.cpp": "int main() { return 0; }\n",
    "docs/repair_open_issues.md": textwrap.dedent("""
        # Repair open issues
        ## 2026-12-01 grid pass (OPEN)
        Grid::sampleCell reads past the end; rebuildGrid sizing unverified.
        ## 2026-10-01 old pass (CLOSED)
        rebuildGrid was renamed.
    """),
}


class CommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "repo"
        for rel, text in MINI_REPO.items():
            p = cls.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        os.environ["CHUI_CTX_CACHE"] = str(Path(cls.tmp.name) / "cache" / "index.json")

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("CHUI_CTX_CACHE", None)
        cls.tmp.cleanup()

    def run_ctx(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            rc = ctx.main(["--root", str(self.root), *argv])
        return rc, buf.getvalue()

    def test_sym_and_slice(self):
        rc, out = self.run_ctx("sym", "sampleCell")
        self.assertEqual(rc, 0)
        self.assertIn("src/foo/grid.cpp:4-7", out)
        self.assertIn("include/cosmosim/foo/grid.hpp:9", out)
        rc, out = self.run_ctx("slice", "Grid::sampleCell", "--quiet")
        self.assertIn("// reads one past the end", out)  # leading comment is inside the body here
        self.assertIn("return cells[cellIndex(i + 1)];", out)

    def test_slice_by_location_marks_line(self):
        rc, out = self.run_ctx("slice", "src/foo/grid.cpp:6", "--quiet")
        self.assertIn(">> 6| ", out.replace(">>6|", ">> 6|"))

    def test_callers_skip_definition_and_comments(self):
        rc, out = self.run_ctx("callers", "rebuildGrid")
        self.assertEqual(rc, 0)
        self.assertIn("cosmosim::foo::driver", out)
        self.assertIn("main", out)
        self.assertNotIn("not a call", out)
        self.assertIn("2 call site(s)", out)

    def test_tests_for_file_and_foreach_expansion(self):
        rc, out = self.run_ctx("tests-for", "src/foo/grid.cpp")
        self.assertEqual(rc, 0)
        self.assertIn("unit_grid", out)
        self.assertIn("grid_mpi_2_rank", out)
        self.assertIn("grid_mpi_4_rank", out)
        self.assertIn("requires: COSMOSIM_ENABLE_MPI", out)
        self.assertNotIn("unit_other", out)
        self.assertIn("runtime_truth", out)

    def test_notes_newest_first_and_status(self):
        rc, out = self.run_ctx("notes", "rebuildGrid")
        self.assertEqual(rc, 0)
        first = out.index("2026-12-01")
        self.assertLess(first, out.index("2026-10-01"))
        self.assertIn("[OPEN]", out)

    def _pack(self, log):
        p = Path(self.tmp.name) / "fault.log"
        p.write_text(log, encoding="utf-8")
        return self.run_ctx("pack", "--log", str(p))

    def test_pack_asan(self):
        log = textwrap.dedent("""
            ==1==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x60 at pc 0x1
            READ of size 8 at 0x60 thread T0
                #0 0x1 in cosmosim::foo::Grid::sampleCell(unsigned long) const /build/x/src/foo/grid.cpp:6:10
                #1 0x2 in cosmosim::foo::driver(cosmosim::foo::Grid&) /build/x/src/foo/grid.cpp:13:12
                #2 0x3 in __libc_start_main (/lib/libc.so.6+0x29d8f)
            0x60 is located 0 bytes to the right of 64-byte region
            allocated by thread T0 here:
                #0 0x4 in operator new(unsigned long) (/lib/libasan.so+0x1)
                #1 0x5 in cosmosim::foo::rebuildGrid(cosmosim::foo::Grid&, unsigned long) /build/x/src/foo/grid.cpp:9:11
        """)
        rc, out = self._pack(log)
        self.assertEqual(rc, 0)
        self.assertIn("heap-buffer-overflow", out)
        self.assertIn(">>6| ", out.replace(">> 6|", ">>6|"))
        self.assertIn("allocated by thread T0 here", out)
        self.assertIn("cosmosim::foo::rebuildGrid", out)
        self.assertIn("## Helpers called on the faulting lines", out)
        self.assertIn("cellIndex", out)
        self.assertIn("struct cosmosim::foo::Grid", out)
        self.assertIn("unit_grid", out)
        self.assertIn("2026-12-01 grid pass", out)

    def test_pack_valgrind_gdb_ubsan(self):
        valgrind = ("==9== Invalid read of size 8\n"
                    "==9==    at 0x1: cosmosim::foo::Grid::sampleCell(unsigned long) const (grid.cpp:6)\n"
                    "==9==    by 0x2: cosmosim::foo::driver(cosmosim::foo::Grid&) (grid.cpp:13)\n")
        rc, out = self._pack(valgrind)
        self.assertEqual(rc, 0)
        self.assertIn("Invalid read of size 8", out)
        self.assertIn("src/foo/grid.cpp:6", out)
        gdb = "#0  0x00005 in cosmosim::foo::Grid::sampleCell (this=0x1, i=7) at /home/u/repo/src/foo/grid.cpp:6\n"
        rc, out = self._pack(gdb)
        self.assertEqual(rc, 0)
        self.assertIn("src/foo/grid.cpp:6", out)
        ubsan = "src/foo/grid.cpp:6:10: runtime error: index 8 out of bounds for type 'double[8]'\n"
        rc, out = self._pack(ubsan)
        self.assertEqual(rc, 0)
        self.assertIn("runtime error: index 8 out of bounds", out)

    def test_pack_rejects_log_without_repo_frames(self):
        rc, out = self._pack("#0 0x1 in foo (/lib/libc.so.6+0x1)\n")
        self.assertEqual(rc, 1)
        self.assertIn("no frames", out)

    def test_index_is_incremental(self):
        self.run_ctx("index")
        p = self.root / "src/foo/grid.cpp"
        p.write_text(p.read_text() + "\nnamespace cosmosim::foo { int added() { return 1; } }\n")
        rc, out = self.run_ctx("sym", "added")
        self.assertEqual(rc, 0)
        self.assertIn("cosmosim::foo::added", out)


class RealRepoSmoke(unittest.TestCase):
    """Runs only inside a CHUI checkout: the routing table must point at real docs."""

    def test_doc_routes_exist(self):
        root = Path(__file__).resolve().parents[2]
        if not (root / "AGENTS.md").is_file():
            self.skipTest("not inside a CHUI checkout")
        routes = ctx.load_routes(root)
        missing = [d for m in routes["modules"].values() for d in m["docs"] if not (root / d).is_file()]
        self.assertEqual(missing, [], f"doc_routes.json points at missing docs: {missing}")


if __name__ == "__main__":
    unittest.main(verbosity=1)
