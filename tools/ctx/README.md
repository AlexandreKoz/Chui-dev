# ctx: local code navigation for agents and reviewers

`ctx.py` moves repository exploration (where X is, what calls X, which tests cover X,
which docs own X, what the ledgers say about X) from model inference to local computation.
It is a navigation layer over the real source: every answer is a `file:line` range in the
tree, never a summary that replaces the code.

- Single file, standard library only, Python >= 3.7. No build step, and no compiler needed.
- The index cache lives in `~/.cache/chui_ctx/` (override with `CHUI_CTX_CACHE`). Nothing is
  written into the repository, so repo hygiene and source packaging are unaffected.
- Incremental: only files whose mtime or size changed are rescanned. A full index of about
  790 C++ files and 314k lines takes about 1 s on two cores, and a cached query about 0.1 s.

```bash
python3 tools/ctx/ctx.py --help        # or: alias ctx='python3 tools/ctx/ctx.py'
```

## Commands

| Command | What it returns |
|---|---|
| `ctx sym NAME` | Definitions and declarations with signature and `file:a-b`. Accepts `Class::method`, `--contains`, `--kind`, `--file`. |
| `ctx outline FILE` | Every class and function in a file with line ranges and sizes, plus the token cost of reading the file whole. |
| `ctx slice NAME \| FILE:LINE \| FILE:A-B` | The definition's source with its leading comment block. Large bodies are truncated, or windowed around `LINE`. |
| `ctx callers NAME` | Call sites grouped by enclosing function. Comments, strings and the definition itself are excluded. |
| `ctx tests-for FILE \| SYMBOL` | Registered ctest targets ranked by direct include and symbol mentions, with labels, required build options (`COSMOSIM_ENABLE_MPI`, ...) and a ready `ctest -R` line. `foreach` rank loops are expanded. |
| `ctx docs MODULE \| PATH` | Canonical contract docs for the module (`doc_routes.json`), sizes, and the history docs to skip. |
| `ctx notes TERMS... [--doc STEM] [--all]` | Matching sections of the repair ledgers (or any doc), newest first, with status tags. `--show FILE:LINE` prints one section in full. |
| `ctx pack --log LOG` / `--at FILE:LINE` | Fault context pack from an ASan, LSan, UBSan, Valgrind or gdb log: stacks, code at the repo frames, helpers called on the faulting lines, the types involved, likely tests, owning contracts and ledger mentions. |
| `ctx stats` | Index size and the largest files. |

## Measured on this tree (2026-12-14)

Token figures are character counts / 4, so absolute values are approximate; the ratios are what matter.

| Task | Before | With ctx |
|---|---|---|
| Orientation required by the previous `AGENTS.md` §3 (8 docs + `AGENTS.md`, excluding module docs) | ≈112k | ≈5.7k (`AGENTS.md`, workflow contract, `ctx docs mhd`, two `ctx notes` queries) |
| MHD heap-buffer-overflow, 5-file stack (synthetic ASan log on real call chains) | ≈74k to read the stack's files whole | ≈5.5k pack |
| Find and read one function (500 random functions in `src/`) | median ≈12k (whole file) | median ≈125, p90 ≈590 (`ctx slice`) |

The "before" columns are what an agent spends when it follows the old orientation list
literally or reads files whole. An agent that already uses grep and ranged reads spends less,
so these numbers are an upper bound on the savings, not a promise. Real agent sessions on past
localized bugs are the benchmark that settles it.

## Accuracy

The C++ index is a lexical scope scanner: comments, strings, raw strings, digit separators and
inactive `#else`/`#elif` branches are masked, and braces are matched. Function bodies are
skipped wholesale. It was checked against libclang on 81 files from `src/` and `include/`
(the 12 largest plus a random sample):

- 99.4% of Clang's function definitions were found with the correct name and end line. Every
  miss was a bodiless `= default` definition, which ctx records as a declaration.
- Every definition ctx reported that Clang did not (166) sits inside a
  `COSMOSIM_ENABLE_*`/`HAVE_*` block that the validation build had switched off. ctx
  deliberately indexes the first (feature-enabled) branch.

Known limits: `callers` and `tests-for` are name-based, so overloads and same-named methods are
not distinguished. Calls through function pointers, virtual dispatch and macros are not
resolved. Local classes and lambdas inside function bodies are not indexed. If compiler-exact
answers become necessary, the build already exports `compile_commands.json`, so a libclang
backend can replace `scan_cpp` without changing the command surface.

## Maintenance

- `doc_routes.json` maps modules to their canonical docs. Update it when a contract doc is
  added, renamed or superseded (`AGENTS.md` §11). `test_ctx.py` fails if a route points at a
  missing file.
- Ledger entries ranked by date need a date in their `##` heading.
- Tests: `python3 tools/ctx/test_ctx.py` (synthetic mini-repo plus a routing check on the real tree).
