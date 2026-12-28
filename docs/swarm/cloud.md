# Running the swarm in a Claude Code project

The project conversation is the lead. Each order runs in its own cloud thread. The owner merges on GitHub.
Paste the block below into **Project settings > General > Project instructions**.

```text
This project finishes CHUI, a C++20 cosmology code, in the repository AlexandreKoz/chui-dev.

Before any other work, every thread runs:
  git fetch origin
  git switch -c swarm/<order> origin/swarm/integration
Use the order ID in lower case, such as swarm/a1. If that branch is already on origin, continue on it.
Then read CLAUDE.md, AGENTS.md, docs/swarm/rules.md and docs/swarm/plan.md on that branch, and your order in
docs/swarm/orders/. Never start from main, because it does not contain the swarm files.

Coordination:
- Run phase 0 first, in one thread, from docs/swarm/orders/phase0.md. Start nothing else until I say phase 1 can begin.
- Several orders may run at once. Never run two orders that share a file.
- Start an order only when the orders it needs are merged into swarm/integration.
- Show me your plan before starting threads.

Finishing an order:
- Push only the order's branch. Commit and push at least at every working step, so nothing is lost if the machine stops.
- Open one draft pull request into swarm/integration, never into main.
- Then start a separate review thread that follows .claude/agents/chui-reviewer.md, changes no code and posts
  ACCEPT or REJECT with evidence. The thread that wrote the code never reviews it.
- I merge every pull request. Never merge, force-push, enable auto-merge or change CI configuration.
- Every finished order must be covered by a full mpi-hdf5-fftw-debug run. One run on a trial merge of several finished
  orders may cover them all. Report regressions.
- A test registration line in CMakeLists.txt does not count as sharing a file.

Machine: 4 CPUs and 16 GB. Build with -j4 and run one test suite at a time. Run long builds and tests in the
background and keep checking them. There is no GPU, so report GPU work as blocked.

Stop and ask me about any physics choice the specifications leave open, any missing data table, and any need to
loosen a tolerance, test or memory limit. Never guess or substitute.
```

## Environment

- Setup script: the contents of `tools/swarm/cloud_setup.sh`.
- Network access: the default, with package managers allowed.
- Variables:

```text
OMPI_ALLOW_RUN_AS_ROOT=1
OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
OMPI_MCA_rmaps_base_oversubscribe=1
BASH_DEFAULT_TIMEOUT_MS=600000
```

## First message to the project

```text
Start phase 0 now, in one thread. Follow docs/swarm/orders/phase0.md on the branch swarm/integration.
Show me the plan first. Pause where the order says to.
```
