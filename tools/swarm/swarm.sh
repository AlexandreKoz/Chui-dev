#!/usr/bin/env bash
# Local driver for the CHUI swarm. It never pushes, merges or deletes work.
set -euo pipefail

common_dir="$(git rev-parse --path-format=absolute --git-common-dir)"
main_root="$(dirname "$common_dir")"
parent_dir="$(dirname "$main_root")"
base_branch="swarm/integration"
lock_dir="${XDG_RUNTIME_DIR:-/tmp}"
minimum_version="2.1.224"

usage() {
  cat <<'TXT'
swarm.sh setup              check tools and create one worktree per lane
swarm.sh lead               open the lead session (phase 0)
swarm.sh start LANE ORDER   start an order in the background, e.g. start a a1
swarm.sh review ORDER       start an independent review of an order
swarm.sh status             list worktrees and branches
swarm.sh build PRESET ...   cmake build, at most two at once
swarm.sh test PRESET ...    ctest, one at a time
TXT
}
die() { echo "[swarm] ERROR: $*" >&2; exit 1; }
need_base() { git show-ref --verify --quiet "refs/heads/$base_branch" || die "branch $base_branch does not exist"; }
need_clean() { [[ -z "$(git -C "$1" status --porcelain)" ]] || die "$1 has uncommitted work"; }
need_claude() {
  command -v claude >/dev/null || die "Claude Code is not installed"
  local version; version="$(claude --version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)"
  [[ "$(printf '%s\n%s\n' "$minimum_version" "$version" | sort -V | head -1)" == "$minimum_version" ]] ||
    die "Claude Code $version is older than $minimum_version; run: claude update"
}
need_order() {
  [[ "$1" =~ ^[a-d][0-9]+$ ]] || die "order must look like a1"
  git cat-file -e "$base_branch:docs/swarm/orders/$1.md" 2>/dev/null || die "order $1 is not committed on $base_branch"
}

command_name="${1:-}"; shift || true
case "$command_name" in
  setup)
    need_base; need_claude
    for tool in cmake ctest mpiexec h5pcc flock python3; do
      command -v "$tool" >/dev/null || echo "[swarm] WARNING: $tool not found"
    done
    git cat-file -e "$base_branch:CLAUDE.md" 2>/dev/null || die "commit the kit on $base_branch first"
    for lane in a b c d; do
      path="$parent_dir/chui-lane-$lane"
      [[ -e "$path" ]] || git worktree add --quiet --detach "$path" "$base_branch"
      echo "[swarm] ready: $path"
    done ;;
  lead)
    need_base; need_claude; cd "$main_root"
    [[ "$(git branch --show-current)" == "$base_branch" ]] || die "switch the main checkout to $base_branch"
    exec claude --name lead "You are the swarm lead. Follow docs/swarm/orders/phase0.md. Show me your plan first." ;;
  start)
    [[ $# -eq 2 ]] || { usage; exit 2; }
    lane="$1"; order="$2"; path="$parent_dir/chui-lane-$lane"; branch="swarm/$order"
    need_base; need_claude; need_order "$order"
    [[ "$order" == "$lane"* || "$lane" == b ]] || die "order $order does not belong to lane $lane"
    [[ -d "$path" ]] || die "run setup first"
    need_clean "$path"
    if git show-ref --verify --quiet "refs/heads/$branch"; then git -C "$path" switch --quiet "$branch"
    else git -C "$path" switch --quiet -c "$branch" "$base_branch"; fi
    cd "$path"
    exec claude --bg --name "lane-$lane-$order" \
      "You are the worker for order $order. Read docs/swarm/plan.md, then carry out docs/swarm/orders/$order.md." ;;
  review)
    [[ $# -eq 1 ]] || { usage; exit 2; }
    order="$1"; branch="swarm/$order"; path="$parent_dir/chui-review-$order"
    need_base; need_claude; need_order "$order"
    git show-ref --verify --quiet "refs/heads/$branch" || die "branch $branch does not exist"
    if [[ -e "$path" ]]; then need_clean "$path"; git -C "$path" switch --quiet --detach "$branch"
    else git worktree add --quiet --detach "$path" "$branch"; fi
    cd "$path"
    exec claude --bg --name "review-$order" --agent chui-reviewer \
      "Review order $order: branch $branch against $base_branch." ;;
  status)
    git worktree list; git branch --list 'swarm/*' -v ;;
  build)
    [[ $# -ge 1 ]] || { usage; exit 2; }
    preset="$1"; shift
    exec 8>"$lock_dir/chui_build_1.lock" 9>"$lock_dir/chui_build_2.lock"
    until flock -n 8 || flock -n 9; do sleep 5; done
    cmake --build --preset "$preset" "$@" ;;
  test)
    [[ $# -ge 1 ]] || { usage; exit 2; }
    preset="$1"; shift
    exec 9>"$lock_dir/chui_suite.lock"; flock 9
    ctest --preset "$preset" --output-on-failure "$@" ;;
  *) usage; exit 2 ;;
esac
