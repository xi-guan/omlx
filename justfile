set shell := ["bash", "-euo", "pipefail", "-c"]

_plist_dst := env_var('HOME') / "Library/LaunchAgents/ai.omlx.server.plist"
_plist_src := "packaging/launchd/ai.omlx.server.plist.template"

# shared shell logging helpers, eval'd at the top of each recipe (see `eval "{{_log_lib}}"`)
_log_lib := '''
log_info()  { printf '\033[32m→\033[0m %s\n' "$*"; }
log_warn()  { printf '\033[33m⚠ %s\033[0m\n' "$*" >&2; }
log_error() { printf '\033[31m✗ %s\033[0m\n' "$*" >&2; }
log_done()  { printf '\033[32m✓\033[0m %s\n' "$*"; }
_BUILD_LOG=$(mktemp)
trap 'rm -f "$_BUILD_LOG"' EXIT
run_quiet() {
    local label="$1"; shift
    log_info "$label"
    if "$@" > "$_BUILD_LOG" 2>&1; then return 0
    else local rc=$?; log_error "$label failed. Log:"; cat "$_BUILD_LOG" >&2; exit $rc; fi
}
'''

_default:
    @just --list --unsorted --list-heading '' --list-prefix='- '

# sync fork with upstream, then rebase local changes on top
pull:
    #!/usr/bin/env bash
    set -euo pipefail
    {{_log_lib}}
    log_info "fetching upstream"
    git fetch upstream
    log_info "rebasing local changes onto upstream/main"
    git rebase --autostash upstream/main
    log_info "pushing to fork"
    git push --force-with-lease origin main
    log_done "pull complete"

# create venv and install all deps
setup:
    #!/usr/bin/env bash
    set -euo pipefail
    {{_log_lib}}
    log_info "syncing dependencies"
    uv sync --dev
    log_done "setup complete"

# build the native kernels against the installed MLX (old ones are moved aside, a running server keeps them)
kernels:
    #!/usr/bin/env bash
    set -euo pipefail
    {{_log_lib}}
    old=$(mktemp -d -t omlx-old-kernels)
    git ls-files --others --ignored --exclude-standard omlx/custom_kernels \
        | { grep -E '\.(so|metallib)$' || true; } | while IFS= read -r f; do
            mkdir -p "$old/$(dirname "$f")"
            mv "$f" "$old/$f"
        done
    log_info "old kernels moved to $old"
    OMLX_WITH_CUSTOM_KERNEL=1 run_quiet "building kernels" \
        uv pip install --python .venv/bin/python -e . --no-deps
    .venv/bin/python -c 'from omlx.custom_kernels import native_kernel_status as s; import sys; bad = [k for k, v in s().items() if not v["available"]]; print("kernels:", ", ".join(s())); sys.exit(f"not loaded: {bad}" if bad else 0)'
    log_done "kernels built"

# bring this machine to the fork's main: fetch, switch, install deps, build kernels; then `just restart`
upgrade:
    #!/usr/bin/env bash
    set -euo pipefail
    {{_log_lib}}
    log_info "fetching fork"
    git fetch origin main
    if [[ "$(git rev-parse HEAD)" != "$(git rev-parse origin/main)" ]]; then
        if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
            log_error "uncommitted changes; commit or stash them first"
            git status --short --untracked-files=no >&2
            exit 1
        fi
        tag="backup/pre-upgrade-$(date +%Y%m%d-%H%M%S)"
        git tag "$tag"
        if ! git merge-base --is-ancestor HEAD origin/main; then
            log_warn "$(git rev-list --count origin/main..HEAD) local commit(s) are not on the fork's main and will leave this branch (kept at $tag)"
            read -r -p "switch to origin/main anyway? [y/N] " answer
            [[ "$answer" == [yY] ]] || { git tag -d "$tag" > /dev/null; log_error "not upgraded"; exit 1; }
        fi
        log_info "$(git rev-parse --short HEAD) → $(git rev-parse --short origin/main), old version kept at $tag"
        git reset --hard origin/main
    else
        log_info "already at the fork's main"
    fi
    just setup
    just kernels
    log_done "upgrade complete; run 'just restart' to apply"

# editable install into venv
install:
    #!/usr/bin/env bash
    set -euo pipefail
    {{_log_lib}}
    run_quiet "installing omlx (editable)" uv pip install -e ".[dev]"
    log_done "install complete"

# remove venv and build artifacts
uninstall:
    #!/usr/bin/env bash
    set -euo pipefail
    {{_log_lib}}
    [[ -d .venv ]] && { log_info "removing .venv"; rm -rf .venv; }
    [[ -d build ]] && { log_info "removing build/"; rm -rf build; }
    [[ -d dist ]] && { log_info "removing dist/"; rm -rf dist; }
    find . -name '*.egg-info' -type d -exec rm -rf {} + 2>/dev/null || true
    log_done "uninstall complete"

# run server
run *args:
    uv run omlx serve {{args}}

# run tests (default: fast only)
test *args:
    uv run pytest {{args}}

# run slow tests (model-loading)
test-slow:
    uv run pytest -m slow

# run integration tests (requires running server)
test-integration:
    uv run pytest -m integration

# lint and type check
lint:
    #!/usr/bin/env bash
    set -euo pipefail
    {{_log_lib}}
    log_info "ruff"
    uv run ruff check omlx/
    log_info "black"
    uv run black --check omlx/
    log_info "mypy"
    uv run mypy omlx/
    log_done "all checks passed"

# sync settings from ~/.config/omlx/omlx-config.toml: just config <export|plan|apply> [args]
config verb *args:
    @OMLX_API_KEY="${OMLX_API_KEY:-${LOCAL_OLMX_TOKEN:-}}" "$HOME/.config/omlx/omlxctl" {{verb}} {{args}}

# run as a persistent launchd service: just service <install|uninstall|status|logs|start|stop|restart>
service verb:
    @just _service-{{verb}}

# shortcut for `just service restart`
restart:
    @just _service-restart

# install LaunchAgent (start at login, restart on crash, binds 0.0.0.0, port from settings.json)
[private]
_service-install:
    #!/usr/bin/env bash
    set -euo pipefail
    {{_log_lib}}
    uv_bin="$(command -v uv)" || { log_error "uv not found on PATH"; exit 1; }
    launcher="$HOME/.local/libexec/launchd/omlx-server"
    mkdir -p "$HOME/.omlx/logs" "$(dirname "{{_plist_dst}}")" "$(dirname "$launcher")"
    printf '#!/bin/sh\nexec "%s" "$@"\n' "$uv_bin" > "$launcher"
    chmod +x "$launcher"
    log_info "rendering plist for this machine"
    sed -e "s|__UV__|$launcher|g" \
        -e "s|__PROJECT__|$PWD|g" \
        -e "s|__HOME__|$HOME|g" \
        "{{_plist_src}}" > "{{_plist_dst}}"
    launchctl unload "{{_plist_dst}}" 2>/dev/null || true
    launchctl load "{{_plist_dst}}"
    log_done "service loaded — bound to 0.0.0.0, port from settings.json (logs: ~/.omlx/logs/)"

# stop and remove the LaunchAgent
[private]
_service-uninstall:
    #!/usr/bin/env bash
    set -euo pipefail
    {{_log_lib}}
    launchctl unload "{{_plist_dst}}" 2>/dev/null || true
    rm -f "{{_plist_dst}}" "$HOME/.local/libexec/launchd/omlx-server"
    log_done "service removed"

# show service status
[private]
_service-status:
    @launchctl list | grep ai.omlx.server || echo "not loaded"

# tail service logs
[private]
_service-logs:
    @tail -f "$HOME/.omlx/logs/server.out.log" "$HOME/.omlx/logs/server.err.log"

# stop until `just service start`; a login or reboot starts it again
[private]
_service-stop:
    #!/usr/bin/env bash
    set -euo pipefail
    {{_log_lib}}
    launchctl unload "{{_plist_dst}}" 2>/dev/null || true
    log_done "service stopped"

# start a stopped service
[private]
_service-start:
    #!/usr/bin/env bash
    set -euo pipefail
    {{_log_lib}}
    launchctl load "{{_plist_dst}}"
    log_done "service started"

# reload after code/config changes
[private]
_service-restart:
    #!/usr/bin/env bash
    set -euo pipefail
    {{_log_lib}}
    launchctl unload "{{_plist_dst}}" 2>/dev/null || true
    launchctl load "{{_plist_dst}}"
    log_done "service restarted"
