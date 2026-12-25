#!/usr/bin/env bash
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK="$ROOT/toolchains.lock"
if [[ -e "$LOCK" ]]; then
    echo "Toolchain revisions already pinned: $LOCK" >&2
    exit 2
fi

resolve() {
    local repo="$1" ref="$2" result commit
    if [[ "$ref" =~ ^[[:xdigit:]]{40}$ ]]; then
        printf '%s\n' "$ref"
        return
    fi
    result="$(git ls-remote "$repo" "$ref" "$ref^{}")"
    commit="$(printf '%s\n' "$result" | awk 'NF == 2 {sha=$1; if (substr($2, length($2)-2) == "^{}") peeled=$1} END {print peeled ? peeled : sha}')"
    [[ "$commit" =~ ^[[:xdigit:]]{40}$ ]] || { echo "Cannot resolve $repo $ref" >&2; exit 2; }
    printf '%s\n' "$commit"
}

LLVM_VERSION=20.1.8
LLVM_REF="$(resolve https://github.com/llvm/llvm-project.git "refs/tags/llvmorg-$LLVM_VERSION")"
ACPP_REF="$(resolve https://github.com/AdaptiveCpp/AdaptiveCpp.git refs/tags/v25.10.0)"
DPCPP_REF="$(resolve https://github.com/intel/llvm.git "${DPCPP_REF:-refs/heads/sycl}")"
TRITON_CPU_REF="$(resolve https://github.com/triton-lang/triton-cpu.git "${TRITON_CPU_REF:-HEAD}")"

printf '%s\n' "LLVM_VERSION=$LLVM_VERSION" "LLVM_REF=$LLVM_REF" "ACPP_REF=$ACPP_REF" \
    "DPCPP_REF=$DPCPP_REF" "TRITON_CPU_REF=$TRITON_CPU_REF" > "$LOCK"
cat "$LOCK"
