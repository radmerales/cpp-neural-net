#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")"

build_log="$(mktemp)"
test_log="$(mktemp)"
trap 'rm -f "$build_log" "$test_log"' EXIT

if ! cmake --build build --target nn_tests -j >"$build_log" 2>&1; then
  cat "$build_log"
  exit 1
fi

status=0
./build/nn_tests --gtest_brief=1 "$@" >"$test_log" 2>&1 || status=$?
if (( status != 0 )); then
  cat "$test_log"
else
  count="$(sed -n 's/.*\[  PASSED  \] \([0-9][0-9]*\) test.*/\1/p' "$test_log" | tail -1)"
  printf '\033[32m✓ All %s tests passed\033[0m\n' "$count"
fi
exit "$status"
