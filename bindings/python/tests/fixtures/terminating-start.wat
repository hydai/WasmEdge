;; SPDX-License-Identifier: Apache-2.0
(module
  (import "wasi_snapshot_preview1" "proc_exit" (func $exit (param i32)))
  (func $start i32.const 17 call $exit)
  (start $start))
