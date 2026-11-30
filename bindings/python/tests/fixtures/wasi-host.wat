;; SPDX-License-Identifier: Apache-2.0
(module
  (import "env" "status" (func $status (result i32)))
  (import "wasi_snapshot_preview1" "proc_exit" (func $exit (param i32)))
  (func (export "_start") (call $exit (call $status))))
