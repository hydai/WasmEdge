;; SPDX-License-Identifier: Apache-2.0
(module
  (import "env" "atomic" (memory $atomic 1 2 shared))
  (import "env" "wide" (memory $wide i64 1 65536))
  (import "env" "large" (table $table i64 1 4294967297 externref))
  (func (export "load") (result i32)
    (i32.add
      (i32.atomic.load8_u $atomic (i32.const 5))
      (i32.load8_u $wide (i64.const 65536))))
  (func (export "get") (result externref) (table.get $table (i64.const 1))))
