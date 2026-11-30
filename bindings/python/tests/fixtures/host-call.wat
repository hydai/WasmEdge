;; SPDX-License-Identifier: Apache-2.0
(module
  (import "env" "add" (func $add (param i32 i32) (result i32)))
  (memory (export "memory") 1)
  (data (i32.const 0) "guest")
  (func (export "double") (param i32) (result i32)
    local.get 0
    local.get 0
    call $add))
