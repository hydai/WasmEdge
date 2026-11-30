;; SPDX-License-Identifier: Apache-2.0
(module
  (import "env" "gate" (func $gate (param i32) (result i32)))
  (func (export "call") (param i32) (result i32)
    local.get 0 call $gate)
  (func (export "twice") (param i32) (result i32)
    local.get 0 call $gate drop
    i32.const 3 call $gate)
  (func (export "spin") (param i32)
    local.get 0 call $gate drop
    (loop $again br $again)))
