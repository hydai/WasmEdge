;; SPDX-License-Identifier: Apache-2.0
(module
  (import "env" "gate" (func $gate (param i32) (result i32)))
  (func $start
    (drop (call $gate (i32.const 7)))
    (loop $again (br $again)))
  (start $start)
  (func (export "unused")))
