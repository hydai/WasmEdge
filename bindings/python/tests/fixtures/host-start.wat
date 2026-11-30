;; SPDX-License-Identifier: Apache-2.0
(module
  (import "env" "add" (func $add (param i32 i32) (result i32)))
  (func $init
    i32.const 1
    i32.const 2
    call $add
    drop)
  (start $init))
