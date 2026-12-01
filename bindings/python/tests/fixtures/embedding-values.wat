;; SPDX-License-Identifier: Apache-2.0
(module
  (type $values (func (param v128 f32 f64) (result v128 f32 f64)))
  (import "env" "echo" (func $echo (type $values)))
  (func (export "roundtrip") (type $values)
    (call $echo (local.get 0) (local.get 1) (local.get 2)))
  (global $entered (export "entered") (mut i32) (i32.const 0))
  (func (export "with_funcref") (param funcref)
    (global.set $entered (i32.const 1)))
  (func (export "returns_externref") (result externref)
    (global.set $entered (i32.const 1))
    (ref.null extern)))
