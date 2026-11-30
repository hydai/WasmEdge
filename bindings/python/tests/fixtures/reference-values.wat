;; SPDX-License-Identifier: Apache-2.0
(module
  (import "env" "echo" (func $echo (param funcref externref) (result funcref externref)))
  (import "env" "objects" (table $objects 1 2 externref))
  (import "env" "obj" (global $obj (mut externref)))
  (import "env" "target" (global $target (mut funcref)))
  (func $inc (param i32) (result i32) (i32.add (local.get 0) (i32.const 1)))
  (elem declare func $inc)
  (func (export "guest_ref") (result funcref) (ref.func $inc))
  (func (export "roundtrip") (param funcref externref) (result funcref externref)
    (global.set $target (local.get 0))
    (global.set $obj (local.get 1))
    (table.set $objects (i32.const 0) (local.get 1))
    (call $echo (global.get $target) (table.get $objects (i32.const 0)))))
