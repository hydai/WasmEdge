;; SPDX-License-Identifier: Apache-2.0
(module
  (type $box (struct (field i32)))
  (import "env" "capture" (func $capture (param funcref externref)))
  (func $inc (param i32) (result i32) (i32.add (local.get 0) (i32.const 1)))
  (elem declare func $inc)
  (func $start
    (call $capture (ref.func $inc) (extern.convert_any (struct.new $box (i32.const 21))))
    unreachable)
  (start $start))
