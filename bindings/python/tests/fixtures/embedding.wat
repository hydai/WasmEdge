;; SPDX-License-Identifier: Apache-2.0
(module
  (memory (export "memory") 1 3)
  (global $counter (export "counter") (mut i32) (i32.const 0))
  (global (export "fixed") i64 (i64.const -7))
  (table (export "table") 2 4 funcref)
  (elem (i32.const 0) $fib)
  (func $fib (export "fib") (param $n i32) (result i32)
    local.get $n i32.const 2 i32.lt_s
    if (result i32)
      local.get $n
    else
      local.get $n i32.const 1 i32.sub call $fib
      local.get $n i32.const 2 i32.sub call $fib i32.add
    end)
  (func (export "increment") (result i32)
    global.get $counter i32.const 1 i32.add global.set $counter global.get $counter)
  (func (export "mixed") (param i32 i64 f32 f64) (result f64 i32 f32 i64)
    local.get 3 local.get 0 local.get 2 local.get 1)
  (func (export "noop\00茶"))
  (func (export "read_byte") (param i32) (result i32)
    local.get 0 i32.load8_u)
  (func (export "grow") (param i32) (result i32) local.get 0 memory.grow)
  (func (export "trap") unreachable))
