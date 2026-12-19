;; SPDX-License-Identifier: Apache-2.0
;; SPDX-FileCopyrightText: Copyright The WasmEdge Authors

(module
  (memory (export "memory") 1)
  (func (export "sort") (param $n i32) (result i32)
    (local $i i32) (local $j i32) (local $value i32) (local $prev i32)
    (local $hash i32)
    local.get $n i32.const 4 i32.mul local.set $n
    loop $insert
      local.get $i i32.load offset=16384 local.set $value
      local.get $i local.set $j
      block $place
        loop $shift
          local.get $j i32.eqz br_if $place
          local.get $j i32.const 4 i32.sub i32.load local.tee $prev
          local.get $value i32.le_u br_if $place
          local.get $j local.get $prev i32.store
          local.get $j i32.const 4 i32.sub local.set $j
          br $shift
        end
      end
      local.get $j local.get $value i32.store
      local.get $i i32.const 4 i32.add local.tee $i
      local.get $n i32.lt_u br_if $insert
    end
    i32.const 0 local.set $i
    loop $digest
      local.get $hash i32.const 31 i32.mul
      local.get $i i32.load i32.add local.set $hash
      local.get $i i32.const 4 i32.add local.tee $i
      local.get $n i32.lt_u br_if $digest
    end
    local.get $hash))
