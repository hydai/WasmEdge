;; SPDX-License-Identifier: Apache-2.0
;; SPDX-FileCopyrightText: Copyright The WasmEdge Authors

(module
  (type $unary (func (param i32) (result i32)))
  (import "env" "mix" (func $mix (type $unary)))
  (memory 1)
  (table 4 funcref)
  (elem (i32.const 0) $step $rotate $fold $step)

  (func $step (type $unary)
    local.get 0 i32.const 1664525 i32.mul i32.const 1013904223 i32.add)
  (func $rotate (type $unary)
    local.get 0 i32.const 13 i32.rotl)
  (func $fold (type $unary)
    local.get 0 local.get 0 i32.const 16 i32.shr_u i32.xor)

  (func (export "branch") (param $n i32) (result i32)
    (local $x i32)
    loop $next
      local.get $x call $step local.set $x
      block $done
        block $other
          block $one
            block $zero
              local.get $x i32.const 30 i32.shr_u
              br_table $zero $one $other
            end
            local.get $x local.get $n i32.xor local.set $x
            br $done
          end
          local.get $x i32.const 7 i32.rotl local.set $x
          br $done
        end
        local.get $x i32.const 1 i32.and
        if
          local.get $x local.get $n i32.add local.set $x
        else
          local.get $x local.get $n i32.sub local.set $x
        end
      end
      local.get $n i32.const 1 i32.sub local.tee $n br_if $next
    end
    local.get $x)

  (func (export "memory") (param $n i32) (result i32)
    (local $x i32) (local $addr i32)
    i32.const 0 i32.const 0 i32.const 16384 memory.fill
    loop $next
      local.get $x i32.const 16380 i32.and local.tee $addr
      local.get $addr i32.load
      local.get $x local.get $n i32.add i32.const 9 i32.rotl
      i32.xor local.tee $x
      i32.store
      local.get $n i32.const 1 i32.sub local.tee $n br_if $next
    end
    local.get $x)

  (func (export "indirect") (param $n i32) (result i32)
    (local $x i32)
    loop $next
      local.get $x local.get $n i32.add
      local.get $x i32.const 3 i32.and call_indirect (type $unary)
      local.set $x
      local.get $n i32.const 1 i32.sub local.tee $n br_if $next
    end
    local.get $x)

  (func (export "simd") (param $n i32) (result i32)
    (local $v v128)
    v128.const i32x4 1 2 3 4 local.set $v
    loop $next
      local.get $v v128.const i32x4 3 5 7 11 i32x4.mul
      local.get $n i32x4.splat v128.xor local.set $v
      local.get $n i32.const 1 i32.sub local.tee $n br_if $next
    end
    local.get $v i32x4.extract_lane 0
    local.get $v i32x4.extract_lane 1 i32.add
    local.get $v i32x4.extract_lane 2 i32.add
    local.get $v i32x4.extract_lane 3 i32.add)

  (func (export "sort") (param $n i32) (result i32)
    (local $i i32) (local $j i32) (local $value i32) (local $prev i32)
    (local $hash i32)
    local.get $n i32.const 4 i32.mul local.set $n
    loop $insert
      local.get $value call $step local.set $value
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
    local.get $hash)

  (func (export "host") (param $n i32) (result i32)
    (local $x i32)
    loop $next
      local.get $x local.get $n i32.add call $mix local.set $x
      local.get $n i32.const 1 i32.sub local.tee $n br_if $next
    end
    local.get $x))
