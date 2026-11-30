;; SPDX-License-Identifier: Apache-2.0
(module
  (type $box (struct (field i32)))
  (global $object (export "object") (mut externref) (ref.null extern))
  (global $entered (export "entered") (mut i32) (i32.const 0))
  (func (export "make") (param i32)
    (global.set $object (extern.convert_any (struct.new $box (local.get 0)))))
  (func (export "unbox") (param externref) (result i32)
    (struct.get $box 0 (ref.cast (ref $box) (any.convert_extern (local.get 0)))))
  (func (export "indexed") (param (ref null $box)) (result (ref $box))
    (global.set $entered (i32.const 1))
    (ref.as_non_null (local.get 0))))
