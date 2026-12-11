(module
  (import "env" "memory" (memory 1 65536))
  ;; out[r] = sum_i W[r,i] * x[i], W stored as bfloat16 (2 bytes), x and out float32.
  ;; All arguments are byte offsets into memory; cols must be a multiple of 16.
  (func (export "matvec_bf16") (param $W i32) (param $x i32) (param $out i32) (param $rows i32) (param $cols i32)
    (local $r i32) (local $wp i32) (local $xp i32) (local $end i32) (local $w v128)
    (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128) (local $s v128)
    (local.set $wp (local.get $W))
    (block $done
      (loop $rows_loop
        (br_if $done (i32.ge_u (local.get $r) (local.get $rows)))
        (local.set $a0 (v128.const i32x4 0 0 0 0))
        (local.set $a1 (v128.const i32x4 0 0 0 0))
        (local.set $a2 (v128.const i32x4 0 0 0 0))
        (local.set $a3 (v128.const i32x4 0 0 0 0))
        (local.set $xp (local.get $x))
        (local.set $end (i32.add (local.get $wp) (i32.shl (local.get $cols) (i32.const 1))))
        (block $inner_done
          (loop $inner
            (br_if $inner_done (i32.ge_u (local.get $wp) (local.get $end)))
            ;; 16 weights per iteration: two 8-lane bf16 loads -> four f32x4
            (local.set $w (v128.load (local.get $wp)))
            (local.set $a0 (f32x4.add (local.get $a0) (f32x4.mul
              (i32x4.shl (i32x4.extend_low_i16x8_u (local.get $w)) (i32.const 16)) (v128.load (local.get $xp)))))
            (local.set $a1 (f32x4.add (local.get $a1) (f32x4.mul
              (i32x4.shl (i32x4.extend_high_i16x8_u (local.get $w)) (i32.const 16)) (v128.load offset=16 (local.get $xp)))))
            (local.set $w (v128.load offset=16 (local.get $wp)))
            (local.set $a2 (f32x4.add (local.get $a2) (f32x4.mul
              (i32x4.shl (i32x4.extend_low_i16x8_u (local.get $w)) (i32.const 16)) (v128.load offset=32 (local.get $xp)))))
            (local.set $a3 (f32x4.add (local.get $a3) (f32x4.mul
              (i32x4.shl (i32x4.extend_high_i16x8_u (local.get $w)) (i32.const 16)) (v128.load offset=48 (local.get $xp)))))
            (local.set $wp (i32.add (local.get $wp) (i32.const 32)))
            (local.set $xp (i32.add (local.get $xp) (i32.const 64)))
            (br $inner)))
        (local.set $s (f32x4.add (f32x4.add (local.get $a0) (local.get $a1)) (f32x4.add (local.get $a2) (local.get $a3))))
        (f32.store (i32.add (local.get $out) (i32.shl (local.get $r) (i32.const 2)))
          (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s)) (f32x4.extract_lane 1 (local.get $s)))
                   (f32.add (f32x4.extract_lane 2 (local.get $s)) (f32x4.extract_lane 3 (local.get $s)))))
        (local.set $r (i32.add (local.get $r) (i32.const 1)))
        (br $rows_loop)))))
