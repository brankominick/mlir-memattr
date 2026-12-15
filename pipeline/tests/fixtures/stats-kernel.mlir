// Input for the pass-statistics fixtures; PROVENANCE.md records the capture.
// Under builtin.module(cse,one-shot-bufferize{...}) both passes report
// counters, and within each pass the counters differ, so a parse that crosses
// sections or counters shows up in an exact comparison.
//   cse:  %c0_again and %zero_again duplicate earlier constants; %unused is dead.
//   one-shot-bufferize: %empty needs an allocation, and the insert into %a must
//         go out of place because the matmul still reads %a after it.
func.func @stats_kernel(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>)
    -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  %c0 = arith.constant 0 : index
  %c0_again = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %zero_again = arith.constant 0.0 : f32
  %unused = arith.addf %zero, %zero : f32
  %empty = tensor.empty() : tensor<8x8xf32>
  %acc = linalg.fill ins(%zero : f32) outs(%empty : tensor<8x8xf32>) -> tensor<8x8xf32>
  %patched = tensor.insert %zero_again into %a[%c0, %c0_again] : tensor<8x8xf32>
  %prod = linalg.matmul ins(%a, %b : tensor<8x8xf32>, tensor<8x8xf32>)
                        outs(%acc : tensor<8x8xf32>) -> tensor<8x8xf32>
  return %prod, %patched : tensor<8x8xf32>, tensor<8x8xf32>
}
