//working with up to AVX2
#include <immintrin.h>

//not going to bother with unaligned first
static inline f32 DotVecV0(const f32* left, const f32* right, u32 size) {
  f32 sum = 0.F;
  for(u32 i = 0; i < size; ++i) {
    sum += left[i] * right[i];
  }
  return sum;
}

static inline f32 DotVecV1(const f32* left, const f32* right, u32 size) {
  f32 result;

  //load 256, which is 8 floats
  //fortunately, here its either 64 floats or 768 floats, so no need to worry about packing
  u32 stride = 8;
  u32 num_blocks = size / stride;  //expect compiler to make it >>3

  __m256 accum{};
  for(u32 i = 0; i < num_blocks; ++i) {
    __m256 left_block = _mm256_loadu_ps(left + i * stride);
    __m256 right_block = _mm256_loadu_ps(right + i * stride);
    __m256 dest = _mm256_mul_ps(left_block, right_block);
    accum = _mm256_add_ps(accum, dest);
  }

  //extract results
  f32 accum_results[8];
  _mm256_store_ps(accum_results, accum);

  result = accum_results[0] + accum_results[1] + accum_results[2] + accum_results[3] +
           accum_results[4] + accum_results[5] + accum_results[6] + accum_results[7];

  return result;
}

static inline f32 DotVec(const f32* left, const f32* right, u32 size) {
  //return DotVecV0(left, right, size);
  return DotVecV1(left, right, size);
}

static void SoftMax(f32* vector, u32 size) {
  f32 sum = 0.F;
  for(u32 i = 0; i < size; ++i) {
    vector[i] = Exp(vector[i]);
    sum += vector[i];
  }

  for(u32 i = 0; i < size; ++i) {
    vector[i] = vector[i] / sum;
  }
}

//check _mm256_exp_ps, may not be good because softmax is used in att mask
//and final token choice
//might need padding/non-simd vers
static void SoftMaxGPT(f32* vector, u32 size) {
  f32 max = vector[0];
  for(u32 i = 1; i < size; ++i) {
    if(vector[i] > max) {
      max = vector[i];
    }
  }

  f32 sum = 0.F;
  for(u32 i = 0; i < size; ++i) {
    vector[i] = Exp((vector[i] - max));
    sum += vector[i];
  }

  for(u32 i = 0; i < size; ++i) {
    vector[i] = vector[i] / sum;
  }
}

static inline f32 Mean(const f32* vector, u32 vec_size) {
  f32 sum = vector[0];

  for(u32 i = 1; i < vec_size; ++i) {
    sum += vector[i];
  }

  f32 result = sum / vec_size;
  return result;
}

//dont pass in empty vec obv
static inline f32 StdDev(const f32* vector, u32 vec_size, f32 mean) {
  Assert(vec_size > 1);

  f32 error_squared_sum = 0.F;

  for(u32 i = 0; i < vec_size; ++i) {
    f32 diff = vector[i] - mean;
    error_squared_sum += diff * diff;
  }

  f32 var = error_squared_sum / (vec_size - 1);
  f32 result = Sqrt(var);

  return result;
}

//checked
//not sure why gpt uses reciprocal stddev with epsilon
//population variance, not sample variance, so uses /n instead of /n-1
static inline f32 RStdDev(const f32* vector, u32 vec_size, f32 mean) {
  Assert(vec_size > 0);

  f32 error_squared_sum = 0.F;

  for(u32 i = 0; i < vec_size; ++i) {
    f32 diff = vector[i] - mean;
    error_squared_sum += diff * diff;
  }

  f32 var = error_squared_sum / (vec_size);
  f32 result = Sqrt(var + 1e-5F);

  return 1.F / result;
}

//GeluNew - https://huggingface.co/papers/1606.08415
//Gelu approximation used in Google BERT and gpt
static inline void GeluNew(f32* vector, u32 size) {
  for(u32 i = 0; i < size; ++i) {
    f32 v = vector[i];
    v = 0.5F * v * (1.F + TanH(Sqrt(2.F / PI) * (v + 0.044715F * Pow(v, 3.F))));
    vector[i] = v;
  }
}

//Reference, since this version is currently not called
//I dont know how i want to do this yet, assume buffer needs to prealloc
static void MatMul(const FlatMatrix left, const FlatMatrix right, FlatMatrix buffer) {
  Assert(left.col == right.row);
  Assert(buffer.row == left.row && buffer.col == right.col);

  for (u32 k = 0; k < left.row; ++k) {
    for (u32 j = 0; j < right.col; ++j) {
      buffer.data[k * right.col + j] = 0.F;
      for (u32 i = 0; i < left.col; ++i) {
        buffer.data[k * right.col + j] += left.data[k * left.col + i] * right.data[i * right.col + j];
      }
    }
  }
}

static void Conv1DV0(const FlatMatrix mat, const FlatMatrix weight, const FlatMatrix bias, FlatMatrix buffer) {
  Assert(mat.col == weight.row);
  Assert(buffer.row == mat.row && buffer.col == weight.col);
  Assert(bias.row == buffer.col);
  Assert(bias.col == 1);

  for (u32 k = 0; k < mat.row; ++k) {
    for (u32 j = 0; j < weight.col; ++j) {
      u32 buffer_offset = k * buffer.col + j;
      Assert(buffer_offset < buffer.row * buffer.col);

      buffer.data[buffer_offset] = bias.data[j];
      for (u32 i = 0; i < mat.col; ++i) {
        u32 mat_offset = k * mat.col + i;
        u32 weight_offset = i * weight.col + j;
        Assert(mat_offset < mat.row * mat.col);
        Assert(weight_offset < weight.row * weight.col);

        buffer.data[buffer_offset] += mat.data[mat_offset] * weight.data[weight_offset];
      }
    }
  }
}

static void Conv1DV1(const FlatMatrix mat, const FlatMatrix weight, const FlatMatrix bias, FlatMatrix buffer) {
  Assert(mat.col == weight.row);
  Assert(buffer.row == mat.row && buffer.col == weight.col);
  Assert(bias.row == buffer.col);
  Assert(bias.col == 1);

  for(u32 l_row = 0; l_row < mat.row; ++l_row) {
    memcpy(buffer.data + l_row * buffer.col, bias.data, bias.row * sizeof(f32));
    for(u32 l_col = 0; l_col < mat.col; ++l_col) {
      for(u32 r_col = 0; r_col < weight.col; ++r_col) {
        buffer.data[r_col + l_row * buffer.col] += mat.data[l_col + l_row * mat.col] *
                                                   weight.data[r_col + l_col * weight.col];
      }
    }
  }
}

static inline void Conv1D(const FlatMatrix mat, const FlatMatrix weight, const FlatMatrix bias, FlatMatrix buffer) {
  //Conv1DV0(mat, weight, bias, buffer);
  Conv1DV1(mat, weight, bias, buffer);
}

static void MatViewMulV0(const FlatMatrix left, const MatrixView right, MatrixView buffer) {
  Assert(left.col == right.row);
  Assert(buffer.row == left.row && buffer.col == right.col);

  for (u32 k = 0; k < left.row; ++k) {
    for (u32 j = 0; j < right.col; ++j) {
      u32 buffer_offset = k * buffer.pitch + j;
      buffer.data[buffer_offset] = 0.F;

      for (u32 i = 0; i < left.col; ++i) {
        u32 left_offset = k * left.col + i;
        u32 right_offset = i * right.pitch + j;

        buffer.data[buffer_offset] +=
          left.data[left_offset] * right.data[right_offset];
      }
    }
  }
}

static void MatViewMulV1(const FlatMatrix left, const MatrixView right, MatrixView buffer) {
  Assert(left.col == right.row);
  Assert(buffer.row == left.row && buffer.col == right.col);

  for(u32 l_row = 0; l_row < left.row; ++l_row) {
    memset(buffer.data + l_row * buffer.pitch, 0, buffer.col * sizeof(f32));
    for(u32 l_col = 0; l_col < left.col; ++l_col) {
      for(u32 r_col = 0; r_col < right.col; ++r_col) {
        buffer.data[r_col + l_row * buffer.pitch] += left.data[l_col + l_row * left.col] *
                                                     right.data[r_col + l_col * right.pitch];
      }
    }
  }
}

static void MatViewMul(const FlatMatrix left, const MatrixView right, MatrixView buffer) {
  //MatViewMulV0(left, right, buffer);
  MatViewMulV1(left, right, buffer);
}
