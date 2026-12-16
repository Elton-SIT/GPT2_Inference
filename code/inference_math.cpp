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

//Default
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

//Better cache access pattern for weights, effectively a transpose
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

//Restrict keyword, and remove memcpy
static void Conv1DV2(const f32* __restrict mat,
                     const f32* __restrict weight,
                     const f32* __restrict bias,
                     f32* __restrict buffer,
                     u32 mat_row, u32 weight_col, u32 mat_col) {
  for(u32 l_row = 0; l_row < mat_row; ++l_row) {
    for(u32 l_col = 0; l_col < weight_col; ++l_col) {
      buffer[l_col + l_row * weight_col] = bias[l_col];
    }
    for(u32 l_col = 0; l_col < mat_col; ++l_col) {
      for(u32 r_col = 0; r_col < weight_col; ++r_col) {
        buffer[r_col + l_row * weight_col] += mat[l_col + l_row * mat_col] *
                                              weight[r_col + l_col * weight_col];
      }
    }
  }
}

//Initial attempt of Blocks
//8 floats in 64byte cache line
#define BLOCK_WIDTH 8
#define BLOCK_HEIGHT 8
//alignas f32 local_block[BLOCK_HEIGHT][BLOCK_WIDTH]; //idk
static void Conv1DV3(const f32* __restrict mat,
                     const f32* __restrict weight,
                     const f32* __restrict bias,
                     f32* __restrict buffer,
                     u32 mat_row, u32 weight_col, u32 mat_col) {
  u32 mat_row_blocks = mat_row / BLOCK_HEIGHT;
  u32 weight_col_blocks = weight_col / BLOCK_WIDTH;

  u32 mat_row_remainder = mat_row - mat_row_blocks * BLOCK_HEIGHT;
  //we know there is no col remainders
  //u32 weight_col_remainder = weight_col - weight_col_blocks * BLOCK_WIDTH;

  //Ignore remainders for now
  for(u32 r_block = 0; r_block < mat_row_blocks; ++r_block) {
    u32 start_r = r_block * BLOCK_HEIGHT;
    for(u32 c_block = 0; c_block < weight_col_blocks; ++c_block) {
      //For each block
      u32 start_c = c_block * BLOCK_WIDTH;
      for(u32 block_row = 0; block_row < BLOCK_HEIGHT; ++block_row) {
        u32 l_row = start_r + block_row;

        //Set Bias
        for(u32 block_col = 0; block_col < BLOCK_WIDTH; ++block_col) {
          u32 l_col = start_c + block_col;
          buffer[l_col + l_row * weight_col] = bias[l_col];
        }

        //Actual matmul
        for(u32 mat_c = 0; mat_c < mat_col; ++mat_c) {
          for(u32 block_col = 0; block_col < BLOCK_WIDTH; ++block_col) {
            u32 r_col = start_c + block_col;
            buffer[r_col + l_row * weight_col] += mat[mat_c + l_row * mat_col] *
                                                  weight[r_col + mat_c * weight_col];
          }
        }
      }
    }
  }

  //row remainders - just do another iteration of row block but less height
  //should still be full cache util
  u32 start_r = mat_row_blocks * BLOCK_HEIGHT;
  for(u32 c_block = 0; c_block < weight_col_blocks; ++c_block) {
    //For each block
    u32 start_c = c_block * BLOCK_WIDTH;
    for(u32 block_row = 0; block_row < mat_row_remainder; ++block_row) {
      u32 l_row = start_r + block_row;

      //Set Bias
      for(u32 block_col = 0; block_col < BLOCK_WIDTH; ++block_col) {
        u32 l_col = start_c + block_col;
        buffer[l_col + l_row * weight_col] = bias[l_col];
      }

      //Actual matmul
      for(u32 mat_c = 0; mat_c < mat_col; ++mat_c) {
        for(u32 block_col = 0; block_col < BLOCK_WIDTH; ++block_col) {
          u32 r_col = start_c + block_col;
          buffer[r_col + l_row * weight_col] += mat[mat_c + l_row * mat_col] *
                                                weight[r_col + mat_c * weight_col];
        }
      }
    }
  }
}


#define BLOCK_DIMS 8
//Attempt to use block for mat only to try it out
static void Conv1DV4(const f32* __restrict mat,
                     const f32* __restrict weight,
                     const f32* __restrict bias,
                     f32* __restrict buffer,
                     u32 mat_row, u32 weight_col, u32 mat_col) {
  u32 mat_row_blocks = mat_row / BLOCK_HEIGHT;
  u32 mat_col_blocks = mat_col / BLOCK_WIDTH;

  u32 mat_row_remainder = mat_row - mat_row_blocks * BLOCK_HEIGHT;

  for(u32 r = 0; r < mat_row; ++r) {
    for(u32 c = 0; c < weight_col; ++c) {
      buffer[r * weight_col + c] = bias[c];
    }
  }

  for(u32 m_col_block = 0; m_col_block < mat_col_blocks; ++m_col_block) {
    u32 c_start = m_col_block * BLOCK_DIMS;
    for(u32 m_row_block = 0; m_row_block < mat_row_blocks; ++m_row_block) {
      u32 r_start = m_row_block * BLOCK_DIMS;
      for(u32 b_row = 0; b_row < BLOCK_DIMS; ++b_row) {
        u32 r = r_start + b_row;
        for(u32 b_col = 0; b_col < BLOCK_DIMS; ++b_col) {
          u32 c = c_start + b_col;
          for(u32 w_col = 0; w_col < weight_col; ++w_col) {
            buffer[r * weight_col + w_col] += mat[r * mat_col + c] *
                                              weight[c * weight_col + w_col];
          }
        }
      }
    }

    //row remainder
    u32 r_start = mat_row_blocks * BLOCK_HEIGHT;
    for(u32 b_row = 0; b_row < mat_row_remainder; ++b_row) {
      u32 r = r_start + b_row;
      for(u32 b_col = 0; b_col < BLOCK_WIDTH; ++b_col) {
        u32 c = c_start + b_col;
        for(u32 w_col = 0; w_col < weight_col; ++w_col) {
          buffer[r * weight_col + w_col] += mat[r * mat_col + c] *
                                            weight[c * weight_col + w_col];
        }
      }

    }
  }
}

#undef BLOCK_DIMS
#define BLOCK_DIMS 8
//Attempt to use block for mat and weight to try it out
static void Conv1DV5(const f32* __restrict mat,
                     const f32* __restrict weight,
                     const f32* __restrict bias,
                     f32* __restrict buffer,
                     u32 mat_row, u32 weight_col, u32 mat_col) {
  u32 mat_row_blocks = mat_row / BLOCK_DIMS;
  u32 mat_col_blocks = mat_col / BLOCK_DIMS;
  u32 weight_col_blocks = weight_col / BLOCK_DIMS;

  u32 mat_row_remainder = mat_row - mat_row_blocks * BLOCK_DIMS;

  for(u32 r = 0; r < mat_row; ++r) {
    for(u32 c = 0; c < weight_col; ++c) {
      buffer[r * weight_col + c] = bias[c];
    }
  }

  for(u32 m_col_block = 0; m_col_block < mat_col_blocks; ++m_col_block) {
    u32 c_start = m_col_block * BLOCK_DIMS;
    for(u32 m_row_block = 0; m_row_block < mat_row_blocks; ++m_row_block) {
      u32 r_start = m_row_block * BLOCK_DIMS;
      for(u32 w_col_block = 0; w_col_block < weight_col_blocks; ++w_col_block) {
        u32 w_c_start = w_col_block * BLOCK_DIMS;
        for(u32 b_row = 0; b_row < BLOCK_DIMS; ++b_row) {
          u32 r = r_start + b_row;
          for(u32 w_col = 0; w_col < BLOCK_DIMS; ++w_col) {
            u32 w = w_c_start + w_col;
            for(u32 b_col = 0; b_col < BLOCK_DIMS; ++b_col) {
              u32 c = c_start + b_col;
              buffer[r * weight_col + w] += mat[r * mat_col + c] *
                                            weight[c * weight_col + w];
            }
          }
        }
      }
    }

    //row remainder
    u32 r_start = mat_row_blocks * BLOCK_DIMS;
    for(u32 w_col_block = 0; w_col_block < weight_col_blocks; ++w_col_block) {
      u32 w_c_start = w_col_block * BLOCK_DIMS;
      for(u32 b_row = 0; b_row < mat_row_remainder; ++b_row) {
        u32 r = r_start + b_row;
        for(u32 w_col = 0; w_col < BLOCK_DIMS; ++w_col) {
          u32 w = w_c_start + w_col;
          for(u32 b_col = 0; b_col < BLOCK_DIMS; ++b_col) {
            u32 c = c_start + b_col;
            buffer[r * weight_col + w] += mat[r * mat_col + c] *
                                          weight[c * weight_col + w];
          }
        }
      }
    }
  }
}

#undef BLOCK_DIMS
#define BLOCK_DIMS 8
//Attempt to use block for mat and weight and buffer to try it out
//now that i finished this, it looks the same as V5
static void Conv1DV3_1(const f32* __restrict mat,
                     const f32* __restrict weight,
                     const f32* __restrict bias,
                     f32* __restrict buffer,
                     u32 mat_row, u32 weight_col, u32 mat_col) {
  u32 mat_row_blocks = mat_row / BLOCK_DIMS;
  u32 mat_col_blocks = mat_col / BLOCK_DIMS;
  u32 weight_col_blocks = weight_col / BLOCK_DIMS;

  u32 mat_row_remainder = mat_row - mat_row_blocks * BLOCK_DIMS;

  for(u32 r = 0; r < mat_row; ++r) {
    for(u32 c = 0; c < weight_col; ++c) {
      buffer[r * weight_col + c] = bias[c];
    }
  }
  //Buffer block
  for(u32 b_r_block = 0; b_r_block < mat_row_blocks; ++b_r_block) {
    u32 r_start = b_r_block * BLOCK_DIMS;
    for(u32 lr_c_block = 0; lr_c_block < mat_col_blocks; ++lr_c_block) {
      u32 lr_c_start = lr_c_block * BLOCK_DIMS;
      for(u32 b_c_block = 0; b_c_block < weight_col_blocks; ++b_c_block) {
        u32 c_start = b_c_block * BLOCK_DIMS;
        //mat mul part
        for(u32 row = 0; row < BLOCK_DIMS; ++row) {
          u32 r = r_start + row;
          for(u32 r_col = 0; r_col < BLOCK_DIMS; ++r_col) {
            u32 w = c_start + r_col;
            for(u32 col = 0; col < BLOCK_DIMS; ++col) {
              u32 c = lr_c_start + col;
              buffer[r * weight_col + w] +=
                mat[r * mat_col + c] *
                weight[c * weight_col + w];
            }
          }
        }
      }
    }
  }


  //remainders
  u32 r_start = mat_row_blocks * BLOCK_DIMS;
  //Buffer block sets bounds for rows of L and cols of R
  for(u32 lr_c_block = 0; lr_c_block < mat_col_blocks; ++lr_c_block) {
    u32 lr_c_start = lr_c_block * BLOCK_DIMS;
    for(u32 b_c_block = 0; b_c_block < weight_col_blocks; ++b_c_block) {
      u32 c_start = b_c_block * BLOCK_DIMS;
      //mat mul part
      for(u32 row = 0; row < mat_row_remainder; ++row) {
        u32 r = r_start + row;
        for(u32 r_col = 0; r_col < BLOCK_DIMS; ++r_col) {
          u32 w = c_start + r_col;
          for(u32 col = 0; col < BLOCK_DIMS; ++col) {
            u32 c = lr_c_start + col;
            buffer[r * weight_col + w] +=
              mat[r * mat_col + c] *
              weight[c * weight_col + w];
          }
        }
      }
    }
  }
}

#undef BLOCK_DIMS
#define BLOCK_DIMS 8
//Attempt to use local buffer
static void Conv1DV6(const f32* __restrict mat,
                     const f32* __restrict weight,
                     const f32* __restrict bias,
                     f32* __restrict buffer,
                     u32 mat_row, u32 weight_col, u32 mat_col) {
  u32 mat_row_blocks = mat_row / BLOCK_DIMS;
  u32 mat_col_blocks = mat_col / BLOCK_DIMS;
  u32 weight_col_blocks = weight_col / BLOCK_DIMS;

  u32 mat_row_remainder = mat_row - mat_row_blocks * BLOCK_DIMS;

  alignas(64) f32 m_block[BLOCK_DIMS * BLOCK_DIMS]{};
  alignas(64) f32 w_block[BLOCK_DIMS * BLOCK_DIMS]{};
  alignas(64) f32 b_block[BLOCK_DIMS * BLOCK_DIMS]{};

  for(u32 m_row_block = 0; m_row_block < mat_row_blocks; ++m_row_block) {
    u32 r_start = m_row_block * BLOCK_DIMS;
    for(u32 w_col_block = 0; w_col_block < weight_col_blocks; ++w_col_block) {
      u32 w_c_start = w_col_block * BLOCK_DIMS;

      //copy out to buffer
      for(u32 row = 0; row < BLOCK_DIMS; ++row) {
        for(u32 col = 0; col < BLOCK_DIMS; ++col) {
          u32 w = w_c_start + col;
          b_block[row*BLOCK_DIMS + col] = bias[w];
        }
      }

      for(u32 m_col_block = 0; m_col_block < mat_col_blocks; ++m_col_block) {
        u32 c_start = m_col_block * BLOCK_DIMS;

        for(u32 row = 0; row < BLOCK_DIMS; ++row) {
          for(u32 col = 0; col < BLOCK_DIMS; ++col) {
            u32 r = r_start + row;
            u32 w = w_c_start + col;
            u32 rc = c_start + col;
            u32 wc = c_start + row;

            m_block[row * BLOCK_DIMS + col] = mat[r * mat_col + rc];
            w_block[row * BLOCK_DIMS + col] = weight[wc * weight_col + w];
          }
        }

        //mat mul
        for(u32 b_row = 0; b_row < BLOCK_DIMS; ++b_row) {
          for(u32 b_col = 0; b_col < BLOCK_DIMS; ++b_col) {
            for(u32 w_col = 0; w_col < BLOCK_DIMS; ++w_col) {
              b_block[b_row * BLOCK_DIMS + w_col] +=
                m_block[b_row * BLOCK_DIMS + b_col] *
                w_block[b_col * BLOCK_DIMS + w_col];
            }
          }
        }
      }
      //copy out to buffer
      for(u32 row = 0; row < BLOCK_DIMS; ++row) {
        for(u32 col = 0; col < BLOCK_DIMS; ++col) {
          u32 r = r_start + row;
          u32 w = w_c_start + col;

          buffer[r * weight_col + w] = b_block[row * BLOCK_DIMS + col];
        }
      }
    }
  }

  //remainder
    u32 r_start = mat_row_blocks * BLOCK_DIMS;
    for(u32 w_col_block = 0; w_col_block < weight_col_blocks; ++w_col_block) {
      u32 w_c_start = w_col_block * BLOCK_DIMS;

      //copy out to buffer
      for(u32 row = 0; row < mat_row_remainder; ++row) {
        for(u32 col = 0; col < BLOCK_DIMS; ++col) {
          u32 w = w_c_start + col;
          b_block[row*BLOCK_DIMS + col] = bias[w];
        }
      }

      for(u32 m_col_block = 0; m_col_block < mat_col_blocks; ++m_col_block) {
        u32 c_start = m_col_block * BLOCK_DIMS;

        for(u32 row = 0; row < mat_row_remainder; ++row) {
          for(u32 col = 0; col < BLOCK_DIMS; ++col) {
            u32 r = r_start + row;
            u32 w = w_c_start + col;
            u32 rc = c_start + col;
            u32 wc = c_start + row;

            m_block[row * BLOCK_DIMS + col] = mat[r * mat_col + rc];
            w_block[row * BLOCK_DIMS + col] = weight[wc * weight_col + w];
          }
        }

        for(u32 row = mat_row_remainder; row < BLOCK_DIMS; ++row) {
          for(u32 col = 0; col < BLOCK_DIMS; ++col) {
            u32 w = w_c_start + col;
            u32 wc = c_start + row;
            w_block[row * BLOCK_DIMS + col] = weight[wc * weight_col + w];
          }
        }

        //mat mul
        for(u32 b_row = 0; b_row < mat_row_remainder; ++b_row) {
          for(u32 b_col = 0; b_col < BLOCK_DIMS; ++b_col) {
            for(u32 w_col = 0; w_col < BLOCK_DIMS; ++w_col) {
              b_block[b_row * BLOCK_DIMS + w_col] +=
                m_block[b_row * BLOCK_DIMS + b_col] *
                w_block[b_col * BLOCK_DIMS + w_col];
            }
          }
        }
      }
      //copy out to buffer
      for(u32 row = 0; row < mat_row_remainder; ++row) {
        for(u32 col = 0; col < BLOCK_DIMS; ++col) {
          u32 r = r_start + row;
          u32 w = w_c_start + col;

          buffer[r * weight_col + w] = b_block[row * BLOCK_DIMS + col];
        }
      }
    }
}


#undef BLOCK_DIMS
#define BLOCK_DIMS 8
//Tranpose local buffer to setup for simd
static void Conv1DV7(const f32* __restrict mat,
                     const f32* __restrict weight,
                     const f32* __restrict bias,
                     f32* __restrict buffer,
                     u32 mat_row, u32 weight_col, u32 mat_col) {

  u32 mat_row_blocks = mat_row / BLOCK_DIMS;
  u32 mat_col_blocks = mat_col / BLOCK_DIMS;
  u32 weight_col_blocks = weight_col / BLOCK_DIMS;

  u32 mat_row_remainder = mat_row - mat_row_blocks * BLOCK_DIMS;

  alignas(64) f32 m_block[BLOCK_DIMS * BLOCK_DIMS]{};
  alignas(64) f32 w_block[BLOCK_DIMS * BLOCK_DIMS]{};
  alignas(64) f32 b_block[BLOCK_DIMS * BLOCK_DIMS]{};

  for(u32 m_row_block = 0; m_row_block < mat_row_blocks; ++m_row_block) {
    u32 r_start = m_row_block * BLOCK_DIMS;
    for(u32 w_col_block = 0; w_col_block < weight_col_blocks; ++w_col_block) {
      u32 w_c_start = w_col_block * BLOCK_DIMS;

      //copy out to buffer
      for(u32 row = 0; row < BLOCK_DIMS; ++row) {
        for(u32 col = 0; col < BLOCK_DIMS; ++col) {
          u32 w = w_c_start + col;
          b_block[row*BLOCK_DIMS + col] = bias[w];
        }
      }

      for(u32 m_col_block = 0; m_col_block < mat_col_blocks; ++m_col_block) {
        u32 c_start = m_col_block * BLOCK_DIMS;

        for(u32 row = 0; row < BLOCK_DIMS; ++row) {
          for(u32 col = 0; col < BLOCK_DIMS; ++col) {
            u32 r = r_start + row;
            u32 w = w_c_start + col;
            u32 rc = c_start + col;
            u32 wc = c_start + row;

            m_block[row * BLOCK_DIMS + col] = mat[r * mat_col + rc];
            w_block[row * BLOCK_DIMS + col] = weight[wc * weight_col + w];
          }
        }

        //mat mul
        for(u32 b_row = 0; b_row < BLOCK_DIMS; ++b_row) {
          __m256 wide_accum = _mm256_load_ps(b_block + b_row * BLOCK_DIMS);
          for(u32 b_col = 0; b_col < BLOCK_DIMS; ++b_col) {
            __m256 wide_mat = _mm256_broadcast_ss(m_block + b_row * BLOCK_DIMS + b_col);
            __m256 wide_weight = _mm256_load_ps(w_block + b_col * BLOCK_DIMS);
            wide_accum = _mm256_add_ps(wide_accum, _mm256_mul_ps(wide_mat, wide_weight));
          }
          _mm256_store_ps(b_block + b_row * BLOCK_DIMS, wide_accum);
        }
      }
      //copy out to buffer
      for(u32 row = 0; row < BLOCK_DIMS; ++row) {
        for(u32 col = 0; col < BLOCK_DIMS; ++col) {
          u32 r = r_start + row;
          u32 w = w_c_start + col;

          buffer[r * weight_col + w] = b_block[row * BLOCK_DIMS + col];
        }
      }
    }
  }

  //remainder
    u32 r_start = mat_row_blocks * BLOCK_DIMS;
    for(u32 w_col_block = 0; w_col_block < weight_col_blocks; ++w_col_block) {
      u32 w_c_start = w_col_block * BLOCK_DIMS;

      //copy out to buffer
      for(u32 row = 0; row < mat_row_remainder; ++row) {
        for(u32 col = 0; col < BLOCK_DIMS; ++col) {
          u32 w = w_c_start + col;
          b_block[row*BLOCK_DIMS + col] = bias[w];
        }
      }

      for(u32 m_col_block = 0; m_col_block < mat_col_blocks; ++m_col_block) {
        u32 c_start = m_col_block * BLOCK_DIMS;

        for(u32 row = 0; row < mat_row_remainder; ++row) {
          for(u32 col = 0; col < BLOCK_DIMS; ++col) {
            u32 r = r_start + row;
            u32 w = w_c_start + col;
            u32 rc = c_start + col;
            u32 wc = c_start + row;

            m_block[row * BLOCK_DIMS + col] = mat[r * mat_col + rc];
            w_block[row * BLOCK_DIMS + col] = weight[wc * weight_col + w];
          }
        }

        for(u32 row = mat_row_remainder; row < BLOCK_DIMS; ++row) {
          for(u32 col = 0; col < BLOCK_DIMS; ++col) {
            u32 w = w_c_start + col;
            u32 wc = c_start + row;
            w_block[row * BLOCK_DIMS + col] = weight[wc * weight_col + w];
          }
        }

        //mat mul
#if 0
        for(u32 b_row = 0; b_row < mat_row_remainder; ++b_row) {
          __m256 wide_accum = _mm256_load_ps(b_block + b_row * BLOCK_DIMS);
          for(u32 b_col = 0; b_col < BLOCK_DIMS; ++b_col) {
            __m256 wide_mat = _mm256_broadcast_ss(m_block + b_row * BLOCK_DIMS + b_col);
            __m256 wide_weight = _mm256_load_ps(w_block + b_col * BLOCK_DIMS);
            wide_accum = _mm256_add_ps(wide_accum, _mm256_mul_ps(wide_mat, wide_weight));
          }
          _mm256_store_ps(b_block + b_row * BLOCK_DIMS, wide_accum);
        }
#else
        for(u32 b_row = 0; b_row < mat_row_remainder; ++b_row) {
          for(u32 b_col = 0; b_col < BLOCK_DIMS; ++b_col) {
            for(u32 w_col = 0; w_col < BLOCK_DIMS; ++w_col) {
              b_block[b_row * BLOCK_DIMS + w_col] +=
                m_block[b_row * BLOCK_DIMS + b_col] *
                w_block[b_col * BLOCK_DIMS + w_col];
            }
          }
        }
#endif
      }
      //copy out to buffer
      for(u32 row = 0; row < mat_row_remainder; ++row) {
        for(u32 col = 0; col < BLOCK_DIMS; ++col) {
          u32 r = r_start + row;
          u32 w = w_c_start + col;

          buffer[r * weight_col + w] = b_block[row * BLOCK_DIMS + col];
        }
      }
    }
}
static void Conv1DV7_1(const f32* __restrict mat,
                     const f32* __restrict weight,
                     const f32* __restrict bias,
                     f32* __restrict buffer,
                     u32 mat_row, u32 weight_col, u32 mat_col) {
  u32 mat_row_blocks = mat_row / BLOCK_DIMS;
  u32 mat_col_blocks = mat_col / BLOCK_DIMS;
  u32 weight_col_blocks = weight_col / BLOCK_DIMS;

  u32 mat_row_remainder = mat_row - mat_row_blocks * BLOCK_DIMS;

  alignas(64) f32 m_block[BLOCK_DIMS * BLOCK_DIMS]{};
  alignas(64) f32 w_block[BLOCK_DIMS * BLOCK_DIMS]{};
  alignas(64) f32 b_block[BLOCK_DIMS * BLOCK_DIMS]{};

  for(u32 m_row_block = 0; m_row_block < mat_row_blocks; ++m_row_block) {
    u32 r_start = m_row_block * BLOCK_DIMS;
    for(u32 w_col_block = 0; w_col_block < weight_col_blocks; ++w_col_block) {
      u32 w_c_start = w_col_block * BLOCK_DIMS;

      //copy out to buffer
      for(u32 row = 0; row < BLOCK_DIMS; ++row) {
        for(u32 col = 0; col < BLOCK_DIMS; ++col) {
          u32 w = w_c_start + col;
          b_block[col*BLOCK_DIMS + row] = bias[w];
        }
      }

      for(u32 m_col_block = 0; m_col_block < mat_col_blocks; ++m_col_block) {
        u32 c_start = m_col_block * BLOCK_DIMS;

        for(u32 row = 0; row < BLOCK_DIMS; ++row) {
          for(u32 col = 0; col < BLOCK_DIMS; ++col) {
            u32 r = r_start + row;
            u32 w = w_c_start + col;
            u32 rc = c_start + col;
            u32 wc = c_start + row;

            m_block[col * BLOCK_DIMS + row] = mat[r * mat_col + rc];
            w_block[row * BLOCK_DIMS + col] = weight[wc * weight_col + w];
          }
        }

        //mat mul

        //256 bits same as block dims
        for(u32 b_row = 0; b_row < BLOCK_DIMS; ++b_row) {
          __m256 accum{};
          for(u32 b_col = 0; b_col < BLOCK_DIMS; ++b_col) {
            __m256 left = _mm256_load_ps(m_block + b_row * BLOCK_DIMS);
            __m256 right = _mm256_load_ps(w_block + b_row * BLOCK_DIMS);
            //somehow shuffle according to b_col
            accum = _mm256_add_ps(accum, _mm256_mul_ps(left, right));
          }
          //Add in the bias
          accum = _mm256_add_ps(accum, _mm256_load_ps(buffer + b_row * BLOCK_DIMS));
          _mm256_store_ps(buffer + b_row * BLOCK_DIMS, accum);
        }
      }
      //copy out to buffer
      for(u32 row = 0; row < BLOCK_DIMS; ++row) {
        for(u32 col = 0; col < BLOCK_DIMS; ++col) {
          u32 r = r_start + row;
          u32 w = w_c_start + col;

          buffer[r * weight_col + w] = b_block[col * BLOCK_DIMS + row];
        }
      }
    }
  }

  //remainder
    u32 r_start = mat_row_blocks * BLOCK_DIMS;
    for(u32 w_col_block = 0; w_col_block < weight_col_blocks; ++w_col_block) {
      u32 w_c_start = w_col_block * BLOCK_DIMS;

      //copy out to buffer
      for(u32 row = 0; row < mat_row_remainder; ++row) {
        for(u32 col = 0; col < BLOCK_DIMS; ++col) {
          u32 w = w_c_start + col;
          b_block[row*BLOCK_DIMS + col] = bias[w];
        }
      }

      for(u32 m_col_block = 0; m_col_block < mat_col_blocks; ++m_col_block) {
        u32 c_start = m_col_block * BLOCK_DIMS;

        for(u32 row = 0; row < mat_row_remainder; ++row) {
          for(u32 col = 0; col < BLOCK_DIMS; ++col) {
            u32 r = r_start + row;
            u32 w = w_c_start + col;
            u32 rc = c_start + col;
            u32 wc = c_start + row;

            m_block[row * BLOCK_DIMS + col] = mat[r * mat_col + rc];
            w_block[row * BLOCK_DIMS + col] = weight[wc * weight_col + w];
          }
        }

        for(u32 row = mat_row_remainder; row < BLOCK_DIMS; ++row) {
          for(u32 col = 0; col < BLOCK_DIMS; ++col) {
            u32 w = w_c_start + col;
            u32 wc = c_start + row;
            w_block[row * BLOCK_DIMS + col] = weight[wc * weight_col + w];
          }
        }

        //mat mul
        for(u32 b_row = 0; b_row < mat_row_remainder; ++b_row) {
          for(u32 b_col = 0; b_col < BLOCK_DIMS; ++b_col) {
            for(u32 w_col = 0; w_col < BLOCK_DIMS; ++w_col) {
              b_block[b_row * BLOCK_DIMS + w_col] +=
                m_block[b_row * BLOCK_DIMS + b_col] *
                w_block[b_col * BLOCK_DIMS + w_col];
            }
          }
        }
      }
      //copy out to buffer
      for(u32 row = 0; row < mat_row_remainder; ++row) {
        for(u32 col = 0; col < BLOCK_DIMS; ++col) {
          u32 r = r_start + row;
          u32 w = w_c_start + col;

          buffer[r * weight_col + w] = b_block[row * BLOCK_DIMS + col];
        }
      }
    }
}

//for now i continue work on v2
static inline void Conv1D(const FlatMatrix mat, const FlatMatrix weight, const FlatMatrix bias, FlatMatrix buffer) {
  //Conv1DV0(mat, weight, bias, buffer);
  //Conv1DV1(mat, weight, bias, buffer);
  //Conv1DV2(mat.data, weight.data, bias.data, buffer.data, mat.row, weight.col, mat.col);
  //Conv1DV3(mat.data, weight.data, bias.data, buffer.data, mat.row, weight.col, mat.col);
  //Conv1DV4(mat.data, weight.data, bias.data, buffer.data, mat.row, weight.col, mat.col);
  //Conv1DV5(mat.data, weight.data, bias.data, buffer.data, mat.row, weight.col, mat.col);
  //Conv1DV3_1(mat.data, weight.data, bias.data, buffer.data, mat.row, weight.col, mat.col);
  //Conv1DV6(mat.data, weight.data, bias.data, buffer.data, mat.row, weight.col, mat.col);
  Conv1DV7(mat.data, weight.data, bias.data, buffer.data, mat.row, weight.col, mat.col);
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
