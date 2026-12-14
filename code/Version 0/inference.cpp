#include "inference.h"

#include "intrinsics.h"

//note it modifies the vector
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

//checked
static void SoftMaxGPT(f32* vector, u32 size) {
  f32 max = vector[0];  //obviously not correct for max, shld start with lowest :)
  for(u32 i = 0; i < size; ++i) {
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

static inline FlatMatrix CreateMatrix(u32 row, u32 col, Memory_Arena* arena) {
  FlatMatrix result;
  result.row = row;
  result.col = col;
  result.data = (f32*)PushArray(arena, f32, row * col);

  return result;
}

static inline MatrixView CreateMatView(u32 row, u32 col, FlatMatrix mat, u32 offset) {
  Assert(row <= mat.row && col <= mat.col &&
        (offset + (row * col)) < mat.row * mat.col);

  MatrixView result{};
  result.mat = mat;
  result.row = row;
  result.col = col;
  result.offset = offset;

  return result;
}

static inline void ReleaseMatrix(const FlatMatrix mat, Memory_Arena* arena) {
  PopArray(arena, f32, mat.row * mat.col);
}

static inline f32 DotVec(const f32* left, const f32* right, u32 size) {
  f32 sum = 0.F;
  for(u32 i = 0; i < size; ++i) {
    sum += left[i] * right[i];
  }
  return sum;
}

static inline f32 DotVecReverse(const f32* left, const f32* right, u32 size) {
  f32 sum = 0.F;
  for(u32 i = 0; i < size; ++i) {
    sum += left[i] * right[size - i - 1];
  }
  return sum;
}

static inline FlatMatrix GetTensorMatrix(Tensor tensor, void* data_start) {
  //special case for the funni 1,1,1024,1024
  if(tensor.shape[2] != 0) {
    FlatMatrix result;
    result.row = tensor.shape[2];
    result.col = tensor.shape[3];

    Assert((result.row * result.col) * sizeof(f32) == tensor.data_end - tensor.data_start);

    void* data = data_start;
    result.data = (f32*)((u8*)data + tensor.data_start);
    return result;
  }

  Assert(tensor.shape[2] == 0); //reminder
  FlatMatrix result;
  result.row = tensor.shape[0] == 0 ? 1 : tensor.shape[0];
  result.col = tensor.shape[1] == 0 ? 1 : tensor.shape[1];

  Assert((result.row * result.col) * sizeof(f32) == tensor.data_end - tensor.data_start);

  void* data = data_start;
  result.data = (f32*)((u8*)data + tensor.data_start);

  return result;
}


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

static void Conv1D(const FlatMatrix mat, const FlatMatrix weight, const FlatMatrix bias, FlatMatrix buffer) {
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

static void MatViewMul(const FlatMatrix left, const MatrixView right, MatrixView buffer) {
  Assert(left.col == right.row);
  Assert(buffer.row == left.row && buffer.col == right.col);

  for (u32 k = 0; k < left.row; ++k) {
    for (u32 j = 0; j < right.col; ++j) {
      u32 buffer_offset = buffer.offset + k * buffer.mat.col + j;
      //Assert its within the view range
      u32 b_col = buffer_offset % buffer.mat.col;
      Assert(buffer_offset < buffer.mat.row * buffer.mat.col);
      Assert(b_col >= buffer.offset && b_col < buffer.offset + buffer.col);

      buffer.mat.data[buffer_offset] = 0.F;
      for (u32 i = 0; i < left.col; ++i) {
        u32 left_offset = k * left.col + i;
        u32 right_offset = right.offset + i * right.mat.col + j;
        //Assert its within the view range
        u32 r_col = right_offset % right.mat.col;
        Assert(right_offset < right.mat.row * right.mat.col);
        Assert(r_col >= right.offset && r_col < right.offset + right.col);


        buffer.mat.data[buffer_offset] +=
          left.data[left_offset] * right.mat.data[right_offset];
      }
    }
  }
}

void LayerNorm(FlatMatrix mat, const FlatMatrix weight, const FlatMatrix bias) {
  Assert(mat.col == weight.row);
  u32 vec_size = mat.col;

  for(u32 row = 0; row < mat.row; ++row) {
    f32* vec = mat.data + mat.col * row;
    //Find the mean
    f32 mean = Mean(vec, vec_size);
    f32 r_stddev = RStdDev(vec, vec_size, mean);

    for(u32 col = 0; col < vec_size; ++col) {
      f32 val = vec[col];
      val = ((val - mean) * r_stddev) * weight.data[col] + bias.data[col];
      vec[col] = val;
    }
  }
}

//single head attn
void Attention(const MatrixView q, const MatrixView k, const MatrixView v, MatrixView output, Memory_Arena* arena) {
  f32 r_sqrt_dim = 1.F/8.F; // dim is 64 for QK
  FlatMatrix mask_scratch = CreateMatrix(q.row, k.row, arena);

  for(u32 q_it = 0; q_it < q.row; ++q_it) {
    u32 q_offset = q.offset + q_it * q.mat.col;
    //Assert its within the view range
    u32 q_col = q_offset % q.mat.col;
    Assert(q_offset < q.mat.row * q.mat.col);
    Assert(q_col >= q.offset && q_col < q.offset + q.col);

    f32* q_vec = q.mat.data + q_offset;
    //matmul against transposed is the same as dot product row to row
    for(u32 k_it = 0; k_it < k.row; ++k_it) {
      if(k_it > q_it) { //mask out the values
        mask_scratch.data[q_it * mask_scratch.row + k_it] = -1e10F;
      } else {
        u32 k_offset = k.offset + k_it * k.mat.col;
        //Assert its within the view range
        u32 k_col = k_offset % k.mat.col;
        Assert(k_offset < k.mat.row * k.mat.col);
        Assert(k_col >= k.offset && k_col < k.offset + k.col);

        f32* k_vec = k.mat.data + k_offset;
        f32 val = DotVec(q_vec, k_vec, 64);
        mask_scratch.data[q_it * mask_scratch.row + k_it] = val * r_sqrt_dim;
      }
    }
  }

  //SoftMax
  for(u32 it = 0; it < mask_scratch.row; ++it) {
    SoftMaxGPT(mask_scratch.data + it * mask_scratch.row, mask_scratch.row);
  }

  MatViewMul(mask_scratch, v, output);//potentially sus

  ReleaseMatrix(mask_scratch, arena);
}

//multi head
void AttentionBlock(FlatMatrix emb_mat, const LayerParams params, Memory_Arena* arena) {
  //QKV
  FlatMatrix temp = CreateMatrix(emb_mat.row, 2304, arena);
  Conv1D(emb_mat, params.attn_attn_weight, params.attn_attn_bias, temp);

  //axis
  //0 - batch - always 1 in this case
  //1 - heads
  //2 - sequence
  //3 - features

  FlatMatrix v_scratch = CreateMatrix(emb_mat.row, 768, arena);
  for(u32 head = 0; head < 12; ++head) {
    u32 head_offset = head * 64;

    //MaskAttnWeights
    MatrixView q = CreateMatView(emb_mat.row, 64, temp, head_offset);
    MatrixView k = CreateMatView(emb_mat.row, 64, temp, 768 + head_offset);
    MatrixView v = CreateMatView(emb_mat.row, 64, temp, 1536 + head_offset);

    MatrixView scratch_view = CreateMatView(emb_mat.row, 64, v_scratch, head_offset);
    Attention(q, k, v, scratch_view, arena);
  }

  //Directly do a conv add
  Conv1D(v_scratch, params.attn_proj_weight, params.attn_proj_bias, emb_mat);  //potentially sus

  ReleaseMatrix(v_scratch, arena);
  ReleaseMatrix(temp, arena);
}

//mat shld be num_tok, 768
void MLP(FlatMatrix emb_mat, const LayerParams params, FlatMatrix scratch) {
  Assert(emb_mat.col == params.mlp_fc_weight.row);

  //Up proj
  Conv1D(emb_mat, params.mlp_fc_weight, params.mlp_fc_bias, scratch);

  //Gelu
  GeluNew(scratch.data, scratch.row * scratch.col);

  //Down Proj, can write back to the emb vec
  Conv1D(scratch, params.mlp_proj_weight, params.mlp_proj_bias, emb_mat);

}

//For now, the vectors shall be stored row-wise - idk whats better tbh
static void CreateEmbeddingVectors(FlatMatrix wte, FlatMatrix wpe, const InferenceInput* input, FlatMatrix emb) {
  Assert(wte.col == wpe.col);
  Assert(input->encoded_tokens.size() < wpe.row);

  for(u64 it = 0; it < input->encoded_tokens.size(); ++it) {
    u32 emb_id = input->encoded_tokens[it];

    for(u32 col = 0; col < emb.col; ++col) {
      emb.data[it * wte.col + col] = wte.data[emb_id * wte.col + col] +
                                     wpe.data[it * wpe.col + col];
    }
  }
}

//start is from before the "
static Tensor ExtractTensor(u8* start) {
  Tensor result{};

  //Extract name
  u8* name_start = NextAfterChar(start, '"');
  if(*name_start == '_') {  //skip metadata
    return result;
  }
  u8* name_end = NextAfterChar(name_start, '"');
  u64 name_length = name_end - name_start - 1;
  memcpy(result.name, name_start, name_length);
  result.name[name_length] = '\0';  //not sure how i want to rep strings yet

  //Extract shape
  u8* shape_start = NextAfterChar(name_end, '[');
  u32 shape_dim = 0;
  u32 shape_idx = 0;
  while(*shape_start != ']') {
    if(*shape_start == ',') {
      result.shape[shape_idx++] = shape_dim;
      shape_dim = 0;
    } else {
      shape_dim *= 10;
      shape_dim += *shape_start - '0';
    }

    ++shape_start;
  }
  result.shape[shape_idx++] = shape_dim;

  //Extract offset
  u8* offset_start = NextAfterChar(shape_start, '[');
  u64 offset = 0;
  while(*offset_start != ',') {
    offset *= 10;
    offset += *offset_start - '0';
    ++offset_start;
  }
  result.data_start = offset;

  ++offset_start;
  offset = 0;
  while(*offset_start != ']') {
    offset *= 10;
    offset += *offset_start - '0';
    ++offset_start;
  }
  result.data_end = offset;

  return result;
}

//complete spagetti for now i really dont give a fk
//this function is supposed to parse safetensors
LoadedParams ProcessModelParams(DEBUGReadFileResult weights) {
  LoadedParams result;
  result.file_data = weights;

  //first 8 bytes is header size
  u64 header_size = LoadU64_LE((u8*)weights.file_memory);

  u8* header_start = (u8*)weights.file_memory + 8;
  u8* header_end = header_start + header_size;

  //Tensor names, just match it ig
  //non-layer types
  const char pos_emb[] = "wpe.weight";
  const char tok_emb[] = "wte.weight";
  const char ln_f_weight[] = "ln_f.weight";
  const char ln_f_bias[] = "ln_f.bias";

  //layer tyes
  const char ln_1_weight[] = "ln_1.weight";
  const char ln_1_bias[] = "ln_1.bias";
  const char ln_2_weight[] = "ln_2.weight";
  const char ln_2_bias[] = "ln_2.bias";

  const char attn_bias[] = "attn.bias";
  const char attn_attn_weight[] = "attn.c_attn.weight";
  const char attn_attn_bias[] = "attn.c_attn.bias";
  const char attn_proj_weight[] = "attn.c_proj.weight";
  const char attn_proj_bias[] = "attn.c_proj.bias";

  const char mlp_fc_weight[] = "mlp.c_fc.weight";
  const char mlp_fc_bias[] = "mlp.c_fc.bias";
  const char mlp_proj_weight[] = "mlp.c_proj.weight";
  const char mlp_proj_bias[] = "mlp.c_proj.bias";

  //remember, dont do anything smart

  ++header_start;
  while(header_start < (header_end - 1)) {
    Tensor tensor = ExtractTensor(header_start);
    if(tensor.data_end != 0) {  //0 is metadata
      char* name = tensor.name;

      //Layer types always start with h
      if(name[0] == 'h') {
        //Layer type
        //Assign it to the corresponding layer
        //Brute force to find the layer and type
        u32 idx = 0;
        u8* layer_start = NextAfterChar((u8*)name, '.');
        u8* type_start = NextAfterChar((u8*)layer_start, '.');

        //2 = single digit, 3 = double digit
        if(type_start - layer_start == 2) {
          idx = (u32)(layer_start[0] - '0');
        } else {
          idx = (u32)(layer_start[0] - '0') * 10;
          idx += (u32)(layer_start[1] - '0');
        }
        Assert(idx < 12);

        if(AreBytesSame((u8*)type_start, (u8*)ln_1_weight, ArrayCount(ln_1_weight) - 1)) {
          result.layers[idx].ln_1_weight = GetTensorMatrix(tensor, header_end);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)ln_1_bias, ArrayCount(ln_1_bias) - 1)) {
          result.layers[idx].ln_1_bias = GetTensorMatrix(tensor, header_end);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)ln_2_weight, ArrayCount(ln_2_weight) - 1)) {
          result.layers[idx].ln_2_weight = GetTensorMatrix(tensor, header_end);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)ln_2_bias, ArrayCount(ln_2_bias) - 1)) {
          result.layers[idx].ln_2_bias = GetTensorMatrix(tensor, header_end);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)attn_bias, ArrayCount(attn_bias) - 1)) {
          result.layers[idx].attn_bias = GetTensorMatrix(tensor, header_end);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)attn_proj_weight, ArrayCount(attn_proj_weight) - 1)) {
          result.layers[idx].attn_proj_weight = GetTensorMatrix(tensor, header_end);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)attn_proj_bias, ArrayCount(attn_proj_bias) - 1)) {
          result.layers[idx].attn_proj_bias = GetTensorMatrix(tensor, header_end);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)attn_attn_weight, ArrayCount(attn_attn_weight) - 1)) {
          result.layers[idx].attn_attn_weight = GetTensorMatrix(tensor, header_end);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)attn_attn_bias, ArrayCount(attn_attn_bias) - 1)) {
          result.layers[idx].attn_attn_bias = GetTensorMatrix(tensor, header_end);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)mlp_fc_weight, ArrayCount(mlp_fc_weight) - 1)) {
          result.layers[idx].mlp_fc_weight = GetTensorMatrix(tensor, header_end);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)mlp_fc_bias, ArrayCount(mlp_fc_bias) - 1)) {
          result.layers[idx].mlp_fc_bias = GetTensorMatrix(tensor, header_end);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)mlp_proj_weight, ArrayCount(mlp_proj_weight) - 1)) {
          result.layers[idx].mlp_proj_weight = GetTensorMatrix(tensor, header_end);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)mlp_proj_bias, ArrayCount(mlp_proj_bias) - 1)) {
          result.layers[idx].mlp_proj_bias = GetTensorMatrix(tensor, header_end);
        }

      }
      //Check for non-layer types
      else if(AreBytesSame((u8*)name, (u8*)pos_emb, ArrayCount(pos_emb) - 1)) {
        result.position_embedding = GetTensorMatrix(tensor, header_end);
      } else if(AreBytesSame((u8*)name, (u8*)tok_emb, ArrayCount(tok_emb) - 1)) {
        result.token_embedding = GetTensorMatrix(tensor, header_end);
      } else if(AreBytesSame((u8*)name, (u8*)ln_f_weight, ArrayCount(ln_f_weight) - 1)) {
        result.ln_f_weight = GetTensorMatrix(tensor, header_end);
      } else if(AreBytesSame((u8*)name, (u8*)ln_f_bias, ArrayCount(ln_f_bias) - 1)) {
        result.ln_f_bias = GetTensorMatrix(tensor, header_end);
      }
    }

    header_start = NextAfterChar(header_start, '}');
  }

  return result;
}

