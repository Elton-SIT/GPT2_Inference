#include "inference.h"

#include "intrinsics.h"

#include "inference_math.cpp"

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
  result.data = mat.data + offset;
  result.pitch = mat.col;
  result.row = row;
  result.col = col;

  return result;
}

static inline void ReleaseMatrix(const FlatMatrix mat, Memory_Arena* arena) {
  PopArray(arena, f32, mat.row * mat.col);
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
    u32 q_offset = q_it * q.pitch;

    //matmul against transposed is the same as dot product row to row
    for(u32 k_it = 0; k_it < k.row; ++k_it) {
      if(k_it > q_it) { //mask out the values
        mask_scratch.data[q_it * mask_scratch.row + k_it] = -1e10F;
      } else {
        u32 k_offset = k_it * k.pitch;

        f32 val = DotVec(q.data + q_offset, k.data + k_offset, 64);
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
LoadedParams ProcessModelParams(DEBUGReadFileResult weights, void* weights_block) {
  LoadedParams result;
  result.weights_block = weights_block;

  //first 8 bytes is header size
  u64 header_size = LoadU64_LE((u8*)weights.file_memory);

  u8* header_start = (u8*)weights.file_memory + 8;
  u8* header_end = header_start + header_size;

  //Copy out the weights
  memcpy(result.weights_block, header_end, weights.file_size - 8 - header_size);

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
          result.layers[idx].ln_1_weight = GetTensorMatrix(tensor, result.weights_block);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)ln_1_bias, ArrayCount(ln_1_bias) - 1)) {
          result.layers[idx].ln_1_bias = GetTensorMatrix(tensor, result.weights_block);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)ln_2_weight, ArrayCount(ln_2_weight) - 1)) {
          result.layers[idx].ln_2_weight = GetTensorMatrix(tensor, result.weights_block);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)ln_2_bias, ArrayCount(ln_2_bias) - 1)) {
          result.layers[idx].ln_2_bias = GetTensorMatrix(tensor, result.weights_block);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)attn_bias, ArrayCount(attn_bias) - 1)) {
          result.layers[idx].attn_bias = GetTensorMatrix(tensor, result.weights_block);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)attn_proj_weight, ArrayCount(attn_proj_weight) - 1)) {
          result.layers[idx].attn_proj_weight = GetTensorMatrix(tensor, result.weights_block);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)attn_proj_bias, ArrayCount(attn_proj_bias) - 1)) {
          result.layers[idx].attn_proj_bias = GetTensorMatrix(tensor, result.weights_block);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)attn_attn_weight, ArrayCount(attn_attn_weight) - 1)) {
          result.layers[idx].attn_attn_weight = GetTensorMatrix(tensor, result.weights_block);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)attn_attn_bias, ArrayCount(attn_attn_bias) - 1)) {
          result.layers[idx].attn_attn_bias = GetTensorMatrix(tensor, result.weights_block);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)mlp_fc_weight, ArrayCount(mlp_fc_weight) - 1)) {
          result.layers[idx].mlp_fc_weight = GetTensorMatrix(tensor, result.weights_block);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)mlp_fc_bias, ArrayCount(mlp_fc_bias) - 1)) {
          result.layers[idx].mlp_fc_bias = GetTensorMatrix(tensor, result.weights_block);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)mlp_proj_weight, ArrayCount(mlp_proj_weight) - 1)) {
          result.layers[idx].mlp_proj_weight = GetTensorMatrix(tensor, result.weights_block);
        }
        else if(AreBytesSame((u8*)type_start, (u8*)mlp_proj_bias, ArrayCount(mlp_proj_bias) - 1)) {
          result.layers[idx].mlp_proj_bias = GetTensorMatrix(tensor, result.weights_block);
        }

      }
      //Check for non-layer types
      else if(AreBytesSame((u8*)name, (u8*)pos_emb, ArrayCount(pos_emb) - 1)) {
        result.position_embedding = GetTensorMatrix(tensor, result.weights_block);
      } else if(AreBytesSame((u8*)name, (u8*)tok_emb, ArrayCount(tok_emb) - 1)) {
        result.token_embedding = GetTensorMatrix(tensor, result.weights_block);
      } else if(AreBytesSame((u8*)name, (u8*)ln_f_weight, ArrayCount(ln_f_weight) - 1)) {
        result.ln_f_weight = GetTensorMatrix(tensor, result.weights_block);
      } else if(AreBytesSame((u8*)name, (u8*)ln_f_bias, ArrayCount(ln_f_bias) - 1)) {
        result.ln_f_bias = GetTensorMatrix(tensor, result.weights_block);
      }
    }

    header_start = NextAfterChar(header_start, '}');
  }

  return result;
}

