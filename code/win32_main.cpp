/**********************************
 * main file
 * implementing inference of GLM 2
 *
 * I think the only reason i would do windows related stuff is for virtual alloc
 * and for reading closing files
 **********************************/

#include "intrinsics.h"

#include "tokenizer.cpp"
#include "inference.cpp"

#include "win32_main.h"

#include <windows.h>
#include <stdio.h>

/*
 * Globals
 */

static b32 running;
static i64 perf_frequency_count;

/*
 * End Globals
 */

static LARGE_INTEGER Win32GetWallClock() {
  LARGE_INTEGER end_counter;
  QueryPerformanceCounter(&end_counter);
  return end_counter;
}

static f32 Win32GetSecondsElapsed(LARGE_INTEGER start,LARGE_INTEGER end) {
    f32 seconds_elapsed = (f32)(end.QuadPart - start.QuadPart) /
                          (f32)perf_frequency_count; 
    return seconds_elapsed;
}

/*
 * File Processing
 */
//what is free file
DEBUGReadFileResult SimpleReadFile(const char* file_name) {
  DEBUGReadFileResult result{};
  HANDLE file_handle = CreateFile(
      file_name, GENERIC_READ, FILE_SHARE_READ, 0, OPEN_EXISTING, 0, 0);

  LARGE_INTEGER file_size;
  GetFileSizeEx( file_handle, &file_size);
  uint32_t file_size32 = SafeTruncateUInt64(file_size.QuadPart);
  result.file_memory = VirtualAlloc(0, file_size32, MEM_RESERVE|MEM_COMMIT, PAGE_READWRITE);
  DWORD bytes_read;
  ReadFile(file_handle, result.file_memory, file_size32, &bytes_read, 0);
  result.file_size = file_size32;
  CloseHandle(file_handle);

  return result;
}

b32 SimpleWriteFile(const char* file_name, u32 mem_size, void* memory) {
  b32 result{};
  HANDLE file_handle =  CreateFile(
      file_name, GENERIC_WRITE, 0, 0, CREATE_ALWAYS, 0, 0);

  DWORD bytes_written;
  if(WriteFile(file_handle, memory, mem_size, &bytes_written, 0) &&
               bytes_written == mem_size) {
    result = true;
  } else {  //failed to write file
  }
  CloseHandle(file_handle);

  return result;
}
/*
 * End File Processing
 */


void main() {

  //For testing mat mul correctness, dont delete, first shld be 90, last shld be 600
  //all -1
  //f32 left[] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20};
  //f32 right[] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
  //f32 bias[] = {-1,-1,-1,-1};
  //f32 out[20];
  //FlatMatrix l_mat; l_mat.row = 5; l_mat.col = 4; l_mat.data = left;
  //FlatMatrix r_mat; r_mat.row = 4; r_mat.col = 4; r_mat.data = right;
  //FlatMatrix b_mat; b_mat.row = 1; b_mat.col = 4; b_mat.data = bias;
  //FlatMatrix o_mat; o_mat.row = 5; o_mat.col = 4; o_mat.data = out;
  //Conv1D(l_mat, r_mat, b_mat, o_mat);

  //For timing information
  LARGE_INTEGER perf_frequency_out;
  QueryPerformanceFrequency(&perf_frequency_out);
  perf_frequency_count = perf_frequency_out.QuadPart;

  //some random default output buffer for now
  char output_buffer[1024]{};

  u64 total_memory_size = Megabytes(40);
  void* memory_block = VirtualAlloc(0, (size_t)total_memory_size,
                                    MEM_RESERVE|MEM_COMMIT, PAGE_READWRITE);

  Memory_Arena arena;
  InitializeArena(&arena, total_memory_size, memory_block);

  //dont take input file for now cuz i dont want to deal with converting spaces to special unicode
  //char text[] = "What'sĠupĠwithĠtheĠtokenizer?ĠSomet";
  char text[] = "SomebodyĠonceĠtoldĠme,ĠtheĠworldĠwasĠgonnaĠrollĠme.ĠIĠain't";

  //copy out all the weights so that it is aligned
  DEBUGReadFileResult model_params = SimpleReadFile("model.safetensors");
  void* weights_block = VirtualAlloc(0, (size_t)model_params.file_size,
                                     MEM_RESERVE|MEM_COMMIT, PAGE_READWRITE);
  LoadedParams params = ProcessModelParams(model_params, weights_block);
  VirtualFree(model_params.file_memory, 0, MEM_RELEASE);

  DEBUGReadFileResult bbpe_data = SimpleReadFile("merges.txt");

  //proabbly need to ignore the last char because of '\0'
  //Not going to convert BBPE data into own format, the name BBPE for the struct is kinda ass
  BBPE bbpe = ReadBBPE(bbpe_data, (u8*)text, ArrayCount(text) - 1);

  Embedding embeddings;
  {
    //this is very fking stupid but i cant be bothered to make this nicer for now
    //open, write, open, read
    u32 mem_used{};
    //vocab.txt is extracted from tokenizor.json
    //without the EndOfText, without wrapped brackets, and a trailing comma, for ez parsing
    DEBUGReadFileResult embedding_file = SimpleReadFile("vocab.txt");
    ProcessEmbeddingMap(memory_block, &embedding_file, &mem_used);
    SimpleWriteFile("embedding.emb", mem_used, memory_block);
    DEBUGReadFileResult embedding_data = SimpleReadFile("embedding.emb");
    embeddings = ReadEmbFile(embedding_data);
  }

  InferenceInput input = Encode(&bbpe, &embeddings);
  //add 900 tokens to fill up the context in order to stress test
  for(u32 i = 0; i < 900; ++i) {
    input.encoded_tokens.push_back(i);
  }

  //print current input ids
  LARGE_INTEGER inference_start = Win32GetWallClock();
  //here we convert the embedding ID to the actual embedding vector
  u32 num_tokens_to_generate = 2;

  //just a rough scale of how much time each part is taking
  f32 residual_copy_time = 0.F;
  f32 layer_norm_time = 0.F;
  f32 attention_time = 0.F;
  f32 mlp_time = 0.F;

  for(u32 tok = 0; tok < num_tokens_to_generate; ++tok)
  {
    f32 r_time{}, l_time{}, a_time{}, m_time{};

    FlatMatrix emb_vectors = CreateMatrix((u32)input.encoded_tokens.size(),
                                          params.token_embedding.col, &arena);
    CreateEmbeddingVectors(params.token_embedding, params.position_embedding, &input, emb_vectors);

    FlatMatrix residual = CreateMatrix(emb_vectors.row, emb_vectors.col, &arena);
    FlatMatrix scratch = CreateMatrix(emb_vectors.row, 3072, &arena);

    LARGE_INTEGER clock;
    //goes through each tformer block here
    for(i32 it = 0; it < ArrayCount(params.layers); ++it) {
      //Create a copy....
      clock = Win32GetWallClock();
      memcpy(residual.data, emb_vectors.data, emb_vectors.row * emb_vectors.col * sizeof(f32));
      r_time += Win32GetSecondsElapsed(clock, Win32GetWallClock());

      clock = Win32GetWallClock();
      LayerNorm(emb_vectors, params.layers[it].ln_1_weight, params.layers[it].ln_1_bias);
      l_time += Win32GetSecondsElapsed(clock, Win32GetWallClock());

      clock = Win32GetWallClock();
      AttentionBlock(emb_vectors, params.layers[it], &arena);
      a_time += Win32GetSecondsElapsed(clock, Win32GetWallClock());

      clock = Win32GetWallClock();
      //Add back into emb before copying again
      for(u32 t_e = 0; t_e < emb_vectors.row * emb_vectors.col; ++t_e) {
        emb_vectors.data[t_e] += residual.data[t_e];
      }
      memcpy(residual.data, emb_vectors.data, emb_vectors.row * emb_vectors.col * sizeof(f32));
      r_time += Win32GetSecondsElapsed(clock, Win32GetWallClock());

      clock = Win32GetWallClock();
      LayerNorm(emb_vectors, params.layers[it].ln_2_weight, params.layers[it].ln_2_bias);
      l_time += Win32GetSecondsElapsed(clock, Win32GetWallClock());

      clock = Win32GetWallClock();
      MLP(emb_vectors, params.layers[it], scratch);
      m_time += Win32GetSecondsElapsed(clock, Win32GetWallClock());

      clock = Win32GetWallClock();
      //Add back into emb
      for(u32 t_e = 0; t_e < emb_vectors.row * emb_vectors.col; ++t_e) {
        emb_vectors.data[t_e] += residual.data[t_e];
      }
      r_time += Win32GetSecondsElapsed(clock, Win32GetWallClock());
    }
    clock = Win32GetWallClock();
    LayerNorm(emb_vectors, params.ln_f_weight, params.ln_f_bias);
    l_time += Win32GetSecondsElapsed(clock, Win32GetWallClock());

    //testing, just use the last input
    u32 last_row_offset = emb_vectors.col * (emb_vectors.row - 1);
    f32* last_row = emb_vectors.data + last_row_offset;

    Assert(params.token_embedding.row == 50257);
    f32 output_vec[50257]{};
    //matmul against transposed is the same as dot against rows
    u32 tok_col = params.token_embedding.col;
    f32* tok_data = params.token_embedding.data;
    for(u32 row = 0; row < params.token_embedding.row; ++row) {
      output_vec[row] = DotVec(last_row, tok_data + row * tok_col, tok_col);
    }

    SoftMaxGPT(output_vec, 50257);

    //Just use the highest for now
    u32 highest = 0; f32 max = 0;
    for(u32 i = 0; i < 50257; ++i) {
      if(output_vec[i] > max) {
        max = output_vec[i];
        highest = i;
      }
    }
    input.encoded_tokens.push_back(highest);

    ReleaseMatrix(scratch, &arena);
    ReleaseMatrix(residual, &arena);
    ReleaseMatrix(emb_vectors, &arena);

    sprintf_s(output_buffer, "Next Token: %d, P: %.04f\n", highest, max);
    OutputDebugStringA(output_buffer);

    //add to the timers
    residual_copy_time += r_time;
    layer_norm_time += l_time;
    attention_time += a_time;
    mlp_time += m_time;

    //Check if chosen is EndOfText
    if(highest == END_OF_TEXT) {
      break;
    }
  }

  //Print generated text
  Decode(&input, &embeddings, output_buffer);
  OutputDebugStringA(output_buffer);

  LARGE_INTEGER inference_end = Win32GetWallClock();
  f32 time_elapsed = Win32GetSecondsElapsed(inference_start, inference_end);

  sprintf_s(output_buffer, "\n%.04f\n", time_elapsed);
  OutputDebugStringA(output_buffer);

  residual_copy_time /= num_tokens_to_generate;
  layer_norm_time /= num_tokens_to_generate;
  attention_time /= num_tokens_to_generate;
  mlp_time /= num_tokens_to_generate;

  sprintf_s(output_buffer, "\nResidual: %.04f, LayerNorm: %.04f, Attention: %.04f, MLP: %.04f\n",
            residual_copy_time, layer_norm_time, attention_time, mlp_time);
  OutputDebugStringA(output_buffer);
}
